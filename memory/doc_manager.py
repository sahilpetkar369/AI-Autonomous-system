import hashlib
import os
from pathlib import Path

import chromadb
import pymupdf
from docx import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.ollama_config import get_ollama_num_gpu

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = str(PROJECT_ROOT / "workspace" / "docs")
DB_DIR = str(PROJECT_ROOT / "memory" / "chroma_db")
_SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

embeddings = OllamaEmbeddings(
    model="nomic-embed-text", num_gpu=get_ollama_num_gpu()
)
chroma_client = chromadb.PersistentClient(path=DB_DIR)
collection = chroma_client.get_or_create_collection(name="luxion_docs")


def extract_text(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        with pymupdf.open(filepath) as doc:
            return "\n".join(page.get_text() for page in doc)
    if ext == ".docx":
        doc = Document(filepath)
        return "\n".join(paragraph.text for paragraph in doc.paragraphs)
    if ext in [".txt", ".md"]:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as file:
            return file.read()
    return ""


def _source_path(filepath: str, docs_dir: str) -> str:
    return Path(os.path.relpath(filepath, docs_dir)).as_posix()


def _indexed_sources() -> set[str]:
    records = collection.get(include=["metadatas"])
    return {
        metadata["source"]
        for metadata in records.get("metadatas", [])
        if metadata and isinstance(metadata.get("source"), str)
    }


def sync_index(folder: str = DOCS_DIR) -> str:
    """Indexes changed documents and removes entries for deleted or unsupported files."""
    folder = os.path.realpath(folder)
    os.makedirs(folder, exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    disk_files = {}
    for root, _, filenames in os.walk(folder):
        for filename in filenames:
            filepath = os.path.join(root, filename)
            if os.path.splitext(filename)[1].lower() in _SUPPORTED_EXTENSIONS:
                disk_files[_source_path(filepath, folder)] = filepath

    existing_sources = _indexed_sources()
    disk_sources = set(disk_files)
    for stale_source in existing_sources - disk_sources:
        collection.delete(where={"source": stale_source})

    changed_files = 0
    for source, filepath in disk_files.items():
        text = extract_text(filepath)
        if not text.strip():
            if source in existing_sources:
                collection.delete(where={"source": source})
            continue

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        stored = collection.get(
            where={"source": source},
            include=["metadatas"],
        )
        metadatas = stored.get("metadatas", [])
        if metadatas and all(
            metadata and metadata.get("content_hash") == content_hash
            for metadata in metadatas
        ):
            continue

        collection.delete(where={"source": source})
        chunks = splitter.split_text(text)
        if not chunks:
            continue
        doc_id = hashlib.sha256(source.encode("utf-8")).hexdigest()
        vectors = embeddings.embed_documents(chunks)
        collection.add(
            ids=[f"{doc_id}-{index}" for index in range(len(chunks))],
            embeddings=vectors,
            documents=chunks,
            metadatas=[
                {
                    "doc_id": doc_id,
                    "source": source,
                    "chunk": index,
                    "content_hash": content_hash,
                }
                for index in range(len(chunks))
            ],
        )
        changed_files += 1

    return (
        f"Indexed {changed_files} changed document(s); "
        f"removed {len(existing_sources - disk_sources)} stale document(s)."
    )


def index_documents() -> str:
    """Synchronizes supported files in workspace/docs with ChromaDB."""
    return sync_index()


def search_documents(query: str, n_results: int = 3) -> str:
    """Searches indexed documents and returns the most relevant passages."""
    if collection.count() == 0:
        return "No documents indexed yet. Place files in workspace/docs and run indexing first."

    query_vector = embeddings.embed_query(query)
    results = collection.query(query_embeddings=[query_vector], n_results=n_results)

    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    if not docs:
        return "No relevant passages found."

    output = []
    for document, metadata in zip(docs, metadatas):
        source = metadata.get("source", "Unknown source") if metadata else "Unknown source"
        output.append(f"[{source}]\n{document}")
    return "\n\n---\n\n".join(output)
