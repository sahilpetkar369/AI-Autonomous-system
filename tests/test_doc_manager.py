import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory import doc_manager


class MemoryCollection:
    def __init__(self, records=None):
        self.records = records or {}

    def get(self, where=None, **kwargs):
        include = kwargs.get("include")
        records = self.records
        if where:
            records = {
                key: value
                for key, value in records.items()
                if all(value["metadata"].get(k) == v for k, v in where.items())
            }
        if include and "metadatas" not in include:
            raise AssertionError("The test expects Chroma metadata to be requested.")
        return {
            "ids": list(records),
            "metadatas": [value["metadata"] for value in records.values()],
        }

    def delete(self, where):
        self.records = {
            key: value
            for key, value in self.records.items()
            if not all(value["metadata"].get(k) == v for k, v in where.items())
        }

    def add(self, ids, documents, metadatas, **kwargs):
        if "embeddings" not in kwargs:
            raise AssertionError("Expected generated embeddings.")
        for item_id, document, metadata in zip(ids, documents, metadatas):
            self.records[item_id] = {"document": document, "metadata": metadata}


class EmbeddingsStub:
    def __init__(self):
        self.document_count = 0

    def embed_documents(self, chunks):
        self.document_count = len(chunks)
        return [[0.1, 0.2] for _ in chunks]


class DocumentSyncTests(unittest.TestCase):
    def test_sync_replaces_old_chunks_and_removes_deleted_documents(self) -> None:
        old_metadata = {
            "doc_id": "old-doc",
            "source": "short.txt",
            "chunk": 1,
            "content_hash": "outdated",
        }
        deleted_metadata = {
            "doc_id": "gone-doc",
            "source": "deleted.txt",
            "chunk": 0,
            "content_hash": "old",
        }
        collection = MemoryCollection(
            {
                "old-chunk": {"document": "stale text " * 200, "metadata": old_metadata},
                "gone-chunk": {"document": "removed", "metadata": deleted_metadata},
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "short.txt").write_text("new shorter content", encoding="utf-8")
            embeddings = EmbeddingsStub()
            with (
                patch.object(doc_manager, "collection", collection),
                patch.object(doc_manager, "embeddings", embeddings),
            ):
                doc_manager.sync_index(temp_dir)

        self.assertEqual(len(collection.records), 1)
        indexed = next(iter(collection.records.values()))
        self.assertEqual(indexed["document"], "new shorter content")
        self.assertEqual(indexed["metadata"]["source"], "short.txt")
        self.assertEqual(embeddings.document_count, 1)


if __name__ == "__main__":
    unittest.main()
