import os
import re

from langchain_ollama import ChatOllama

from agents.approval import ApprovalCallback, request_user_approval
from agents.file_tools import _safe_path, create_text_file
from agents.script_sandbox import run_sandboxed
from core.ollama_config import get_ollama_num_gpu

coder_llm = ChatOllama(
    model="qwen2.5-coder:7b", temperature=0, num_gpu=get_ollama_num_gpu()
)
PROJECTS_DIR = os.path.abspath("workspace/projects")
_ALLOWED_EXTENSIONS = {".py", ".html", ".css", ".js", ".json", ".md"}


def _extract_code_and_filename(llm_output: str) -> tuple[str, str]:
    """Extracts a safe filename and code block from the LLM response."""
    file_match = re.search(r"FILENAME:\s*([^\s\r\n]+)", llm_output, re.IGNORECASE)
    filename = file_match.group(1).strip() if file_match else "generated_script.py"
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", filename)
        or filename in {".", ".."}
        or os.path.splitext(filename)[1].lower() not in _ALLOWED_EXTENSIONS
    ):
        raise ValueError("The generated filename must be a safe project filename.")

    code_match = re.search(r"```[^\r\n]*\r?\n(.*?)```", llm_output, re.DOTALL)
    if code_match:
        code = code_match.group(1).strip()
    else:
        code = re.sub(
            r"^\s*FILENAME:\s*[^\r\n]+\r?\n?",
            "",
            llm_output,
            count=1,
            flags=re.IGNORECASE,
        ).strip()
    if not code:
        raise ValueError("The coding model returned an empty file.")
    return filename, code


def _run_python_file(filepath: str) -> tuple[bool, str]:
    """Runs an approved Python file in the constrained Docker sandbox."""
    try:
        result = run_sandboxed(
            filepath,
            os.path.join(PROJECTS_DIR, "output"),
            timeout=30,
        )
    except TimeoutError:
        return False, "Execution timed out after 30 seconds."
    except FileNotFoundError as error:
        return False, f"Could not start Docker sandbox: {error}"

    if result.returncode == 0:
        output = result.stdout.strip() or "Executed successfully (no output)."
        return True, f"{output}\nGenerated files, if any, are in workspace/projects/output/."

    details = "\n".join(part for part in (result.stderr, result.stdout) if part).strip()
    return False, details or f"Script exited with status {result.returncode}."


def run_coding_agent(
    task: str,
    max_retries: int = 2,
    approval_callback: ApprovalCallback | None = None,
) -> str:
    """Generates a project file and asks before each Python execution attempt."""
    if not 0 <= max_retries <= 2:
        raise ValueError("max_retries must be between 0 and 2.")

    os.makedirs(PROJECTS_DIR, exist_ok=True)
    prompt = (
        "You are Luxion's coding assistant. Create a complete file for the user's request.\n"
        "Choose a short filename with a .py, .html, .css, .js, .json, or .md extension.\n"
        "Format your response EXACTLY like this:\n"
        "FILENAME: <short_filename_with_extension>\n"
        "```<language>\n<full code here>\n```\n\n"
        f"Task: {task}"
    )

    response = coder_llm.invoke(prompt).content
    filename, code = _extract_code_and_filename(response)
    relative_path = os.path.join("projects", filename)
    filepath = _safe_path(relative_path)
    create_text_file(relative_path, code)

    if os.path.splitext(filename)[1].lower() != ".py":
        return (
            f"Created workspace/{relative_path}. "
            "Review the file and open it in your editor or browser."
        )

    for attempt in range(max_retries + 1):
        approval_text = (
            f"Review workspace/{relative_path} before execution.\n"
            "Approve running this generated Python file on this computer?\n\n"
            f"```python\n{code}\n```"
        )
        if not request_user_approval(approval_text, approval_callback):
            return f"Saved workspace/{relative_path}; execution was not approved."

        success, output = _run_python_file(filepath)
        if success:
            return (
                f"Created and verified workspace/{relative_path}\n"
                f"--- Terminal Output ---\n{output}"
            )

        if attempt < max_retries:
            fix_prompt = (
                f"The approved Python file '{filename}' failed with this error:\n{output}\n\n"
                f"Current code:\n```python\n{code}\n```\n\n"
                "Fix the code and return the COMPLETE corrected file using:\n"
                f"FILENAME: {filename}\n```python\n<fixed code>\n```"
            )
            fix_response = coder_llm.invoke(fix_prompt).content
            fixed_filename, code = _extract_code_and_filename(fix_response)
            if fixed_filename != filename:
                raise ValueError("The coding model changed the filename during repair.")
            create_text_file(relative_path, code)

    return (
        f"Saved workspace/{relative_path}, but execution failed after "
        f"{max_retries} self-correction attempts.\nLast error:\n{output}"
    )
