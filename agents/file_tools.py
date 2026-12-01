import os
import shutil

WORKSPACE_DIR = os.path.realpath(os.path.abspath("workspace"))


def _safe_path(relative_path: str) -> str:
    """Resolves a path and ensures it stays inside the Luxion workspace."""
    full_path = os.path.realpath(
        os.path.abspath(os.path.join(WORKSPACE_DIR, relative_path))
    )
    try:
        common_path = os.path.commonpath((WORKSPACE_DIR, full_path))
    except ValueError as error:
        raise ValueError(
            "Access denied: Path is outside the Luxion workspace."
        ) from error

    if os.path.normcase(common_path) != os.path.normcase(WORKSPACE_DIR):
        raise ValueError("Access denied: Path is outside the Luxion workspace.")
    return full_path


def list_workspace_files() -> str:
    os.makedirs(WORKSPACE_DIR, exist_ok=True)
    items = []
    for root, _, files in os.walk(WORKSPACE_DIR):
        for filename in files:
            relative_path = os.path.relpath(
                os.path.join(root, filename), WORKSPACE_DIR
            )
            items.append(relative_path)
    return "\n".join(items) if items else "Workspace is empty."


def create_text_file(relative_path: str, content: str) -> str:
    path = _safe_path(relative_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(content)
    return f"Created file: workspace/{relative_path}"


def move_file(src_rel: str, dst_rel: str) -> str:
    src = _safe_path(src_rel)
    dst = _safe_path(dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    return f"Moved workspace/{src_rel} to workspace/{dst_rel}"
