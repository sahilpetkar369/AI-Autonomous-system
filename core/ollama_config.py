import os


def get_ollama_num_gpu() -> int | None:
    value = os.getenv("OLLAMA_NUM_GPU", "0").strip().lower()
    if value == "auto":
        return None

    try:
        num_gpu = int(value)
    except ValueError as error:
        raise ValueError(
            "OLLAMA_NUM_GPU must be a non-negative integer or 'auto'."
        ) from error

    if num_gpu < 0:
        raise ValueError("OLLAMA_NUM_GPU must be a non-negative integer or 'auto'.")
    return num_gpu
