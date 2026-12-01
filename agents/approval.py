from collections.abc import Callable

ApprovalCallback = Callable[[str], bool]


def request_user_approval(
    prompt: str, approval_callback: ApprovalCallback | None = None
) -> bool:
    if approval_callback is not None:
        return approval_callback(prompt) is True

    print(prompt)
    return input("Approve? [y/N] ").strip().lower() in {"y", "yes"}
