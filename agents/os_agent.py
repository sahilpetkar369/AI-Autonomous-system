import json
import os
import re
import subprocess
import time
from typing import Any

import pyautogui
from langchain_ollama import ChatOllama

from agents.approval import ApprovalCallback, request_user_approval
from agents.file_tools import _safe_path
from core.ollama_config import get_ollama_num_gpu

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.4

os_llm = ChatOllama(
    model="llama3.1:8b", temperature=0, num_gpu=get_ollama_num_gpu()
)

ALLOWED_APPS = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "explorer": "explorer.exe",
    "chrome": "chrome.exe",
    "edge": "msedge.exe",
    "vscode": "code.exe",
}
_ALLOWED_HOTKEYS = {
    ("ctrl", "a"),
    ("ctrl", "c"),
    ("ctrl", "f"),
    ("ctrl", "p"),
    ("ctrl", "s"),
    ("ctrl", "v"),
    ("ctrl", "x"),
    ("ctrl", "y"),
    ("ctrl", "z"),
    ("ctrl", "shift", "s"),
    ("alt", "tab"),
}


def _parse_action_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        plan = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError("The OS agent must return one valid JSON object.") from error
    if not isinstance(plan, dict) or not isinstance(plan.get("action"), str):
        raise ValueError("The OS agent response must contain a string 'action'.")
    return plan


def run_os_agent(
    task: str, approval_callback: ApprovalCallback | None = None
) -> str:
    """Plans one supported desktop action and executes it only after user approval."""
    prompt = (
        "You are Luxion's Windows desktop assistant. Convert the request into one JSON object.\n"
        "Supported actions:\n"
        '{"action": "screenshot", "filename": "desktop.png"}\n'
        '{"action": "open_app", "app": "notepad|calculator|explorer|chrome|edge|vscode"}\n'
        '{"action": "type_text", "text": "text to type"}\n'
        '{"action": "hotkey", "keys": ["ctrl", "c"]}\n'
        "For hotkeys, use only common shortcuts: Ctrl+A/C/F/P/S/V/X/Y/Z, "
        "Ctrl+Shift+S, or Alt+Tab. For unsupported requests return "
        '{"action": "unsupported"}.\n\n'
        f"User request: {task}\n"
        "Return only valid JSON."
    )
    plan = _parse_action_json(os_llm.invoke(prompt).content)
    action = plan["action"].lower()

    if action == "unsupported":
        return (
            "Unsupported desktop action. Try a screenshot, opening an allowed app, "
            "typing text, or one of the supported common hotkeys."
        )
    if action == "screenshot":
        filename = plan.get("filename", "desktop.png")
        if (
            not isinstance(filename, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.png", filename, re.IGNORECASE)
        ):
            raise ValueError("Screenshot filename must be a simple .png filename.")
        output_path = _safe_path(os.path.join("screenshots", filename))
    elif action == "open_app":
        app = plan.get("app")
        if not isinstance(app, str) or app.lower() not in ALLOWED_APPS:
            raise ValueError(f"App must be one of: {', '.join(ALLOWED_APPS)}.")
        app = app.lower()
    elif action == "type_text":
        text_to_type = plan.get("text")
        if not isinstance(text_to_type, str) or not text_to_type or len(text_to_type) > 1000:
            raise ValueError("Text to type must contain between 1 and 1000 characters.")
    elif action == "hotkey":
        keys = plan.get("keys")
        if (
            not isinstance(keys, list)
            or not all(isinstance(key, str) for key in keys)
            or tuple(key.lower() for key in keys) not in _ALLOWED_HOTKEYS
        ):
            raise ValueError("The requested hotkey is not in the supported shortcut list.")
        keys = [key.lower() for key in keys]
    else:
        raise ValueError(f"Unsupported desktop action: {action}.")

    approval_text = (
        "Approve this Windows desktop action?\n"
        f"Planned action: {json.dumps(plan, ensure_ascii=True)}"
    )
    if action == "type_text":
        approval_text += "\nThe approved text will be typed into whichever window is focused."
    if not request_user_approval(approval_text, approval_callback):
        return "Desktop action cancelled."

    if action == "screenshot":
        output_path = _safe_path(os.path.join("screenshots", filename))
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        pyautogui.screenshot().save(output_path)
        return f"Screenshot saved to workspace/screenshots/{filename}"

    if action == "open_app":
        try:
            subprocess.Popen([ALLOWED_APPS[app]], shell=False)
        except FileNotFoundError as error:
            return f"Could not find the executable for {app}: {error}"
        return f"Launched {app}."

    if action == "type_text":
        print("Switch to the intended window now; typing starts in 3 seconds.")
        time.sleep(3)
        pyautogui.write(text_to_type, interval=0.04)
        return "Typed the approved text."

    print("Switch to the intended window now; the hotkey will run in 2 seconds.")
    time.sleep(2)
    pyautogui.hotkey(*keys)
    return f"Pressed hotkey: {' + '.join(keys)}"
