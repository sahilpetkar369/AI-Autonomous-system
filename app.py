import asyncio
import os
from urllib.parse import urlsplit, urlunsplit

import chainlit as cl
from dotenv import load_dotenv
import requests

load_dotenv()

from core.orchestrator import luxion_brain
from memory.doc_manager import sync_index


def _startup_health() -> tuple[list[str], bool]:
    messages = []
    available_models = set()
    ollama_url = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        response = requests.get(f"{ollama_url}/api/tags", timeout=3)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        messages.append(f"Ollama is unavailable: {error}")
    except ValueError as error:
        messages.append(f"Ollama returned invalid health data: {error}")
    else:
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            messages.append("Ollama health response did not contain a model list.")
        else:
            available_models = {
                model.get("name", "").split(":")[0]
                for model in models
                if isinstance(model, dict) and isinstance(model.get("name"), str)
            }
            required_models = {"llama3.1", "qwen2.5-coder", "nomic-embed-text"}
            missing_models = sorted(required_models - available_models)
            if missing_models:
                messages.append(
                    "Ollama is running, but these model tags may be missing: "
                    + ", ".join(missing_models)
                    + "."
                )
            else:
                messages.append(
                    "Ollama is running and all configured models are available."
                )

    webhook_url = os.getenv(
        "N8N_WEBHOOK_URL", "http://localhost:5678/webhook/luxion"
    ).strip()
    try:
        parsed_url = urlsplit(webhook_url)
    except ValueError:
        parsed_url = None
    if parsed_url is None or not parsed_url.scheme or not parsed_url.netloc:
        messages.append("n8n health check skipped: N8N_WEBHOOK_URL is invalid.")
    else:
        health_url = urlunsplit(
            (parsed_url.scheme, parsed_url.netloc, "/healthz", "", "")
        )
        try:
            health_response = requests.get(health_url, timeout=3)
            health_response.raise_for_status()
            messages.append("n8n health endpoint is responding.")
        except requests.RequestException as error:
            messages.append(f"Could not verify n8n health: {error}")

    return messages, "nomic-embed-text" in available_models


@cl.on_chat_start
async def on_chat_start() -> None:
    health_messages, embedding_model_available = await asyncio.to_thread(
        _startup_health
    )
    if embedding_model_available:
        index_status = await asyncio.to_thread(sync_index)
    else:
        index_status = "Document index sync skipped because the embedding model is unavailable."
    startup_summary = "\n- ".join(
        [*health_messages, f"Document index: {index_status}"]
    )
    await cl.Message(
        content=(
            "Luxion is ready. Requests are routed to local specialist agents. "
            "Review and explicitly approve prompts before running generated code, "
            "controlling the desktop, creating Gmail drafts, or adding calendar events. "
            "Luxion never sends email.\n\n"
            f"Startup checks:\n- {startup_summary}"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    user_input = message.content.strip()
    if not user_input:
        return

    loop = asyncio.get_running_loop()

    async def ask_for_approval(prompt: str) -> bool:
        answer = await cl.AskUserMessage(
            content=f"{prompt}\n\nReply `yes` to approve; any other response cancels.",
            timeout=300,
        ).send()
        if not answer:
            return False
        return str(answer.get("output", "")).strip().lower() in {"y", "yes"}

    def approval_callback(prompt: str) -> bool:
        future = asyncio.run_coroutine_threadsafe(ask_for_approval(prompt), loop)
        return future.result(timeout=310)

    try:
        result = await asyncio.to_thread(
            luxion_brain.invoke,
            {
                "user_input": user_input,
                "route": "",
                "response": "",
                "approval_callback": approval_callback,
            },
        )
    except Exception as error:
        await cl.Message(content=f"Luxion request failed: {error}").send()
        raise

    await cl.Message(
        content=f"**[Luxion -> {result['route']}]**\n\n{result['response']}"
    ).send()
