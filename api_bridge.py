import logging
import os
import secrets
from contextlib import asynccontextmanager
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

load_dotenv()

from core.orchestrator import (  # noqa: E402
    research_node,
    review_paper_node,
    supervisor_node,
)

logger = logging.getLogger(__name__)
ALLOWED_ROUTES = {"research", "review_paper"}


def _configured_token() -> str:
    token = os.getenv("LUXION_BRIDGE_TOKEN", "").strip()
    if len(token) < 32:
        raise RuntimeError(
            "Set LUXION_BRIDGE_TOKEN to a random secret at least 32 characters long."
        )
    return token


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    _configured_token()
    yield


api = FastAPI(title="Luxion n8n Bridge", lifespan=lifespan)


class TaskRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=10_000)

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, prompt: str) -> str:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be blank")
        return prompt


def require_bridge_token(
    x_luxion_token: str | None = Header(default=None, alias="x-luxion-token"),
) -> None:
    if not x_luxion_token or not secrets.compare_digest(
        x_luxion_token, _configured_token()
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing bridge token")


@api.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@api.post("/luxion/run", dependencies=[Depends(require_bridge_token)])
def run_luxion(req: TaskRequest) -> dict[str, str]:
    state = {"user_input": req.prompt, "route": "", "response": ""}
    try:
        route = supervisor_node(state)["route"]
    except Exception as error:
        logger.exception("Luxion route classification failed")
        raise HTTPException(
            status_code=503, detail="Luxion router is unavailable"
        ) from error

    if route not in ALLOWED_ROUTES:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "The n8n bridge only accepts research and review_paper requests.",
                "route": route,
            },
        )

    node = research_node if route == "research" else review_paper_node
    try:
        result = node({**state, "route": route})
    except Exception as error:
        logger.exception("Luxion %s execution failed", route)
        raise HTTPException(
            status_code=500, detail=f"Luxion {route} execution failed"
        ) from error

    return {"route": route, "response": result["response"]}
