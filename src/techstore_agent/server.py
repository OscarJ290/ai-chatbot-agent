"""HTTP API: POST /chat and GET /health."""

import logging

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from .agent import Agent
from .config import Settings
from .db import init_db
from .prompts import build_system_prompt
from .tools import Toolbox

log = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    session_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tools_used: list[str]


def build_agent(settings: Settings, client=None) -> Agent:
    """The production agent, or one with the given client."""
    init_db(settings.db_path)
    if client is None:
        client = anthropic.Anthropic(timeout=settings.timeout)
    return Agent(
        client,
        Toolbox(settings.db_path),
        build_system_prompt(settings.policies_path),
        model=settings.model,
        effort=settings.effort,
    )


def create_app(settings: Settings | None = None, agent: Agent | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    agent = agent or build_agent(settings)
    app = FastAPI(title="TechStore MX agent", version="2.0.0")

    # Without this middleware browsers cannot call the API from another origin.
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    # A plain function: FastAPI runs it in a thread, so a slow model call blocks nobody else.
    @app.post("/chat")
    def chat(request: ChatRequest) -> ChatResponse:
        try:
            reply = agent.reply(request.session_id, request.message)
        except anthropic.APITimeoutError:
            log.error("The model request timed out")
            raise HTTPException(504, "The model took too long to answer.") from None
        except anthropic.APIStatusError as error:
            log.error("The model request failed with status %s", error.status_code)
            raise HTTPException(502, "The model service returned an error.") from None
        except Exception as error:
            # The type only: the message of an exception may contain customer text.
            log.error("The request failed: %s", type(error).__name__)
            raise HTTPException(502, "The model service is not available.") from None
        return ChatResponse(
            session_id=request.session_id,
            reply=reply.text,
            tools_used=[call.name for call in reply.tool_calls],
        )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": agent.model}

    return app
