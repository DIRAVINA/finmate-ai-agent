"""FastAPI server: chat API + static web UI."""
from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import FinanceAgent
from .tools import TOOL_SCHEMAS

load_dotenv()
log = logging.getLogger("finmate")

app = FastAPI(title="FinMate AI", version="1.0.0")

RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "15"))
_hits: dict[str, deque] = defaultdict(deque)
_agent: FinanceAgent | None = None


def get_agent() -> FinanceAgent:
    global _agent
    if _agent is None:
        if not (os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")):
            raise HTTPException(503, "Server is missing GROQ_API_KEY.")
        _agent = FinanceAgent()
    return _agent


def check_rate_limit(request: Request) -> None:
    fwd = request.headers.get("x-forwarded-for")
    ip = fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")
    now, q = time.time(), _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests. Please wait a minute.")
    q.append(now)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=50)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/tools")
def list_tools():
    return [{"name": t["function"]["name"], "description": t["function"]["description"]} for t in TOOL_SCHEMAS]


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    check_rate_limit(request)
    agent = get_agent()
    history = [m.model_dump() for m in req.messages[-20:]]
    try:
        return agent.run(history)
    except HTTPException:
        raise
    except Exception:
        log.exception("Agent failure")
        raise HTTPException(502, "The AI provider failed to respond. Please try again.")


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
