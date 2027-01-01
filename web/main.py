"""Run one local worker with python -m uvicorn web.main:app."""

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from anyio import CancelScope
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, StringConstraints, model_validator

from . import demo
from .database import NotFound, Revision, StaleTurn, Store

ROOT = Path(__file__).resolve().parent
ChatID = Annotated[int, Field(gt=0, le=2**63 - 1)]
log = logging.getLogger(__name__)


class Rename(BaseModel, extra="forbid"):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class Pin(BaseModel, extra="forbid"):
    pinned: StrictBool


class Prompt(BaseModel):
    conversation_id: ChatID | None = None
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    replace_id: ChatID | None = None
    last_id: ChatID | None = None

    @model_validator(mode="after")
    def validate_replacement(self):
        if self.replace_id is not None and (self.last_id is None or self.conversation_id is None):
            raise ValueError("Replacing a message requires conversation_id and last_id.")
        return self


@dataclass
class Turn:
    conversation: dict
    history: list[str]
    previous: str | None
    revision: Revision | None
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    text: str = ""
    saved: bool = False


def event(kind, **fields):
    return json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n"


def create_app() -> FastAPI:
    store = Store(Path(os.getenv("MINIGPT_DB_PATH", ROOT / "storage" / "minigpt.db")))
    active: dict[int, Turn] = {}
    lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(store.initialize)
        yield

    app = FastAPI(title="MiniGPT", lifespan=lifespan)

    @app.exception_handler(NotFound)
    async def missing(request, exc):
        return JSONResponse({"detail": "Conversation not found."}, status_code=404)

    @app.exception_handler(StaleTurn)
    async def stale(request, exc):
        return JSONResponse({"detail": "Conversation changed. Reload and try again."}, status_code=409)

    @app.get("/api/conversations")
    def conversations(q: str = ""):
        return store.summaries(q)

    @app.get("/api/conversations/{chat_id}")
    def conversation(chat_id: ChatID):
        return store.detail(chat_id)

    @app.patch("/api/conversations/{chat_id}")
    def update(chat_id: ChatID, change: Rename | Pin):
        return store.update(chat_id, **change.model_dump())

    def check_available(chat_id):
        if chat_id in active:
            raise HTTPException(409, "Stop the current reply first.")

    @app.delete("/api/conversations/{chat_id}", status_code=204)
    async def delete(chat_id: ChatID):
        async with lock:
            check_available(chat_id)
            await run_in_threadpool(store.delete, chat_id)
        return Response(status_code=204)

    @app.post("/api/conversations/{chat_id}/stop", status_code=204)
    async def stop(chat_id: ChatID):
        if turn := active.get(chat_id):
            turn.stop.set()
        return Response(status_code=204)

    async def save(turn: Turn, status: str):
        with CancelScope(shield=True):
            await run_in_threadpool(
                store.finish, turn.conversation["id"], turn.text, status, turn.revision
            )
            turn.saved = True

    async def start_turn(prompt: Prompt) -> AsyncIterator[Turn]:
        # Serialize reservation against deletion, never against another reply's generation.
        async with lock:
            check_available(prompt.conversation_id)
            turn = Turn(*await run_in_threadpool(
                store.begin, prompt.conversation_id, prompt.content, prompt.replace_id, prompt.last_id
            ))
            chat_id = turn.conversation["id"]
            active[chat_id] = turn
        try:
            yield turn
        finally:
            # The request dependency outlives the stream even on browser disconnect.
            try:
                if not turn.saved:
                    await save(turn, "stopped")
            finally:
                active.pop(chat_id, None)

    async def stream(turn: Turn):
        yield event("start", conversation=turn.conversation)
        try:
            async for piece in demo.generate(turn.history, turn.stop, turn.previous):
                turn.text += piece
                yield event("delta", text=piece)
            status = "stopped" if turn.stop.is_set() else "complete"
            await save(turn, status)
            yield event("done", status=status)
        except Exception:
            log.exception("Reply failed")
            yield event("error", detail="Could not finish the reply.")

    @app.post("/api/chat")
    async def chat(turn: Annotated[Turn, Depends(start_turn)]):
        return StreamingResponse(
            stream(turn), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"}
        )

    static = ROOT / "static"
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True))
    return app


app = create_app()
