"""Murdock's own AI, the daily health check, and the message board.

The board is the part an outside agent uses. Whoever looks after the system
(``maintainer``), say Claude Code, reads what was left for it with
``GET /api/board?recipient=maintainer&open=true``, writes to an assistant
with ``POST /api/board`` and answers with ``POST /api/board/{id}/close``.
"""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from murdock.core.ai import LimitReached
from murdock.core.board import MAINTAINER, MAX_TEXT, BoardFull
from murdock.core.context import AppContext

from .deps import get_context

ai_router = APIRouter(prefix="/api/ai", tags=["ai"])
checkup_router = APIRouter(prefix="/api/checkup", tags=["checkup"])
board_router = APIRouter(prefix="/api/board", tags=["board"])


# --- The AI -----------------------------------------------------------------------


class AiSettings(BaseModel):
    source: Optional[Literal["homeassistant", "api"]] = None
    base_url: Optional[str] = Field(default=None, max_length=300)
    model: Optional[str] = Field(default=None, max_length=200)
    # Empty or missing leaves the stored one alone; it is never returned.
    api_key: Optional[str] = Field(default=None, max_length=500)
    clear_key: bool = False
    daily_tokens: Optional[int] = Field(default=None, ge=0, le=10_000_000)


@ai_router.get("")
async def ai_status(ctx: AppContext = Depends(get_context)):
    return ctx.ai.status()


@ai_router.patch("/settings")
async def ai_settings(body: AiSettings, ctx: AppContext = Depends(get_context)):
    try:
        ctx.ai.configure(**body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ctx.ai.status()


@ai_router.post("/test")
async def ai_test(ctx: AppContext = Depends(get_context)):
    """One tiny request, to see whether the address, key and model work."""
    try:
        answer = await ctx.ai.ask(
            "Test", "Antworte nur mit dem Wort: bereit", ai_task=ctx.memory.ai_task)
    except LimitReached as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"answer": str(answer).strip()[:80], **ctx.ai.status()}


# --- The health check ---------------------------------------------------------------


class CheckupSettings(BaseModel):
    mode: Literal["off", "figures", "words"]


@checkup_router.get("")
async def checkup(ctx: AppContext = Depends(get_context)):
    return ctx.health.status()


@checkup_router.patch("/settings")
async def checkup_settings(body: CheckupSettings, ctx: AppContext = Depends(get_context)):
    ctx.health.configure(body.mode)
    return ctx.health.status()


@checkup_router.post("/run")
async def checkup_run(ctx: AppContext = Depends(get_context)):
    """Check now instead of in the morning."""
    await ctx.health.run_once()
    return ctx.health.status()


# --- The message board ----------------------------------------------------------------


class BoardSettings(BaseModel):
    enabled: Optional[bool] = None
    maintainer: Optional[str] = Field(default=None, min_length=1, max_length=40)


class MessageIn(BaseModel):
    recipient: str = Field(max_length=200)
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    sender: Literal["maintainer", "user"] = MAINTAINER
    # Only for the ears of this person.
    speaker_id: Optional[int] = None


class CloseIn(BaseModel):
    answer: Optional[str] = Field(default=None, max_length=MAX_TEXT)
    by: Literal["maintainer", "user"] = MAINTAINER


@board_router.get("")
async def board(
    recipient: Optional[str] = None, open: bool = False, ctx: AppContext = Depends(get_context),
):
    people = {s.id: s.name for s in ctx.speakers.list_speakers()}
    return {
        "enabled": ctx.board.enabled, "maintainer": ctx.board.maintainer,
        "names": ctx.board.names(),
        "messages": [
            {**m, "speaker": people.get(m["speaker_id"])}
            for m in ctx.board.messages(recipient=recipient, open_only=open)],
    }


@board_router.patch("/settings")
async def board_settings(body: BoardSettings, ctx: AppContext = Depends(get_context)):
    ctx.board.configure(**body.model_dump())
    return await board(ctx=ctx)


def _or_refuse(action):
    try:
        return action()
    except BoardFull as exc:
        raise HTTPException(status_code=409, detail="too many open messages") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="no such open message") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"not valid: {exc}") from exc


@board_router.post("")
async def post(body: MessageIn, ctx: AppContext = Depends(get_context)):
    if body.speaker_id is not None and ctx.speakers.get_speaker(body.speaker_id) is None:
        raise HTTPException(status_code=404, detail="no such person")
    return _or_refuse(lambda: ctx.board.post(
        body.sender, body.recipient, body.text, speaker_id=body.speaker_id))


@board_router.post("/{message_id}/close")
async def close(message_id: int, body: CloseIn, ctx: AppContext = Depends(get_context)):
    """Done with a message. An answer goes to whoever sent it."""
    return {"answer": _or_refuse(
        lambda: ctx.board.close(message_id, answer=body.answer, by=body.by))}


@board_router.delete("/{message_id}")
async def delete(message_id: int, ctx: AppContext = Depends(get_context)):
    if not ctx.board.delete(message_id):
        raise HTTPException(status_code=404, detail="no such message")
    return {"ok": True}
