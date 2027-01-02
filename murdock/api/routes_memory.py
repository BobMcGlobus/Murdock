"""The assistants' memory (``murdock.core.memory``).

Two callers: the Home Assistant integration asks what to put into an agent's
prompt and runs its tools, the web interface shows and edits everything.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from murdock.core.context import AppContext
from murdock.core.memory import SIZES
from murdock.core.memory_store import (
    MAX_CUE, MAX_ENTRIES, MAX_TEXT, MAX_TITLE, SUGGESTED, MemoryFull, end_of,
)

from .deps import get_context

router = APIRouter(prefix="/api/memory", tags=["memory"])

DAY = r"^(\d{4}-\d{2}-\d{2})?$"


class Talking(BaseModel):
    """Where, or from which account, somebody starts talking to which agent."""

    satellite_id: Optional[str] = Field(default=None, max_length=200)
    user_id: Optional[str] = Field(default=None, max_length=100)
    agent: str = Field(default="default", max_length=200)
    agent_name: str = Field(default="", max_length=200)
    # Nobody is talking: the agent does something this person ordered earlier.
    on_behalf_of: Optional[str] = Field(default=None, max_length=200)
    conversation_id: Optional[str] = Field(default=None, max_length=200)


class Where(BaseModel):
    satellite_id: Optional[str] = Field(default=None, max_length=200)
    user_id: Optional[str] = Field(default=None, max_length=100)


class Known(BaseModel):
    """Who the answer to ``/context`` was for. The integration passes it on,
    the agent never sees it."""

    speaker_id: Optional[int] = None
    agent: str = Field(default="default", max_length=200)


class ToolCall(Known):
    tool: str = Field(max_length=60)
    args: Dict[str, Any] = {}


class Turn(Known):
    asked: str = Field(max_length=20000)
    answered: str = Field(default="", max_length=20000)
    conversation_id: Optional[str] = Field(default=None, max_length=200)


class SettingsIn(BaseModel):
    enabled: Optional[bool] = None
    strictness: Optional[int] = Field(default=None, ge=0, le=4)
    size: Optional[Literal["compact", "normal", "large"]] = None
    learning: Optional[Literal["off", "suggest", "auto"]] = None
    ai_task: Optional[str] = Field(default=None, pattern=r"^(ai_task\.[a-z0-9_]+)?$")
    care_times: Optional[int] = Field(default=None, ge=1, le=2)
    thread: Optional[bool] = None


class EntryIn(BaseModel):
    kind: Literal["note", "style", "character", "skill"]
    text: str = Field(min_length=1, max_length=5000)
    speaker_id: Optional[int] = None
    agent: Optional[str] = Field(default=None, max_length=200)
    title: Optional[str] = Field(default=None, max_length=200)
    cue: Optional[str] = Field(default=None, max_length=500)
    until: Optional[str] = Field(default=None, pattern=DAY)


class EntryPatch(BaseModel):
    text: Optional[str] = Field(default=None, min_length=1, max_length=5000)
    title: Optional[str] = Field(default=None, max_length=200)
    cue: Optional[str] = Field(default=None, max_length=500)
    pinned: Optional[bool] = None
    # The last day a note is good for; empty for no end.
    until: Optional[str] = Field(default=None, pattern=DAY)


class PersonIn(BaseModel):
    enabled: bool


class MoveIn(BaseModel):
    source: str = Field(max_length=200)
    target: str = Field(max_length=200)


# --- For the integration ------------------------------------------------------


@router.post("/context")
async def context(body: Talking, ctx: AppContext = Depends(get_context)):
    """The memory block of an agent's prompt, and the tools it may use."""
    return ctx.memory.context(**body.model_dump())


@router.post("/who")
async def who(body: Where, ctx: AppContext = Depends(get_context)):
    """Who is talking, if that is sure enough for personal things. The same
    setting decides as for notes, also while the memory is switched off."""
    found = ctx.memory.who(body.satellite_id, body.user_id)
    return {
        "speaker_id": found.speaker.id if found.speaker else None,
        "speaker": found.speaker.name if found.speaker else None,
        "resident": found.may_change_household,
    }


@router.post("/tool")
async def tool(body: ToolCall, ctx: AppContext = Depends(get_context)):
    return ctx.memory.call(body.tool, body.args, speaker_id=body.speaker_id, agent=body.agent)


@router.post("/turn")
async def turn(body: Turn, ctx: AppContext = Depends(get_context)):
    """An exchange to learn from."""
    return {"kept": ctx.memory.note_turn(**body.model_dump())}


# --- For the web interface ----------------------------------------------------


@router.get("")
async def overview(ctx: AppContext = Depends(get_context)):
    memory, store = ctx.memory, ctx.memory.store
    on = store.people()
    return {
        "settings": {
            "enabled": memory.enabled, "strictness": memory.strictness, "size": memory.size,
            "learning": memory.learning, "ai_task": memory.ai_task,
            "care_times": memory.care_times, "thread": memory.thread,
        },
        "people": [
            {"id": s.id, "name": s.name, "enabled": on.get(s.id, False),
             "account": bool(s.ha_user_id)}
            for s in ctx.speakers.list_speakers()],
        "agents": [{"id": agent, "name": name} for agent, name in store.agents().items()],
        "entries": [e.as_dict() for e in store.entries()],
        "suggestions": [e.as_dict() for e in store.entries(state=SUGGESTED)],
        "deleted": [e.as_dict() for e in reversed(store.entries(deleted=True))][:50],
        "limits": {"text": MAX_TEXT, "title": MAX_TITLE, "cue": MAX_CUE,
                   "entries": MAX_ENTRIES, "sizes": SIZES},
        "learning": {**ctx.learner.status(), "untidy": ctx.learner.untidy()},
        "ai": {"source": ctx.ai.source, "model": ctx.ai.status()["model"]},
    }


@router.get("/choices")
async def choices(ctx: AppContext = Depends(get_context)):
    """What only Home Assistant knows: its AI tasks and its accounts."""
    found = await ctx.ha.memory_choices()
    return {"reachable": found is not None, **(found or {"tasks": [], "users": []})}


@router.patch("/settings")
async def set_settings(body: SettingsIn, ctx: AppContext = Depends(get_context)):
    ctx.memory.configure(**body.model_dump())
    return await overview(ctx)


@router.put("/people/{speaker_id}")
async def set_person(speaker_id: int, body: PersonIn, ctx: AppContext = Depends(get_context)):
    if ctx.speakers.get_speaker(speaker_id) is None:
        raise HTTPException(status_code=404, detail="no such person")
    ctx.memory.store.set_person(speaker_id, body.enabled)
    return {"ok": True}


def _or_refuse(action):
    """Run a change to the store and say in HTTP why it did not work."""
    try:
        return action().as_dict()
    except MemoryFull as exc:
        raise HTTPException(status_code=409, detail="the memory is full here") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="no such entry") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/entries")
async def add(body: EntryIn, ctx: AppContext = Depends(get_context)):
    if body.speaker_id is not None and ctx.speakers.get_speaker(body.speaker_id) is None:
        raise HTTPException(status_code=404, detail="no such person")
    new = body.model_dump()
    until = new.pop("until")
    return _or_refuse(lambda: ctx.memory.store.add(
        **new, expires_at=end_of(until) if until else None))


@router.patch("/entries/{entry_id}")
async def edit(entry_id: int, body: EntryPatch, ctx: AppContext = Depends(get_context)):
    return _or_refuse(lambda: ctx.memory.store.update(entry_id, **body.model_dump()))


@router.delete("/entries/{entry_id}")
async def delete(entry_id: int, erase: bool = False, ctx: AppContext = Depends(get_context)):
    store = ctx.memory.store
    if not (store.erase(entry_id) if erase else store.delete(entry_id)):
        raise HTTPException(status_code=404, detail="no such entry")
    return {"ok": True}


@router.post("/entries/{entry_id}/restore")
async def restore(entry_id: int, ctx: AppContext = Depends(get_context)):
    return _or_refuse(lambda: ctx.memory.store.restore(entry_id))


@router.post("/entries/{entry_id}/accept")
async def accept(entry_id: int, ctx: AppContext = Depends(get_context)):
    return _or_refuse(lambda: ctx.memory.store.accept(entry_id))


@router.post("/entries/{entry_id}/refuse")
async def refuse(entry_id: int, ctx: AppContext = Depends(get_context)):
    """Discard a suggestion for good; it is not made again."""
    if not ctx.memory.refuse(entry_id):
        raise HTTPException(status_code=404, detail="no such suggestion")
    return {"ok": True}


@router.post("/character/move")
async def move_character(body: MoveIn, ctx: AppContext = Depends(get_context)):
    """Hand a character over, for an assistant that got another model."""
    if body.target not in ctx.memory.store.agents():
        raise HTTPException(status_code=404, detail="no such assistant")
    return {"moved": ctx.memory.store.move_character(body.source, body.target)}


@router.post("/learn")
async def learn(ctx: AppContext = Depends(get_context)):
    """Look through the memory now instead of at night."""
    if not ctx.memory.enabled or ctx.memory.learning == "off":
        raise HTTPException(status_code=409, detail="learning is switched off")
    try:
        return {"changes": await ctx.learner.learn()}
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

