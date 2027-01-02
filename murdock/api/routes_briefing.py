"""What the assistants know before they answer (``murdock.core.briefing``)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from murdock.core.ai import LimitReached
from murdock.core.briefing import MAX_WISH
from murdock.core.context import AppContext

from .deps import get_context

router = APIRouter(prefix="/api/briefing", tags=["briefing"])


class SettingsIn(BaseModel):
    enabled: Optional[bool] = None
    room: Optional[bool] = None
    history: Optional[bool] = None
    times: Optional[int] = None
    wish: Optional[str] = Field(default=None, max_length=MAX_WISH)


class SourceIn(BaseModel):
    entity_id: str = Field(pattern=r"^[a-z0-9_]+\.[a-z0-9_]+$", max_length=255)
    # "all", "home" or a person's id; without one it is no longer used.
    audience: Optional[str] = Field(default=None, max_length=20)


class ReadIn(BaseModel):
    speaker: Optional[str] = Field(default=None, max_length=200)


@router.get("")
async def briefing(ctx: AppContext = Depends(get_context)):
    return ctx.briefing.status()


@router.patch("/settings")
async def settings(body: SettingsIn, ctx: AppContext = Depends(get_context)):
    try:
        ctx.briefing.configure(**body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"not valid: {exc}") from exc
    return ctx.briefing.status()


@router.put("/source")
async def source(body: SourceIn, ctx: AppContext = Depends(get_context)):
    """Add a calendar, a list, a person or a sensor, and say whom it is for."""
    try:
        ctx.briefing.set_source(body.entity_id, body.audience)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ctx.briefing.status()


@router.get("/choices")
async def choices(ctx: AppContext = Depends(get_context)):
    """What can be added, by name; only Home Assistant knows."""
    found = await ctx.ha.briefing_choices()
    listed = {c["id"]: c["name"] for c in found or []}
    others = [e for e in ctx.briefing.sources if e not in listed]
    names = await ctx.ha.entity_names(others)
    return {"reachable": found is not None, "choices": found or [],
            "others": [{"id": e, "name": names.get(e, e)} for e in others]}


@router.get("/find")
async def find(
    q: str = Query(min_length=2, max_length=60), ctx: AppContext = Depends(get_context),
):
    return {"found": await ctx.ha.find_entities(q) or []}


@router.post("/run")
async def run(ctx: AppContext = Depends(get_context)):
    """Prepare it now instead of at the next fixed hour."""
    if not ctx.briefing.enabled:
        raise HTTPException(status_code=409, detail="the briefing is switched off")
    try:
        await ctx.briefing.prepare(again=True)
    except LimitReached as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ctx.briefing.status()


@router.delete("/lines/{line_id}")
async def delete(line_id: int, ctx: AppContext = Depends(get_context)):
    if not ctx.briefing.delete(line_id):
        raise HTTPException(status_code=404, detail="no such line")
    return ctx.briefing.status()


@router.post("/read")
async def read(body: ReadIn, ctx: AppContext = Depends(get_context)):
    """For the integration's action ``murdock.briefing``."""
    return ctx.briefing.read(body.speaker)
