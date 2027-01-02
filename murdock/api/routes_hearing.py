"""Proposals for the correction list (``murdock.core.hearing``)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from murdock.core.ai import LimitReached
from murdock.core.context import AppContext

from .deps import get_context

router = APIRouter(prefix="/api/hearing", tags=["hearing"])


class SettingsIn(BaseModel):
    weekly: Optional[bool] = None


@router.get("")
async def hearing(ctx: AppContext = Depends(get_context)):
    return ctx.hearing.status()


@router.patch("/settings")
async def settings(body: SettingsIn, ctx: AppContext = Depends(get_context)):
    ctx.hearing.configure(**body.model_dump())
    return ctx.hearing.status()


@router.post("/run")
async def run(ctx: AppContext = Depends(get_context)):
    """Look now. The commands of the last weeks go to the internal AI."""
    try:
        await ctx.hearing.look()
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LimitReached as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ctx.hearing.status()


@router.post("/suggestions/{number}/accept")
async def accept(number: int, ctx: AppContext = Depends(get_context)):
    if not ctx.hearing.accept(number):
        raise HTTPException(status_code=404, detail="no such suggestion")
    return ctx.hearing.status()


@router.post("/suggestions/{number}/refuse")
async def refuse(number: int, ctx: AppContext = Depends(get_context)):
    if not ctx.hearing.refuse(number):
        raise HTTPException(status_code=404, detail="no such suggestion")
    return ctx.hearing.status()
