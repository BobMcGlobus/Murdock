"""Learning a person's voice at a satellite (``wyoming_murdock.voice_training``).

Only there with the wake word proxy: it is what records a satellite without
the assistant answering.
"""

from __future__ import annotations

import asyncio
import logging
import wave
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from murdock.core.context import AppContext

from .deps import get_context

_LOGGER = logging.getLogger("murdock.api.voice_training")

router = APIRouter(prefix="/api/voice-training", tags=["speakers"])


class StartIn(BaseModel):
    satellite_id: str = Field(min_length=3, max_length=120)
    speaker: str = Field(min_length=1, max_length=60)
    #: Also ask for this wake word at the end, to train it on.
    word: Optional[str] = Field(default=None, max_length=60)
    language: Literal["de", "en"] = "de"


class SaveIn(BaseModel):
    clips: List[str] = Field(min_length=1, max_length=100)


def _voices(ctx: AppContext):
    proxy = getattr(ctx, "wake_proxy", None)
    if proxy is None:
        raise HTTPException(status_code=404, detail="wake word proxy is not running")
    return proxy.voices


def _session(ctx: AppContext, session_id: str):
    session = _voices(ctx).proxy.training.get(session_id)
    if session is None or session.kind != "voice":
        raise HTTPException(status_code=404, detail="no such training")
    return session


async def _check_it_hears(ctx: AppContext, satellite_id: str) -> None:
    """Refuse a satellite that would ask and then not listen. Home Assistant
    not answering is no reason: starting will tell."""
    try:
        now = await ctx.quiet.status()
    except Exception:
        return
    if satellite_id in now["silent"]:
        raise HTTPException(status_code=409, detail="the satellite's microphone is off")
    if satellite_id not in now["hearing"]:
        raise HTTPException(status_code=409, detail="the satellite is not reachable")


@router.get("")
async def status(ctx: AppContext = Depends(get_context)):
    """The voice trainings, newest first, and what a new one can be."""
    return _voices(ctx).status()


@router.post("")
async def start(body: StartIn, ctx: AppContext = Depends(get_context)):
    """Have a satellite ask somebody questions until there is enough of
    their voice."""
    voices = _voices(ctx)
    await _check_it_hears(ctx, body.satellite_id)
    try:
        return await voices.start(body.satellite_id, body.speaker, language=body.language,
                                  word=body.word)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{session_id}/stop")
async def stop(session_id: str, ctx: AppContext = Depends(get_context)):
    """No further question: what was said so far is cut into samples."""
    _session(ctx, session_id)
    return {"stopping": _voices(ctx).stop(session_id)}


@router.get("/{session_id}/audio/{name}")
async def audio(session_id: str, name: str, ctx: AppContext = Depends(get_context)):
    _session(ctx, session_id)
    path = _voices(ctx).proxy.training.audio_path(session_id, name)
    if path is None:
        raise HTTPException(status_code=404, detail="no such recording")
    return FileResponse(path, media_type="audio/wav", content_disposition_type="inline")


def _read(path) -> bytes:
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes())


@router.post("/{session_id}/save")
async def save(session_id: str, body: SaveIn, ctx: AppContext = Depends(get_context)):
    """Make the chosen clips the person's voice samples for this satellite,
    and delete the recordings."""
    voices = _voices(ctx)
    try:
        session, paths = voices.take(session_id, body.clips)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="no such training") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        speaker, total = await asyncio.to_thread(
            lambda: ctx.speakers.enroll_many(
                session.speaker, [_read(p) for p in paths],
                satellite_id=session.satellite_id, source="satellite"))
    except Exception as exc:
        await voices.release(session)
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _LOGGER.exception("Saving the voice samples failed")
        raise HTTPException(status_code=500, detail=str(exc) or type(exc).__name__) from exc
    await voices.finish(session)
    ctx.schedule_recalibration()
    return {"speaker_id": speaker.id, "speaker_name": speaker.name,
            "saved": len(paths), "total_samples": total}


@router.delete("/{session_id}")
async def discard(session_id: str, ctx: AppContext = Depends(get_context)):
    """Forget a voice training and delete what was said in it."""
    session = _session(ctx, session_id)
    if session.active or session.state in ("cutting", "saving"):
        raise HTTPException(status_code=409, detail="the training is still going on")
    await _voices(ctx).finish(session)
    return {"deleted": session_id}
