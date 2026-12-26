"""The wake word proxy: cascades, models, labels, voiceprints, calibration.

Experimental, and only there when the proxy runs (``WAKE_PROXY_UPSTREAM``).
Behind the web API's authentication like every other route.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from pathlib import Path
from typing import List, Literal, Optional, Union

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from murdock.core.context import AppContext
from murdock.core.trimming import HOP_SECONDS, WINDOW_SECONDS
from murdock.core.wake_review import open_runs, to_judge

from .deps import get_context

router = APIRouter(prefix="/api/wake", tags=["wake"])


def _proxy(ctx: AppContext):
    proxy = getattr(ctx, "wake_proxy", None)
    if proxy is None:
        raise HTTPException(status_code=404, detail="wake word proxy is not running")
    return proxy


class SettingsIn(BaseModel):
    authority: Optional[Literal["en", "de"]] = None
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_samples: Optional[int] = Field(default=None, ge=1, le=40)
    min_margin: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class EnrollIn(BaseModel):
    speaker: Union[int, str]
    seconds: float = Field(default=180, ge=10, le=1800)


class LabelWindowIn(BaseModel):
    label: Literal["wake", "false"]
    seconds: float = Field(default=300, ge=10, le=3600)


class LabelRangeIn(BaseModel):
    label: Optional[Literal["wake", "false"]] = None
    start: str
    end: str


class LabelLastIn(BaseModel):
    label: Literal["wake", "false"] = "false"
    target: Optional[Literal["latest", "finished", "rejected"]] = None


class JudgeIn(BaseModel):
    label: Optional[Literal["wake", "false"]] = None


class QuietIn(BaseModel):
    on: bool


class SenderIn(BaseModel):
    satellite_id: str = Field(pattern=r"^assist_satellite\.[a-z0-9_]{1,100}$")


class SenderSettingsIn(BaseModel):
    refuse: bool


class ReplayIn(BaseModel):
    source: Literal["en", "de"] = "de"
    label: Optional[Literal["wake", "false"]] = None
    limit: int = Field(default=100, ge=1, le=300)


class TrimEvaluateIn(BaseModel):
    """Stored runs between two times (ISO, as in the run list), the newest
    ``limit``; windows of ``window`` seconds every ``hop``."""

    since: Optional[str] = None
    until: Optional[str] = None
    limit: int = Field(default=10, ge=1, le=50)
    window: float = Field(default=WINDOW_SECONDS, ge=0.5, le=3.0)
    hop: float = Field(default=HOP_SECONDS, ge=0.25, le=2.0)


@router.get("/status")
async def status(recent: int = 20, ctx: AppContext = Depends(get_context)):
    return _proxy(ctx).status(recent=max(0, min(recent, 300)))


@router.patch("/settings")
async def update_settings(body: SettingsIn, ctx: AppContext = Depends(get_context)):
    proxy = _proxy(ctx)
    if body.authority == "de" and "de" not in proxy.urls:
        raise HTTPException(status_code=400, detail="no German verifier configured")
    try:
        return proxy.prints.update_settings(**body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/enroll")
async def open_enrollment(body: EnrollIn, ctx: AppContext = Depends(get_context)):
    """The next wake words, on any satellite, are this person's voiceprint."""
    proxy = _proxy(ctx)
    speakers = proxy.tools.speakers() if proxy.tools else {}
    wanted = body.speaker
    match = None
    for sid, name in speakers.items():
        if (isinstance(wanted, int) and sid == wanted) or (
            isinstance(wanted, str) and name.casefold() == wanted.casefold()
        ):
            match = (sid, name)
            break
    if match is None:
        raise HTTPException(status_code=404, detail=f"no enrolled speaker {wanted!r}")
    proxy.prints.open_window(match[0], match[1], body.seconds)
    return proxy.status(recent=0)["enrolling"]


@router.delete("/enroll")
async def close_enrollment(ctx: AppContext = Depends(get_context)):
    _proxy(ctx).prints.close_window()
    return {"enrolling": None}


@router.post("/label")
async def open_label_window(body: LabelWindowIn, ctx: AppContext = Depends(get_context)):
    """The next wake words are marked as meant ("wake") or as deliberate
    false alarms ("false") — the ground truth calibration needs."""
    proxy = _proxy(ctx)
    proxy.open_label_window(body.label, body.seconds)
    return proxy.status(recent=0)["labelling"]


@router.delete("/label")
async def close_label_window(ctx: AppContext = Depends(get_context)):
    _proxy(ctx).close_label_window()
    return {"labelling": None}


@router.post("/label-range")
async def label_range(body: LabelRangeIn, ctx: AppContext = Depends(get_context)):
    """Label recorded wake words by time (ISO, as in the run list)."""
    try:
        changed = _proxy(ctx).label_range(body.label, body.start, body.end)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"labelled": changed, "label": body.label}


@router.post("/label-last")
async def label_last(body: LabelLastIn, ctx: AppContext = Depends(get_context)):
    """Mark the last wake word: a false alarm, or (on the last refusal) a
    wake word that was meant."""
    target = body.target or ("rejected" if body.label == "wake" else "latest")
    labelled = _proxy(ctx).label_last(body.label, target)
    if labelled is None:
        raise HTTPException(status_code=404, detail="no recent wake word to label")
    return labelled


def _clips(proxy) -> dict:
    """The recordings of wake words still there, by name."""
    return {p.name: p for p in proxy.runs_dir.glob("*.wav")} if proxy.runs_dir else {}


@router.get("/review")
async def review(limit: int = Query(default=0, ge=0, le=300),
                 ctx: AppContext = Depends(get_context)):
    """How many recorded wake words Murdock was unsure of still wait for
    somebody to say whether they were meant, and the newest ``limit``."""
    proxy = _proxy(ctx)
    rows, clips = proxy.history(), _clips(proxy)
    out: dict = {"open": len(open_runs(rows, clips))}
    if limit:
        out["runs"] = to_judge(rows, clips, limit, ctx.recognition.commands_since)
        for run in out["runs"]:
            run["satellite_name"] = ctx.satellite_label(run["satellite_id"])
    return out


@router.get("/review/{clip}/audio")
async def review_audio(clip: str, ctx: AppContext = Depends(get_context)):
    """The wake word as the satellite heard it, and 1.5 s after it."""
    # Looked up among the files there are, so no name leads out of the folder.
    path = _clips(_proxy(ctx)).get(clip)
    if path is None:
        raise HTTPException(status_code=404, detail="no such recording")
    ctx.quiet.touch()
    return FileResponse(path, media_type="audio/wav", filename=clip,
                        content_disposition_type="inline")


@router.put("/review/{clip}")
async def judge(clip: str, body: JudgeIn, ctx: AppContext = Depends(get_context)):
    """Say whether one recorded wake word was meant ("wake") or a false alarm
    ("false"). Null takes the judgement back."""
    proxy = _proxy(ctx)
    # By its recording: ``label_range`` goes by the second, and two satellites
    # can hear a wake word in the same one, one of them hardly audible.
    if not proxy._relabel(body.label, lambda row: row.get("clip") == clip):
        raise HTTPException(status_code=404, detail="no such wake word")
    ctx.quiet.touch()
    return {"open": len(open_runs(proxy.history(), _clips(proxy)))}


async def _quiet(ctx: AppContext, asked) -> dict:
    try:
        now = await asked
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc) or type(exc).__name__) from exc
    return {**now, **{which: [ctx.satellite_label(s) for s in now[which]]
                      for which in ("silent", "hearing")}}


@router.get("/quiet")
async def quiet(ctx: AppContext = Depends(get_context)):
    """Which satellites have their microphone off, so that wake words can be
    played without setting them off, and which would still hear them."""
    return await _quiet(ctx, ctx.quiet.status())


@router.put("/quiet")
async def set_quiet(body: QuietIn, ctx: AppContext = Depends(get_context)):
    """Switch the satellites' microphones off, or those switched off this way
    on again. That also happens by itself when nothing was played or judged
    for ``minutes``."""
    return await _quiet(ctx, ctx.quiet.start() if body.on else ctx.quiet.stop())


@router.get("/senders")
async def senders(ctx: AppContext = Depends(get_context)):
    """Satellites that send their wake words themselves (``wake_senders``)."""
    return {**await asyncio.to_thread(_proxy(ctx).sender_status),
            "port": ctx.settings.wake_sender_port}


@router.post("/senders")
async def add_sender(body: SenderIn, ctx: AppContext = Depends(get_context)):
    """A key for a satellite, told only this once; it replaces an earlier one."""
    return {"satellite_id": body.satellite_id,
            "key": _proxy(ctx).senders.add(body.satellite_id)}


@router.patch("/senders/{satellite_id}")
async def change_sender(satellite_id: str, body: SenderSettingsIn,
                        ctx: AppContext = Depends(get_context)):
    if not _proxy(ctx).senders.set_refuse(satellite_id, body.refuse):
        raise HTTPException(status_code=404, detail="no such satellite")
    return {"satellite_id": satellite_id, "refuse": body.refuse}


@router.delete("/senders/{satellite_id}")
async def remove_sender(satellite_id: str, ctx: AppContext = Depends(get_context)):
    if not _proxy(ctx).senders.remove(satellite_id):
        raise HTTPException(status_code=404, detail="no such satellite")
    return {"removed": satellite_id}


@router.get("/dataset")
async def dataset(ctx: AppContext = Depends(get_context)):
    """How many judged recordings are kept for training, by wake word."""
    return await asyncio.to_thread(_proxy(ctx).dataset.summary)


@router.get("/dataset/download")
async def download_dataset(ctx: AppContext = Depends(get_context)):
    """The judged recordings as a ZIP: ``<wake word>/positive`` and
    ``/negative``, and a ``labels.jsonl`` that says more about each."""
    kept = _proxy(ctx).dataset

    def pack() -> Path:
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as target:
            kept.write_zip(target)
        return Path(target.name)

    path = await asyncio.to_thread(pack)
    return FileResponse(path, media_type="application/zip",
                        filename=f"murdock_wake_words_{time.strftime('%Y%m%d_%H%M%S')}.zip",
                        background=BackgroundTask(path.unlink, missing_ok=True))


@router.get("/report")
async def report(days: int = 7, ctx: AppContext = Depends(get_context)):
    return _proxy(ctx).report(days=max(1, min(days, 90)))


@router.post("/replay")
async def replay(body: ReplayIn, ctx: AppContext = Depends(get_context)):
    """Send stored clips through a verifier again, for calibration."""
    try:
        return await _proxy(ctx).replay(body.source, label=body.label, limit=body.limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/trim-evaluate")
async def trim_evaluate(body: TrimEvaluateIn, ctx: AppContext = Depends(get_context)):
    """Follow stored runs through their commands again, measuring every
    window against several readings of the speaker: for calibrating
    trimming. Changes nothing."""
    try:
        return await _proxy(ctx).evaluate_trimming(
            since=body.since, until=body.until, limit=body.limit,
            window=body.window, hop=body.hop)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/voiceprints/{speaker_id}")
async def forget(speaker_id: int, ctx: AppContext = Depends(get_context)):
    if not _proxy(ctx).prints.remove(speaker_id):
        raise HTTPException(status_code=404, detail="no wake voiceprint for that speaker")
    return {"removed": speaker_id}


# --- training -----------------------------------------------------------------


class TrainingIn(BaseModel):
    """Have a satellite prompt for wake words (``wake``), words that only
    sound like one (``similar``) or nothing at all (``background``), and
    record what comes for ``seconds`` (by default enough for ``count``)."""

    satellite_id: str = Field(min_length=3, max_length=120)
    kind: Literal["wake", "similar", "background"] = "wake"
    word: Optional[str] = Field(default=None, max_length=60)
    count: int = Field(default=5, ge=1, le=20)
    seconds: Optional[float] = Field(default=None, ge=15, le=300)
    message: Optional[str] = Field(default=None, max_length=300)
    speaker: Optional[str] = Field(default=None, max_length=60)
    language: Literal["de", "en"] = "de"


@router.get("/training")
async def training_status(limit: int = 30, ctx: AppContext = Depends(get_context)):
    """The trainings, newest first, and what a new one can be."""
    return _proxy(ctx).training_status(max(1, min(limit, 200)))


@router.post("/training")
async def start_training(body: TrainingIn, ctx: AppContext = Depends(get_context)):
    proxy = _proxy(ctx)
    try:
        return await proxy.start_training(
            body.satellite_id, kind=body.kind, word=body.word, count=body.count,
            seconds=body.seconds, message=body.message, speaker=body.speaker,
            language=body.language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/training")
async def stop_training(satellite_id: Optional[str] = None,
                        ctx: AppContext = Depends(get_context)):
    """End the trainings going on (on one satellite, or all)."""
    return {"stopped": _proxy(ctx).stop_training(satellite_id)}


@router.delete("/training/{session_id}")
async def delete_training(session_id: str, ctx: AppContext = Depends(get_context)):
    """Forget a training and its recordings."""
    proxy = _proxy(ctx)
    session = proxy.training.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="no such training")
    if session.active:
        raise HTTPException(status_code=409, detail="the training is still going on")
    proxy.training.forget(session_id)
    await asyncio.to_thread(proxy.training.remove_audio, session_id)
    return {"deleted": session_id}


@router.get("/training/{session_id}/audio/{name}")
async def training_audio(session_id: str, name: str, ctx: AppContext = Depends(get_context)):
    path = _proxy(ctx).training.audio_path(session_id, name)
    if path is None:
        raise HTTPException(status_code=404, detail="no such recording")
    return FileResponse(path, media_type="audio/wav", filename=f"{session_id}-{name}",
                        content_disposition_type="inline")


# --- cascades and models ------------------------------------------------------


class StageIn(BaseModel):
    kind: Literal["model", "remote", "voice"]
    role: Literal["required", "fallback", "advisory", "off"] = "required"
    model: Optional[str] = None
    source: Optional[Literal["en", "de"]] = None
    threshold: Optional[float] = None
    frames: Optional[int] = Field(default=None, ge=1, le=10)


class CascadeIn(BaseModel):
    phrase: Optional[str] = Field(default=None, max_length=60)
    enabled: bool = True
    #: Listed even when no stage can check it: accepted unchecked, kept.
    collect: bool = False
    tail_ms: int = Field(default=300, ge=0, le=1000)
    #: Whether every required stage has to accept, or one is enough.
    #: Left out, the rule stays as it is.
    rule: Optional[Literal["all", "any"]] = None
    stages: List[StageIn] = Field(default_factory=list, max_length=8)


class EvaluateIn(BaseModel):
    """Either one model (with an optional threshold to try) or a wake word's
    whole cascade, on the stored clips. What is given along with a cascade is
    tried in place of what is saved."""

    model: Optional[str] = None
    threshold: Optional[float] = None
    frames: Optional[int] = Field(default=None, ge=1, le=10)
    wake_word: Optional[str] = None
    cascade: bool = False
    stages: Optional[List[StageIn]] = Field(default=None, max_length=8)
    tail_ms: Optional[int] = Field(default=None, ge=0, le=1000)
    rule: Optional[Literal["all", "any"]] = None
    label: Optional[Literal["wake", "false"]] = None
    limit: int = Field(default=100, ge=1, le=300)


@router.get("/cascade")
async def cascade_status(ctx: AppContext = Depends(get_context)):
    """Every wake word Murdock knows, its cascade and whether Home Assistant
    is told about it; the uploaded models."""
    return _proxy(ctx).cascade_status()


@router.put("/cascade/{wake_word}")
async def set_cascade(wake_word: str, body: CascadeIn, ctx: AppContext = Depends(get_context)):
    data = body.model_dump()
    data["stages"] = [{k: v for k, v in s.items() if v is not None} for s in data["stages"]]
    try:
        return _proxy(ctx).set_cascade(wake_word, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/cascade/{wake_word}")
async def reset_cascade(wake_word: str, ctx: AppContext = Depends(get_context)):
    """Back to the cascade made up from the verifiers (or none)."""
    if not _proxy(ctx).cascade.remove(wake_word):
        raise HTTPException(status_code=404, detail="no configured cascade for that wake word")
    return {"reset": wake_word}


@router.get("/models")
async def list_models(ctx: AppContext = Depends(get_context)):
    return _proxy(ctx).models.list()


@router.post("/models")
async def upload_model(
    files: List[UploadFile] = File(...),
    name: Optional[str] = Form(default=None),
    wake_word: Optional[str] = Form(default=None),
    ctx: AppContext = Depends(get_context),
):
    """An openWakeWord ``.onnx``, or a vsWakeWord ``.onnx`` with its ``.json``."""
    from wyoming_murdock.wake_cascade import MAX_UPLOAD_BYTES

    proxy = _proxy(ctx)
    received = []
    for upload in files:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"{upload.filename} is too large")
        received.append((upload.filename or "", data))
    try:
        return await proxy.models.add(received, name=name, wake_word=wake_word)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/models/{model_id}")
async def delete_model(model_id: str, ctx: AppContext = Depends(get_context)):
    proxy = _proxy(ctx)
    used = proxy.models_in_use(model_id)
    if used:
        raise HTTPException(status_code=409,
                            detail=f"still in the cascade of {', '.join(used)}")
    if not proxy.models.remove(model_id):
        raise HTTPException(status_code=404, detail="no such model")
    return {"removed": model_id}


@router.post("/evaluate")
async def evaluate(body: EvaluateIn, ctx: AppContext = Depends(get_context)):
    """Judge the stored wake words with a model or a cascade, offline."""
    proxy = _proxy(ctx)
    rule = "all"
    if body.cascade:
        config = proxy.config_for(body.wake_word)
        if config is None and body.stages is None:
            raise HTTPException(status_code=404, detail="no cascade for that wake word")
        config = config or {}
        stages = (config["stages"] if body.stages is None
                  else [s.model_dump(exclude_none=True) for s in body.stages])
        tail = config.get("tail_ms", 300) if body.tail_ms is None else body.tail_ms
        rule = body.rule or config.get("rule") or "all"
    elif body.model:
        if body.model not in proxy.models.meta:
            raise HTTPException(status_code=404, detail="no such model")
        stage = {"kind": "model", "model": body.model, "role": "required"}
        if body.threshold is not None:
            stage["threshold"] = body.threshold
        if body.frames is not None:
            stage["frames"] = body.frames
        # Without a wake word, every stored one: how a model takes the
        # others is how it takes things that only sound like its own.
        stages, tail = [stage], 300
    else:
        raise HTTPException(status_code=400, detail="name a model, or a wake word's cascade")
    try:
        return await proxy.evaluate(stages, wake_word=body.wake_word, label=body.label,
                                    limit=body.limit, tail_ms=tail, rule=rule)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
