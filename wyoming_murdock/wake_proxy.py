"""Murdock as Home Assistant's wake word verifier.

Home Assistant 2026.12 (Labs: "Next-generation voice") sends every voice
run to a Voice Support app: the wake word audio a satellite buffered before
its detection, then the command, so the app can second-guess the wake word
and decide where the command ends. The wake word audio never reaches a
speech-to-text provider — the pipeline cuts it off first — so this is the
only place Murdock can hear it.

Murdock speaks the app's protocol (``GET /info`` and a websocket at
``/run``) and is the app: no other one needs to run. It answers the wake
word question with a **cascade** per wake word (see ``wake_cascade``):
uploaded models run here, Voice Support apps asked as further stages where
they are installed and reachable (``en``: the official app; ``de``: the
same app built with a German model, "Voice Support (Deutsch)"), and the
wake word voiceprints. Where the command ends it decides itself, with
Silero (see ``endpointer``): its ``stt-vad-*`` events reach Home Assistant
once the wake word is accepted.

The speech-to-text handler takes the same command a moment later, cut
after the wake word; ``claim_turn`` tells it which run that was, so it
knows the satellite and has the wake word audio as well.

Which runs are checked:

* a run whose wake word has a cascade (``/info`` lists exactly those) and
  that brings the satellite's wake word audio — not every satellite sends
  it — goes through the cascade;
* a listed wake word without usable wake word audio is accepted at once
  (Home Assistant is waiting for an answer);
* a wake word configured to be collected ("collect") is listed even when
  nothing can check it: accepted unchecked, its audio kept. One unlisted
  wake word on a satellite is enough for it to send no wake word audio
  for any of its words, so a second word being trained (Arcadia beside
  Satori) must be listed for the first to be checked at all;
* everything else — a button press, a wake word nobody checks — is only
  endpointed;
* a satellite that sends no wake word audio with its runs may hand it over
  itself (``wake_senders``, ``hear``). Home Assistant asks for no verdict
  then, so the run goes on either way: a refusal is only noted, or, if that
  satellite is set to it, the command is dropped before it is transcribed.

A **training** (``wake_training``) makes a satellite's runs for a while
recordings on purpose: wake words, near misses or background, labelled,
kept whole, and never transcribed.

A wake word without a cascade of its own gets one made up from the
reachable verifiers that know it: the ``authority`` (setting ``en``|``de``)
decides, the other stands in when it cannot. That is the behaviour from
before the cascade, and what "Okay Nabu" runs on until it is given one by
hand. With no verifier reachable and no cascade, a wake word is not listed:
satellites then send no wake word audio for it, and its runs are only
endpointed.

Alongside, as data for calibrating all of this:

* **Wake word voiceprints** — the voice of the wake word itself, per
  enrolled person, learnt from accepted wake words whose command the
  ordinary speaker check attributes to them, or from an enrolment window.
* **Labels** — a window during which every wake word is marked as meant
  ("wake") or as a deliberate false alarm ("false"), labelling of past
  runs by time, and "the last one was a false alarm" over MQTT. Labelled
  clips can be **replayed** through a verifier, a model or a whole cascade.

Every run's metadata, every stage's result and the audio around the wake
word are kept in ``<data_dir>/wake_runs``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx
import numpy as np
from fastapi import FastAPI, WebSocket

from murdock.core.trimming import (
    HOP_SECONDS,
    REFERENCE_SECONDS,
    TRIM_OFF,
    TRIM_ON,
    WINDOW_SECONDS,
    Embed,
    VoiceTrack,
)

from murdock.core.wake_dataset import WakeDataset

from .endpointer import GAIN_WINDOW_MS, WAKE_SECONDS, Detector, endpointer_for
from .wake_senders import WakeSenders, serve_beside
from .wake_cascade import (
    ACCEPTED,
    DEFAULT_TAIL_MS,
    ERROR,
    KIND_MODEL,
    KIND_REMOTE,
    KIND_VOICE,
    MAX_TAIL_MS,
    MODEL_OWW,
    REJECTED,
    ROLE_ADVISORY,
    ROLE_FALLBACK,
    ROLE_OFF,
    ROLE_REQUIRED,
    RULE_ALL,
    SEARCH_MS,
    SKIPPED,
    TIMEOUT,
    CascadeConfig,
    ModelStore,
    StageResult,
    analysis_window,
    decide,
    decide_early,
    normalize_wake_word,
    stage_id,
)
from .voice_training import VoiceTraining
from .wake_training import (
    KINDS as TRAINING_KINDS,
    MAX_COUNT as TRAINING_MAX_COUNT,
    ROLE_DETECTED,
    ROLE_OPEN,
    STATE_ERROR as TRAINING_ERROR,
    STATE_LISTENING as TRAINING_LISTENING,
    STATE_STARTING as TRAINING_STARTING,
    TrainingStore,
    default_seconds,
    end_for,
    label_for,
    prompt_for,
)

_LOGGER = logging.getLogger("murdock.wake_proxy")

_RATE = 16000
_BYTES_PER_MS = 32  # 16 kHz, 16-bit, mono — fixed by the protocol
_CHUNK_BYTES = 100 * _BYTES_PER_MS
#: What the app holds at most; a run longer than this is not buffered further.
_MAX_RUN_MS = 30_000
#: Audio kept after the wake word in the stored clip, for listening back.
_CLIP_TAIL_MS = 1500
#: Clips older than the newest this many are deleted.
_KEEP_RUNS = 300
#: Rows of the run log (runs.jsonl) kept: about two months of everyday use,
#: and a bound on what reading it costs.
_KEEP_HISTORY = 5000
#: Whole runs (wake word and command) kept while trimming is on or observed,
#: to measure it again on: the newest this many, in ``wake_runs/trim``.
_KEEP_TRIM_RUNS = 100
#: Audio kept after where the command ended.
_TRIM_TAIL_MS = 300
#: Trimming follows the person whose wake word voiceprint the wake word is
#: this close to. Looser than the voiceprint's own threshold: it only picks
#: whose profile to hold the command against, and a command that never
#: sounds like that profile is not cut at all. Live, the user's own wake
#: words came out at 0.37 to 0.62 (2026-12-05), the voiceprint's own spread
#: reaches 0.61.
_TRIM_SPEAKER_DISTANCE = 0.65
#: How long the endpointer waits for the wake word to be recognised.
_TRIM_SPEAKER_WAIT_SECONDS = 1.0
_INFO_TIMEOUT = 5.0
_CONNECT_TIMEOUT = 1.0
#: A verifier's /info stored at a restart counts this long: it bridges a
#: restart of Murdock, not an outage of the verifier — a refresh that fails
#: drops it at once, because a listed wake word keeps satellites sending
#: wake word audio (and detecting at their lower threshold).
_REMOTE_STALE_SECONDS = 30 * 60
_INFO_REFRESH_SECONDS = 300
#: How long after a run started the speech-to-text handler may still claim
#: it (it starts once the wake word is accepted, within about 2 s).
_TURN_SECONDS = 20.0
#: How much of its first chunk the handler offers to find its run by.
_TURN_HEAD_BYTES = 640
#: Wake word voiceprint samples kept per person, newest win.
_MAX_PRINTS = 40
#: Speech shorter than this after trimming is not trusted on its own; the
#: whole clip is embedded instead (CAM++ needs 0.5 s at the very least).
_MIN_VOICED_SECONDS = 0.6
#: A replayed clip that has not been judged by then counts as no verdict.
_REPLAY_VERDICT_SECONDS = 3.0
#: Home Assistant waits 2 s for a verdict from run-start on; whatever has
#: not answered by this point counts as not having judged.
_VERDICT_DEADLINE_SECONDS = 1.6
#: Less wake word audio than this is not worth a check: it is accepted.
_MIN_WAKE_AUDIO_MS = 300
#: Wake word audio that never comes louder than this is not a recording of
#: anything (a satellite sending its buffer as zeros): it is accepted.
_SILENT_PEAK = 64
#: A wake word handed over by the satellite itself comes this long after or
#: before its run at most.
_BESIDE_SECONDS = 3.0
#: How much is kept of it before the wake word's end.
_SENT_WAKE_MS = 2000
#: A wake word the models refused, said by a voice this near to a known one
#: (looser than the voiceprint's own threshold) while a model was at least
#: this far on the way: noted as "a known voice would have accepted it", and
#: decided nowhere. The figures fit the 26 checked runs of December 2026
#: (three more real calls, no false alarm), too few to act on.
_DOUBT_VOICE_DISTANCE = 0.50
_DOUBT_OWW_SCORE = 0.2
_DOUBT_SHARE_OF_THRESHOLD = 0.75
#: After the run, stages that decide nothing get this long for the log.
_ADVISORY_GRACE_SECONDS = 1.0
#: The first message must be run-start, and must come soon.
_START_TIMEOUT = 5.0

EN, DE = "en", "de"
SOURCES = (EN, DE)
LABEL_WAKE, LABEL_FALSE = "wake", "false"
LABELS = (LABEL_WAKE, LABEL_FALSE)
#: Which run "label the last one" means: the newest, even one still in
#: progress (a "Fehlalarm" said into the false run itself); the newest that
#: has ended (a button pressed afterwards); the newest refusal (a missed
#: wake word, reported by waking the satellite again).
TARGET_LATEST, TARGET_FINISHED, TARGET_REJECTED = "latest", "finished", "rejected"
TARGETS = (TARGET_LATEST, TARGET_FINISHED, TARGET_REJECTED)
#: How far back "the last one" may reach.
_LABEL_MAX_AGE_SECONDS = 600
#: What a run was: checked by its cascade, accepted unchecked (listed, but
#: no usable wake word audio), collected (listed to be kept, not checked),
#: or only endpointed.
MODE_CASCADE, MODE_UNVERIFIED, MODE_NONE = "cascade", "unverified", "none"
MODE_COLLECT = "collect"

DEFAULT_SETTINGS = {
    # Which verifier decides for a wake word without a cascade of its own.
    "authority": EN,
    # Wake word voiceprints, an indicator only: cosine distance to a
    # person's centroid, samples needed, and the gap to the next person.
    "threshold": 0.40,
    "min_samples": 5,
    "min_margin": 0.05,
}

_normalize = normalize_wake_word


# ---------------------------------------------------------------------------
# Upstream seam
# ---------------------------------------------------------------------------


class Upstream:
    """A verifier's side of one run. A thin seam so tests need no socket."""

    async def send(self, message: str | bytes) -> None:  # pragma: no cover
        raise NotImplementedError

    def __aiter__(self):  # pragma: no cover
        raise NotImplementedError

    async def close(self) -> None:  # pragma: no cover
        raise NotImplementedError


class _WebsocketUpstream(Upstream):
    def __init__(self, connection) -> None:
        self._connection = connection

    async def send(self, message: str | bytes) -> None:
        await self._connection.send(message)

    async def __aiter__(self):
        from websockets.exceptions import ConnectionClosed

        try:
            async for message in self._connection:
                yield message
        except ConnectionClosed:
            return

    async def close(self) -> None:
        await self._connection.close()


async def _connect_websocket(url: str) -> Upstream:
    from websockets.asyncio.client import connect

    connection = await asyncio.wait_for(
        connect(url, max_size=None, open_timeout=_CONNECT_TIMEOUT, close_timeout=1.0),
        timeout=_CONNECT_TIMEOUT + 0.5,
    )
    return _WebsocketUpstream(connection)


def _ws_url(base: str) -> str:
    if base.startswith("https://"):
        base = "wss://" + base[len("https://"):]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://"):]
    return f"{base}/run"


# ---------------------------------------------------------------------------
# What a run looked like
# ---------------------------------------------------------------------------


@dataclass
class Verdict:
    """What a Voice Support app said about the wake word."""

    verdict: Optional[str] = None          # "accepted" | "rejected"
    reason: Optional[str] = None
    ms: Optional[float] = None             # from run-start
    boundary_ms: Optional[int] = None


@dataclass
class RunRecord:
    """What one run looked like from the middle."""

    started: float = field(default_factory=time.monotonic)
    started_at: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    satellite_id: Optional[str] = None
    wake_word_phrase: Optional[str] = None
    wake_word_audio_ms: Optional[int] = None
    silence_seconds: Optional[float] = None
    audio: bytearray = field(default_factory=bytearray)
    audio_bytes_seen: int = 0
    #: The Voice Support apps' verdicts, by source.
    verdicts: dict[str, Verdict] = field(default_factory=dict)
    mode: str = MODE_NONE
    #: What Home Assistant heard, and the stage it went by ("unverified" when
    #: nothing could judge; "none" when no verdict was asked for).
    final_verdict: Optional[str] = None
    authority: str = "none"
    reason: Optional[str] = None
    boundary_ms: Optional[int] = None
    stages: dict[str, StageResult] = field(default_factory=dict)
    stage_order: list[str] = field(default_factory=list)
    vad_start_ms: Optional[int] = None
    vad_end_ms: Optional[int] = None
    #: Why the endpointer ended the command ("silence", "no_speech",
    #: "max_seconds", "max_run_ms"), or why it did not endpoint at all.
    endpoint: Optional[str] = None
    error: Optional[str] = None
    label: Optional[str] = None
    #: The speech-to-text handler took this run's command: after how many
    #: ms from run-start, and how it found the run ("audio" or "time").
    stt_after_ms: Optional[float] = None
    stt_link: Optional[str] = None
    #: Where the speech-to-text audio starts in this run's, when the run was
    #: found by it.
    stt_start_ms: Optional[int] = None
    #: Who spoke in the command, window by window (trimming), and where the
    #: command ended with another voice counted as silence, when that was
    #: earlier than where it did end.
    voice: Optional[VoiceTrack] = None
    voice_end_ms: Optional[int] = None
    #: The trimming mode the run was endpointed under (None: off, or no wake
    #: word); whose command it followed, or why it followed nobody.
    trim_mode: Optional[str] = None
    trim_speaker: Optional[str] = None
    trim_note: Optional[str] = None
    #: The training session this run belongs to, and how: the run its
    #: prompt opened, or a wake word detected meanwhile (``wake_training``).
    training: Optional[str] = None
    training_role: Optional[str] = None
    #: Where the endpointer heard speech, ``[start, end]`` in ms of the run.
    segments: list[list[int]] = field(default_factory=list)
    #: The same while the run goes on, in seconds of the command.
    speech: list[list[float]] = field(default_factory=list)
    #: The satellite handed this wake word over itself, beside its run; the
    #: checks refuse it, though it went ahead. And on that run: the wake word
    #: that belongs to it.
    sent: bool = False
    would_refuse: bool = False
    heard: Optional["RunRecord"] = field(default=None, repr=False, compare=False)
    #: The recording this wake word was stored as.
    clip: Optional[str] = None

    def on_ha_text(self, text: str) -> Optional[dict]:
        try:
            message = json.loads(text)
        except ValueError:
            return None
        if message.get("type") == "run-start":
            self.satellite_id = message.get("satellite_id")
            self.wake_word_phrase = message.get("wake_word_phrase")
            ms = message.get("wake_word_audio_ms")
            self.wake_word_audio_ms = int(ms) if isinstance(ms, (int, float)) and ms else None
            self.silence_seconds = message.get("silence_seconds")
        return message

    def on_audio(self, chunk: bytes) -> None:
        self.audio_bytes_seen += len(chunk)
        room = _MAX_RUN_MS * _BYTES_PER_MS - len(self.audio)
        if room > 0:
            self.audio += chunk[:room]

    def on_app_event(self, source: str, event: dict) -> None:
        """A Voice Support app's answer on its verification connection."""
        kind = event.get("type")
        output = event.get("wake_word_output") or {}
        verdict = self.verdicts.setdefault(source, Verdict())
        if kind == "wake-word-end":
            verdict.verdict = ACCEPTED
            verdict.ms = (time.monotonic() - self.started) * 1000
            boundary = output.get("wake_word_audio_ms")
            verdict.boundary_ms = int(boundary) if isinstance(boundary, int) else None
        elif kind == "wake-word-rejected":
            verdict.verdict = REJECTED
            verdict.reason = output.get("reason")
            verdict.ms = (time.monotonic() - self.started) * 1000

    def on_endpointer_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "stt-vad-start" and isinstance(event.get("timestamp"), int):
            self.vad_start_ms = event["timestamp"]
        elif kind == "stt-vad-end" and isinstance(event.get("timestamp"), int):
            self.vad_end_ms = event["timestamp"]
        elif kind == "error":
            self.error = f"{event.get('code')}: {event.get('message')}"

    def verdict_of(self, source: str) -> Optional[str]:
        v = self.verdicts.get(source)
        return v.verdict if v else None

    @property
    def verdict(self) -> Optional[str]:
        """The verdict Home Assistant acted on."""
        return self.final_verdict

    @property
    def has_wake_word(self) -> bool:
        return bool(self.wake_word_phrase and self.wake_word_audio_ms)

    @property
    def pre_roll_bytes(self) -> int:
        return (self.wake_word_audio_ms or 0) * _BYTES_PER_MS

    def pre_roll(self) -> bytes:
        """The satellite's buffered audio before its detection: the wake word."""
        end = min(len(self.audio), self.pre_roll_bytes)
        return bytes(self.audio[: end - end % 2])

    def command(self) -> bytes:
        """The command after the wake word, up to where the run said it ended."""
        boundary = self.boundary_ms or self.wake_word_audio_ms or 0
        start = boundary * _BYTES_PER_MS
        end = len(self.audio)
        if self.vad_end_ms:
            end = min(end, self.vad_end_ms * _BYTES_PER_MS)
        start -= start % 2
        end -= end % 2
        return bytes(self.audio[start:end]) if end > start else b""

    def stored_clip(self) -> bytes:
        end_ms = (self.wake_word_audio_ms or 0) + _CLIP_TAIL_MS
        end = min(len(self.audio), end_ms * _BYTES_PER_MS)
        return bytes(self.audio[: end - end % 2])


@dataclass(frozen=True)
class WakeTurn:
    """The wake run a speech-to-text session took its command from: what
    Home Assistant does not tell the handler (the satellite) and what never
    reaches it (the wake word audio)."""

    satellite_id: Optional[str]
    wake_word: Optional[str]
    verdict: Optional[str]
    started_at: str
    wake_word_audio_ms: Optional[int]
    boundary_ms: Optional[int]
    wake_audio: bytes
    """The satellite's audio before its detection: the wake word."""
    link: str
    """How the run was found: "audio" (the command's first bytes are in it)
    or "time" (the only run that fits)."""
    stt_start_ms: Optional[int] = None
    """Where the speech-to-text audio starts in the run's audio, when known."""
    run: Optional[RunRecord] = field(default=None, repr=False, compare=False)
    """The run itself, still growing while the command streams."""

    @property
    def voice(self) -> Optional[VoiceTrack]:
        """Who spoke in the command, as the run's endpointer followed it."""
        return self.run.voice if self.run is not None else None

    @property
    def training(self) -> Optional[str]:
        """The training session the run belongs to: then nothing is
        transcribed."""
        return self.run.training if self.run is not None else None

    @property
    def refused(self) -> bool:
        """The satellite's wake word came separately and was refused: too
        late for Home Assistant, in time to drop the command."""
        heard = self.run.heard if self.run is not None else None
        return heard is not None and heard.final_verdict == REJECTED

    @property
    def voice_offset_seconds(self) -> float:
        """Where the speech-to-text audio starts, in seconds from the start
        of the command as the run judged it (the end of the wake word audio).
        Found by its first bytes where it could be; otherwise where Home
        Assistant was told the wake word ended, since it streams the command
        to speech-to-text from there; 0 when neither is known."""
        if not self.wake_word_audio_ms:
            return 0.0
        start = self.stt_start_ms if self.stt_start_ms is not None else self.boundary_ms
        if start is None:
            return 0.0
        return (start - self.wake_word_audio_ms) / 1000.0


@dataclass
class SpeakerView:
    """A reading of who spoke: from wake word voiceprints or the command."""

    speaker: Optional[str] = None
    speaker_id: Optional[int] = None
    distance: Optional[float] = None
    threshold: Optional[float] = None
    is_match: bool = False
    nearest: Optional[str] = None
    nearest_id: Optional[int] = None
    margin: Optional[float] = None
    samples: Optional[int] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Wake word voiceprints
# ---------------------------------------------------------------------------


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 2.0
    return 1.0 - float(np.dot(a, b) / (na * nb))


class WakePrints:
    """Per-person voiceprints of the wake word, and the proxy's settings,
    kept as one small JSON file."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self.speakers: dict[str, dict] = {}
        self.settings: dict = dict(DEFAULT_SETTINGS)
        #: (speaker_id, name, until — wall clock) while an enrolment window is open.
        self.enrolling: Optional[tuple[int, str, float]] = None
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.speakers = data.get("speakers") or {}
        self.settings.update({k: v for k, v in (data.get("settings") or {}).items()
                              if k in DEFAULT_SETTINGS})

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"speakers": self.speakers,
                                       "settings": self.settings}), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:
            _LOGGER.warning("Could not save wake voiceprints: %s", exc)

    def update_settings(self, **changes) -> dict:
        for key, value in changes.items():
            if value is None or key not in DEFAULT_SETTINGS:
                continue
            if key == "authority" and value not in SOURCES:
                raise ValueError(f"authority must be one of {', '.join(SOURCES)}")
            self.settings[key] = value
        self.save()
        return dict(self.settings)

    def add(self, speaker_id: int, name: str, embedding: np.ndarray, *,
            source: str, clip: Optional[str] = None) -> int:
        entry = self.speakers.setdefault(str(speaker_id), {"name": name, "samples": []})
        entry["name"] = name
        entry["samples"].append({
            "emb": [round(float(x), 6) for x in embedding],
            "at": datetime.now().isoformat(timespec="seconds"),
            "source": source,
            "clip": clip,
        })
        del entry["samples"][:-_MAX_PRINTS]
        self.save()
        return len(entry["samples"])

    def remove(self, speaker_id: int) -> bool:
        removed = self.speakers.pop(str(speaker_id), None) is not None
        if removed:
            self.save()
        return removed

    def remove_clip(self, clip: Optional[str]) -> int:
        """Forget samples learnt from this clip (it turned out a false alarm)."""
        if not clip:
            return 0
        removed = 0
        for entry in self.speakers.values():
            before = len(entry.get("samples", []))
            entry["samples"] = [s for s in entry.get("samples", []) if s.get("clip") != clip]
            removed += before - len(entry["samples"])
        if removed:
            self.save()
        return removed

    def _centroids(self) -> list[tuple[int, str, np.ndarray, int]]:
        out = []
        for sid, entry in self.speakers.items():
            samples = [np.asarray(s["emb"], dtype=np.float32) for s in entry.get("samples", [])]
            if samples:
                out.append((int(sid), entry.get("name", sid), np.mean(samples, axis=0),
                            len(samples)))
        return out

    def match(self, embedding: np.ndarray) -> SpeakerView:
        threshold = float(self.settings["threshold"])
        usable = [c for c in self._centroids() if c[3] >= int(self.settings["min_samples"])]
        if not usable:
            return SpeakerView(error="no wake voiceprints yet", threshold=threshold)
        scored = sorted(
            ((_cosine_distance(embedding, centroid), sid, name, n)
             for sid, name, centroid, n in usable),
            key=lambda t: t[0],
        )
        distance, sid, name, n = scored[0]
        margin = (scored[1][0] - distance) if len(scored) > 1 else None
        ok = distance <= threshold and (
            margin is None or margin >= float(self.settings["min_margin"])
        )
        return SpeakerView(
            speaker=name if ok else None, speaker_id=sid if ok else None,
            distance=distance, threshold=threshold, is_match=ok, nearest=name,
            nearest_id=sid, margin=margin, samples=n,
        )

    def stats(self) -> list[dict]:
        """Per person: samples, and how far each sits from the centroid of
        the others — the figure a threshold is chosen on."""
        rows = []
        centroids = self._centroids()
        for sid, name, _centroid, n in centroids:
            samples = [np.asarray(s["emb"], dtype=np.float32)
                       for s in self.speakers[str(sid)]["samples"]]
            loo = []
            if n >= 2:
                total = np.sum(samples, axis=0)
                loo = [_cosine_distance(s, (total - s) / (n - 1)) for s in samples]
            cross = [_cosine_distance(s, oc) for osid, _o, oc, _on in centroids
                     if osid != sid for s in samples]
            rows.append({
                "speaker_id": sid, "name": name, "samples": n,
                "loo_mean": round(float(np.mean(loo)), 4) if loo else None,
                "loo_max": round(float(np.max(loo)), 4) if loo else None,
                "to_others_min": round(float(np.min(cross)), 4) if cross else None,
            })
        return rows

    def open_window(self, speaker_id: int, name: str, seconds: float) -> None:
        self.enrolling = (speaker_id, name, time.time() + seconds)

    def close_window(self) -> None:
        self.enrolling = None

    def window_speaker(self) -> Optional[tuple[int, str]]:
        if self.enrolling and self.enrolling[2] > time.time():
            return self.enrolling[0], self.enrolling[1]
        self.enrolling = None
        return None


def pick_trim_speaker(
    view: Optional[SpeakerView], profiles: list[dict], min_margin: float,
) -> tuple[Optional[str], list[np.ndarray], Optional[str]]:
    """Whose command trimming follows: the person the wake word sounds like
    (``view``, from the wake word voiceprints), held against their profile
    — their centroid and, where there is one, their centroid for this
    microphone. Returns (name, voiceprints, why nobody)."""
    if view is None:
        return None, [], "wake word not recognised in time"
    if view.error:
        return None, [], view.error
    if view.nearest is None or view.distance is None:
        return None, [], "no wake word voiceprints"
    if view.distance > _TRIM_SPEAKER_DISTANCE:
        return None, [], f"wake word like nobody (nearest {view.nearest}, {view.distance:.2f})"
    if view.margin is not None and view.margin < min_margin:
        return None, [], f"wake word between {view.nearest} and someone else"
    for profile in profiles:
        same = profile.get("id") == view.nearest_id if profile.get("id") is not None \
            else profile.get("name") == view.nearest
        if same and profile.get("centroid") is not None:
            voice = [profile["centroid"]]
            if profile.get("satellite") is not None:
                voice.append(profile["satellite"])
            return view.nearest, voice, None
    return None, [], f"{view.nearest} has no speaker profile"


# ---------------------------------------------------------------------------
# Speaker tools: Murdock's embedder and gate, applied to wake runs
# ---------------------------------------------------------------------------


class SpeakerTools:
    """What the proxy needs from the rest of Murdock. Tests substitute it."""

    async def embed_wake(self, clip: bytes) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    async def verify_command(self, audio: bytes) -> SpeakerView:  # pragma: no cover
        raise NotImplementedError

    def speakers(self) -> dict[int, str]:  # pragma: no cover
        raise NotImplementedError

    async def embed(self, audio: bytes) -> np.ndarray:  # pragma: no cover
        """The voice in this audio, all of which is taken for speech."""
        raise NotImplementedError

    async def speech(self, audio: bytes) -> list[tuple[float, float]]:  # pragma: no cover
        """Where in it speech is, in seconds."""
        raise NotImplementedError

    def voice_model(self) -> Optional[Embed]:
        """The speaker model as a plain function (PCM in, embedding out), for
        work already off the event loop: trimming follows who speaks with
        it. None without one."""
        return None

    def voiceprints(self, satellite_id: Optional[str]) -> list[dict]:
        """The enrolled speakers' profiles: ``{"name", "centroid",
        "satellite"}``, the last the same-microphone one (or None)."""
        return []


class ContextSpeakerTools(SpeakerTools):
    def __init__(self, context) -> None:
        self.context = context

    def voice_model(self) -> Optional[Embed]:
        embedder = self.context.embedder
        return embedder.embed_pcm if embedder is not None else None

    def voiceprints(self, satellite_id: Optional[str]) -> list[dict]:
        if self.context.speakers is None:
            return []
        return self.context.speakers.voiceprints(satellite_id)

    async def _speech_only(self, audio: bytes) -> bytes:
        if self.context.vad is None:
            return audio
        try:
            result = await asyncio.to_thread(self.context.vad.analyze_pcm, audio)
        except Exception:
            _LOGGER.debug("VAD on wake audio failed", exc_info=True)
            return audio
        if not result.segments:
            return audio
        voiced = b"".join(
            audio[int(s * _RATE) * 2:int(e * _RATE) * 2] for s, e in result.segments
        )
        if len(voiced) < int(_MIN_VOICED_SECONDS * _RATE) * 2:
            return audio
        return voiced

    async def speech(self, audio: bytes) -> list[tuple[float, float]]:
        if self.context.vad is None:
            raise RuntimeError("no speech detection model")
        return (await asyncio.to_thread(self.context.vad.analyze_pcm, audio)).segments

    async def embed(self, audio: bytes) -> np.ndarray:
        return await self._embed(audio)

    async def _embed(self, audio: bytes) -> np.ndarray:
        from .handler import _MODEL_LOCK

        if self.context.embedder is None:
            raise RuntimeError("no speaker model")
        async with _MODEL_LOCK:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self.context.embedder.embed_pcm, audio)

    async def embed_wake(self, clip: bytes) -> np.ndarray:
        return await self._embed(await self._speech_only(clip))

    async def verify_command(self, audio: bytes) -> SpeakerView:
        if self.context.speakers is None or not self.context.speakers.list_speakers():
            return SpeakerView(error="nobody enrolled")
        if len(audio) < _RATE * 2:  # under a second: not worth a verdict
            return SpeakerView(error="command too short")
        embedding = await self._embed(await self._speech_only(audio))
        threshold = self.context.get_verify_threshold()
        result = await asyncio.get_running_loop().run_in_executor(
            None, lambda: self.context.speakers.verify_embedding(embedding, threshold),
        )
        if result is None:
            return SpeakerView(error="no result")
        return SpeakerView(
            speaker=result.matched_speaker if result.is_match else None,
            speaker_id=result.matched_speaker_id if result.is_match else None,
            distance=float(result.distance), threshold=float(result.threshold),
            is_match=bool(result.is_match),
        )

    def speakers(self) -> dict[int, str]:
        if self.context.speakers is None:
            return {}
        return {int(s.id): s.name for s in self.context.speakers.list_speakers()}


def speaker_tools_for(context) -> SpeakerTools:
    return ContextSpeakerTools(context)


# ---------------------------------------------------------------------------
# One run in flight
# ---------------------------------------------------------------------------


class _Feed:
    """The run's audio as it arrives, read by every upstream at its own pace
    — one may connect later than another, or be slower to take it."""

    def __init__(self, record: RunRecord) -> None:
        self.record = record
        self._changed = asyncio.Event()
        self.closed = False
        self.audio_end = False

    def feed(self, chunk: bytes) -> None:
        self.record.on_audio(chunk)
        self._changed.set()

    def close(self, *, audio_end: bool) -> None:
        self.closed = True
        self.audio_end = self.audio_end or audio_end
        self._changed.set()

    @property
    def overflowed(self) -> bool:
        """More came than a run holds (``_MAX_RUN_MS``): nothing further will."""
        return self.record.audio_bytes_seen > len(self.record.audio)

    async def wait_for(self, num_bytes: int) -> bool:
        """Wait until this much audio is here. False if it never will be."""
        while len(self.record.audio) < num_bytes:
            if self.closed or self.overflowed:
                return False
            self._changed.clear()
            if len(self.record.audio) >= num_bytes or self.closed or self.overflowed:
                continue
            await self._changed.wait()
        return True

    async def wait_beyond(self, offset: int) -> bytes:
        if await self.wait_for(offset + 1):
            return bytes(self.record.audio[offset:])
        return b""


class _Run:
    """Live state of one relayed run."""

    def __init__(self, record: RunRecord) -> None:
        self.record = record
        self.feed = _Feed(record)
        self.config: Optional[dict] = None
        self.upstreams: list[Upstream] = []
        #: Per Voice Support source: its verdict event (None: no verdict).
        self.remote: dict[str, asyncio.Future] = {}
        #: Why a source has no verification connection, when it has none.
        self.remote_missing: dict[str, tuple[str, str]] = {}
        self.stage_tasks: dict[str, asyncio.Task] = {}
        self.wake_task: Optional[asyncio.Task] = None
        self.wake_embedding: Optional[np.ndarray] = None
        self.wake_view: Optional[SpeakerView] = None
        self.send_lock = asyncio.Lock()
        self.verdict_sent = False
        self.pending_events: list[str] = []
        self.rejected = asyncio.Event()


# ---------------------------------------------------------------------------
# The proxy
# ---------------------------------------------------------------------------


class WakeProxy:
    """``/info`` + ``/run`` for Home Assistant: the cascades, the endpointer."""

    def __init__(
        self,
        upstream_url: Optional[str] = None,
        *,
        secondary_url: Optional[str] = None,
        data_dir: Optional[Path] = None,
        tools: Optional[SpeakerTools] = None,
        connect: Callable[[str], Awaitable[Upstream]] = _connect_websocket,
        fetch_info: Optional[Callable[[str], Awaitable[dict]]] = None,
        models: Optional[ModelStore] = None,
        detector_factory: Optional[Callable[[], tuple[Detector, int]]] = None,
        trimming: Optional[Callable[[], str]] = None,
        start_conversation: Optional[Callable[[str, str], Awaitable[None]]] = None,
        announce: Optional[Callable[[str, str], Awaitable[None]]] = None,
    ) -> None:
        """``upstream_url`` / ``secondary_url``: the Voice Support apps to
        ask as verifiers, English and German — both optional.
        ``detector_factory``: a fresh speech detector per run, and the chunk
        size it takes; without one, Home Assistant endpoints itself.
        ``trimming``: the trimming mode ("off", "observe", "on"), asked at
        every run. ``start_conversation(satellite_id, message)``: has Home
        Assistant say the message on a satellite and listen, for trainings;
        without it there are none. ``announce(satellite_id, message)``: has
        it said without listening afterwards."""
        self._start_conversation = start_conversation
        self._announce = announce
        self.trimming_mode: Callable[[], str] = trimming or (lambda: TRIM_OFF)
        #: The verifiers configured, by source. Configured is not reachable.
        self.urls: dict[str, str] = {}
        if upstream_url:
            self.urls[EN] = upstream_url.rstrip("/")
        if secondary_url:
            self.urls[DE] = secondary_url.rstrip("/")
        self.runs_dir = Path(data_dir) / "wake_runs" if data_dir else None
        self.tools = tools
        self.detector_factory = detector_factory
        self._connect = connect
        self._fetch_info = fetch_info or self._fetch_info_http
        self.prints = WakePrints(self.runs_dir / "prints.json" if self.runs_dir else None)
        self.cascade = CascadeConfig(self.runs_dir / "cascade.json" if self.runs_dir else None)
        self.training = TrainingStore(self.runs_dir / "training" if self.runs_dir else None)
        self.dataset = WakeDataset(self.runs_dir / "dataset" if self.runs_dir else None)
        self.senders = WakeSenders(self.runs_dir / "senders.json" if self.runs_dir else None)
        self.models = models if models is not None else ModelStore(
            Path(data_dir) / "wake_models" if data_dir else None)
        self.records: list[dict] = []          # newest last, since start
        #: runs.jsonl as last read, and the file's (mtime, size) then.
        self._history_rows: list[dict] = []
        self._history_key: Optional[tuple[int, int]] = None
        self._background: set[asyncio.Task] = set()
        self._active = 0
        #: Wake word ids each verifier says it can verify, and what they say.
        self.verifies: dict[str, set[str]] = {}
        self.phrases: dict[str, str] = {}
        #: Per verifier, when its /info last answered (wall clock) — and
        #: the verifiers whose last refresh failed, so that is said once.
        self._reachable_at: dict[str, float] = {}
        self._down: set[str] = set()
        #: (label, until — wall clock) while a labelling window is open.
        self.labelling: Optional[tuple[str, float]] = None
        #: Runs in progress, by id(), so a label can reach one before it ends.
        self._live: dict[int, RunRecord] = {}
        #: People's voices, learnt at a satellite.
        self.voices = VoiceTraining(self)
        #: Runs started in the last ``_TURN_SECONDS``, oldest first, for
        #: the speech-to-text handler to claim.
        self._recent: list[RunRecord] = []
        #: Wake words handed over before their run was here, by satellite.
        self._ahead: dict[str, RunRecord] = {}
        self._load_info()

    # -- the verifiers' /info --------------------------------------------------
    @property
    def _info_path(self) -> Optional[Path]:
        return self.runs_dir / "info.json" if self.runs_dir else None

    def _load_info(self) -> None:
        """What the verifiers said before a restart, while it is recent."""
        path = self._info_path
        if path is None or not path.exists():
            return
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        # Before 0.15.0b8 only the official app's answer was kept.
        sources = stored.get("sources") if isinstance(stored, dict) else None
        if sources is None and isinstance(stored, dict) and "info" in stored:
            sources = {EN: stored}
        for source, entry in (sources or {}).items():
            try:
                at = float(entry["at"])
                info = entry["info"]
            except (KeyError, TypeError, ValueError):
                continue
            if source in self.urls and time.time() - at < _REMOTE_STALE_SECONDS:
                self._note_wake_words(source, info)
                self._reachable_at[source] = at

    def _save_info(self, source: str, info: dict) -> None:
        path = self._info_path
        if path is None:
            return
        try:
            stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, ValueError):
            stored = {}
        sources = stored.get("sources") if isinstance(stored.get("sources"), dict) else {}
        sources[source] = {"info": info, "at": self._reachable_at[source]}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"sources": sources}), encoding="utf-8")
        except OSError:
            pass

    def _note_wake_words(self, source: str, info: dict) -> None:
        try:
            words = info.get("wake_words") or []
            self.verifies[source] = {_normalize(w.get("id")) for w in words}
            for w in words:
                if w.get("phrase"):
                    self.phrases.setdefault(_normalize(w.get("id")), str(w["phrase"]))
        except AttributeError:
            pass

    def reachable(self, source: str) -> bool:
        """Whether a verifier answered its last /info: only then is it asked."""
        at = self._reachable_at.get(source)
        return source in self.urls and at is not None \
            and time.time() - at < _REMOTE_STALE_SECONDS

    async def refresh_remote_info(self) -> None:
        """Ask every configured verifier what it verifies. One that does not
        answer is left out until it does: Murdock needs none of them."""
        for source, url in self.urls.items():
            try:
                info = await self._fetch_info(url)
                if not isinstance(info, dict):
                    raise ValueError("not an /info document")
            except Exception as exc:
                self._reachable_at.pop(source, None)
                if source not in self._down:
                    self._down.add(source)
                    _LOGGER.info("[wake] %s verifier at %s not reachable (%s) — "
                                 "left out until it answers", source, url, exc)
                else:
                    _LOGGER.debug("[wake] %s verifier still not reachable: %s", source, exc)
                continue
            if source in self._down:
                self._down.discard(source)
                _LOGGER.info("[wake] %s verifier at %s reachable again", source, url)
            self._note_wake_words(source, info)
            self._reachable_at[source] = time.time()
            self._save_info(source, info)

    async def keep_info_fresh(self) -> None:
        """Ask the verifiers now and then; load the model frontend once."""
        while True:
            try:
                await self.refresh_remote_info()
            except Exception:
                _LOGGER.debug("Verifier info refresh failed", exc_info=True)
            if self.models.needs_frontend():
                await self.models.ensure_frontend()
            await asyncio.sleep(_INFO_REFRESH_SECONDS)

    async def _fetch_info_http(self, url: str) -> dict:
        async with httpx.AsyncClient(timeout=_INFO_TIMEOUT) as client:
            resp = await client.get(f"{url}/info")
            resp.raise_for_status()
            return resp.json()

    # -- Murdock's own /info ---------------------------------------------------
    def info_document(self) -> dict:
        """Murdock's /info: protocol version 1, the wake words it checks."""
        from murdock import __version__

        return {
            "api_version": 1,
            "name": "Murdock",
            "version": __version__,
            "max_run_ms": _MAX_RUN_MS,
            "wake_words": self.listed_wake_words(),
        }

    def build_app(self) -> FastAPI:
        app = FastAPI(title="Murdock wake word proxy", docs_url=None, redoc_url=None,
                      openapi_url=None)

        @app.get("/info")
        async def info():
            return self.info_document()

        @app.get("/health")
        async def health():
            return {"ok": True, "endpointing": self.detector_factory is not None,
                    "remote": {s: {"url": u, "reachable": self.reachable(s)}
                               for s, u in self.urls.items()}}

        @app.websocket("/run")
        async def run(websocket: WebSocket):
            await self.relay(websocket)

        return app

    # -- cascades ------------------------------------------------------------
    def auto_config(self, word: str) -> Optional[dict]:
        """The cascade of a wake word nobody configured: the reachable
        verifiers that know it, the authority deciding and the other
        standing in."""
        word = _normalize(word)
        sources = [s for s in SOURCES
                   if self.reachable(s) and word in self.verifies.get(s, set())]
        if not sources:
            return None
        wanted = self.prints.settings.get("authority")
        authority = wanted if wanted in sources else sources[0]
        stages = [{"kind": KIND_REMOTE, "source": authority, "role": ROLE_REQUIRED}]
        stages += [{"kind": KIND_REMOTE, "source": s, "role": ROLE_FALLBACK}
                   for s in SOURCES if self.reachable(s) and s != authority]
        if self.tools is not None:
            stages.append({"kind": KIND_VOICE, "role": ROLE_ADVISORY})
        for stage in stages:
            stage["id"] = stage_id(stage)
        return {"id": word, "phrase": self.phrases.get(word) or word.replace("_", " "),
                "enabled": True, "tail_ms": DEFAULT_TAIL_MS, "stages": stages, "auto": True}

    def config_for(self, word: Optional[str]) -> Optional[dict]:
        word = _normalize(word)
        if not word:
            return None
        return self.cascade.words.get(word) or self.auto_config(word)

    def _stage_usable(self, stage: dict, word: str) -> bool:
        if stage["role"] == ROLE_OFF:
            return False
        if stage["kind"] == KIND_MODEL:
            return self.models.get(stage.get("model")) is not None
        if stage["kind"] == KIND_REMOTE:
            source = stage.get("source")
            return self.reachable(source) and word in self.verifies.get(source, set())
        return False   # a voice alone checks nobody's words

    def usable(self, config: Optional[dict]) -> bool:
        return bool(config and config.get("enabled", True) and any(
            self._stage_usable(s, config["id"]) for s in config.get("stages", [])))

    @staticmethod
    def collects(config: Optional[dict]) -> bool:
        """Listed although nothing may check it: its wake words are kept.
        Satellites detect a listed word at their lower threshold, expecting
        it to be checked, so a collected word that nothing checks fires
        more often, and every one of those is kept for labelling."""
        return bool(config and config.get("enabled", True) and config.get("collect"))

    def listed(self, config: Optional[dict]) -> bool:
        return self.usable(config) or self.collects(config)

    def known_words(self) -> list[str]:
        words = set(self.cascade.words)
        for source in SOURCES:
            if source in self.urls:
                words |= self.verifies.get(source, set())
        return sorted(w for w in words if w)

    def listed_wake_words(self) -> list[dict]:
        """The wake words Home Assistant may ask about: those with a usable
        cascade, and those collected. Home Assistant asks satellites for
        wake word audio only for these, and waits for a verdict only on
        these."""
        out = []
        for word in self.known_words():
            config = self.config_for(word)
            if self.listed(config):
                out.append({"id": word, "phrase": config.get("phrase") or word})
        return out

    def set_cascade(self, word: str, data: dict) -> dict:
        for raw in data.get("stages") or []:
            if raw.get("kind") == KIND_MODEL and raw.get("model") not in self.models.meta:
                raise ValueError(f"no uploaded model {raw.get('model')!r}")
        if data.get("rule") is None:
            # A page that does not know the rule must not reset it.
            data = {**data, "rule": self.cascade.words.get(_normalize(word), {}).get("rule")}
        return self.cascade.set(word, data, sources=SOURCES)

    def cascade_status(self) -> dict:
        words = []
        for word in self.known_words():
            config = self.config_for(word)
            if config is None:
                continue
            stages = [{**s, "usable": self._stage_usable(s, word)}
                      for s in config.get("stages", [])]
            words.append({**config, "stages": stages,
                          "rule": config.get("rule", RULE_ALL),
                          "source": "auto" if config.get("auto") else "configured",
                          "listed": self.listed(config), "checked": self.usable(config)})
        return {
            "words": words,
            "models": self.models.list(),
            "frontend": {"ready": self.models.frontend is not None,
                         "error": self.models.frontend_error},
            "remote": {s: {"url": self.urls.get(s), "reachable": self.reachable(s),
                           "verifies": sorted(self.verifies.get(s, ()))}
                       for s in SOURCES},
            "endpointing": self.detector_factory is not None,
            "trimming": self.trimming_mode(),
            "deadline_ms": int(_VERDICT_DEADLINE_SECONDS * 1000),
        }

    def models_in_use(self, model_id: str) -> list[str]:
        return sorted(word for word, config in self.cascade.words.items()
                      if any(s.get("model") == model_id for s in config.get("stages", [])))

    # -- one run -----------------------------------------------------------
    async def relay(self, websocket: WebSocket) -> None:
        self._active += 1
        try:
            await self._relay(websocket)
        finally:
            self._active -= 1

    async def _read_start(self, websocket: WebSocket, run: _Run) -> Optional[dict]:
        """The run-start Home Assistant opens with; None if it hung up first."""
        try:
            message = await asyncio.wait_for(websocket.receive(), timeout=_START_TIMEOUT)
        except asyncio.TimeoutError:
            return None
        if message.get("type") == "websocket.disconnect":
            return None
        if message.get("text") is not None:
            parsed = run.record.on_ha_text(message["text"])
            if parsed and parsed.get("type") == "run-start":
                return parsed
        elif message.get("bytes") is not None:
            run.feed.feed(message["bytes"])
        # Not a run-start: endpoint whatever this is, check nothing.
        return {"type": "run-start", "satellite_id": None, "wake_word_phrase": None,
                "wake_word_audio_ms": 0, "silence_seconds": None}

    def _plan(self, run: _Run) -> None:
        record = run.record
        self._mark_training(record)
        config = self.config_for(record.wake_word_phrase) if record.wake_word_phrase else None
        checked = self.usable(config)
        if not checked and not self.collects(config):
            record.mode = MODE_NONE
            return
        if checked:
            run.config = config
            record.stage_order = [s["id"] for s in config["stages"] if s["role"] != ROLE_OFF]
        if record.has_wake_word and record.wake_word_audio_ms >= _MIN_WAKE_AUDIO_MS:
            record.mode = MODE_CASCADE if checked else MODE_COLLECT
            if not checked:
                record.reason = "collected, not checked"
        else:
            record.mode = MODE_UNVERIFIED
            record.reason = "no wake word audio"

    def _mark_training(self, record: RunRecord) -> None:
        """A run on a satellite in training belongs to it: the run the
        prompt opened (no wake word audio), or a wake word the satellite
        detected meanwhile, labelled by what was being trained."""
        session = self.training.active_for(record.satellite_id)
        if session is None:
            return
        record.training = session.id
        if record.has_wake_word:
            record.training_role = ROLE_DETECTED
            if record.label is None:
                record.label = label_for(session.kind, session.word, record.wake_word_phrase)
        else:
            record.training_role = ROLE_OPEN
        if session.state == TRAINING_STARTING:
            session.state = TRAINING_LISTENING

    async def _relay(self, websocket: WebSocket) -> None:
        await websocket.accept()
        record = RunRecord()
        self._live[id(record)] = record
        run = _Run(record)
        start = await self._read_start(websocket, run)
        if start is None:
            self._live.pop(id(record), None)
            return
        self._remember(record)
        self._plan(run)

        async def from_ha() -> None:
            try:
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        return
                    text, data = message.get("text"), message.get("bytes")
                    if data is not None:
                        run.feed.feed(data)
                        self._maybe_start_wake_check(run)
                    elif text is not None:
                        try:
                            parsed = json.loads(text)
                        except ValueError:
                            continue
                        if parsed.get("type") == "audio-end":
                            run.feed.close(audio_end=True)
            finally:
                run.feed.close(audio_end=False)

        # Home Assistant's audio is taken from the start, whatever else is
        # still getting ready: every reader is given the run from the beginning.
        reader = asyncio.create_task(from_ha())
        tasks: list[asyncio.Task] = [reader]
        if record.mode == MODE_CASCADE:
            tasks += await self._open_remote_stages(run, start)
        else:
            run.verdict_sent = record.mode == MODE_NONE

        self._maybe_start_wake_check(run)
        endpointing = asyncio.create_task(self._endpoint(run, websocket))
        rejected = asyncio.create_task(run.rejected.wait())
        decider: Optional[asyncio.Task] = None
        if record.mode == MODE_CASCADE:
            decider = asyncio.create_task(self._decide(run, websocket))
        elif record.mode in (MODE_UNVERIFIED, MODE_COLLECT):
            record.final_verdict, record.authority = ACCEPTED, record.mode
            record.boundary_ms = record.wake_word_audio_ms
            await self._send_verdict(run, websocket, ACCEPTED)
        tasks += [endpointing, rejected]
        try:
            # The run lasts as long as Home Assistant streams: once the
            # command has ended it stops and closes the run itself. Or until
            # Murdock refuses the wake word.
            while True:
                if run.rejected.is_set():
                    # Home Assistant ends the run on a refusal; it gets a moment.
                    await asyncio.wait({reader}, timeout=1.0)
                    break
                if reader.done():
                    break
                await asyncio.wait({reader, rejected}, return_when=asyncio.FIRST_COMPLETED)
            if decider is not None and not decider.done():
                await asyncio.wait({decider}, timeout=0.5)
            # Stages that decide nothing are wanted for the log, not waited on long.
            still = [t for t in run.stage_tasks.values() if not t.done()]
            if still:
                await asyncio.wait(still, timeout=_ADVISORY_GRACE_SECONDS)
        except Exception:
            _LOGGER.debug("Wake proxy run failed", exc_info=True)
        finally:
            everything = tasks + list(run.stage_tasks.values()) + (
                [decider] if decider is not None else [])
            for task in everything:
                if not task.done():
                    task.cancel()
            for task in everything:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            self._collect_stages(run)
            self._finish(record, run)
            for up in run.upstreams:
                await self._close(up)
            try:
                await websocket.close()
            except Exception:
                pass

    async def _feed_target(self, target: Upstream, start: dict, feed: _Feed) -> None:
        """Send one upstream the run: its run-start, every byte, audio-end."""
        try:
            await target.send(json.dumps(start))
            offset = 0
            while True:
                chunk = await feed.wait_beyond(offset)
                if not chunk:
                    break
                await target.send(chunk)
                offset += len(chunk)
            if feed.audio_end:
                await target.send(json.dumps({"type": "audio-end"}))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass  # that upstream has let the run go

    async def _trim_track(self, run: _Run) -> Optional[Callable[[int], Optional[VoiceTrack]]]:
        """How the endpointer makes the run's voice track, or None (and why,
        in the record) when nobody is followed. Waits a moment for the wake
        word check: the command meanwhile piles up and is judged after."""
        record = run.record
        embed = self.tools.voice_model() if self.tools is not None else None
        if embed is None:
            record.trim_note = "no speaker model"
            return None
        if run.wake_task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(run.wake_task),
                                       timeout=_TRIM_SPEAKER_WAIT_SECONDS)
            except Exception:
                pass
        try:
            profiles = await asyncio.to_thread(self.tools.voiceprints, record.satellite_id)
        except Exception as exc:
            _LOGGER.debug("No speaker profiles for trimming: %s", exc)
            profiles = []
        name, voice, why = pick_trim_speaker(
            run.wake_view, profiles, float(self.prints.settings["min_margin"]))
        record.trim_speaker, record.trim_note = name, why
        if name is None:
            return None
        return lambda frame_bytes: VoiceTrack.for_speaker(voice, embed, frame_bytes)

    async def _endpoint(self, run: _Run, websocket: WebSocket) -> None:
        """Say where speech begins and where the command ends (see
        ``endpointer``), timed from the first byte of the run.

        Nothing is said when Home Assistant asked for no endpointing or
        there is no detector: its own segmenter then decides, as it does
        when no app runs at all."""
        record = run.record
        if record.silence_seconds is None:
            record.endpoint = "not asked"
            return
        if self.detector_factory is None:
            record.endpoint = "no detector"
            return
        split_ms = record.wake_word_audio_ms or 0
        split = split_ms * _BYTES_PER_MS
        head = GAIN_WINDOW_MS * _BYTES_PER_MS
        await run.feed.wait_for(split + head)
        # The wake word, not the whole pre-roll: what is further back sets
        # neither the level nor what Silero carries over.
        wake = bytes(record.audio[max(0, split - int(WAKE_SECONDS * 1000) * _BYTES_PER_MS):split])
        command = bytes(record.audio[split:split + head])
        # Trimming follows the person who said the wake word, against their
        # profile: only where there is a wake word, a speaker model, and
        # someone it sounds like. Never in a training, which keeps it all.
        training = record.training is not None
        session = self.training.get(record.training) if training else None
        mode = self.trimming_mode()
        track = None
        if mode != TRIM_OFF and record.has_wake_word and not training:
            record.trim_mode = mode
            track = await self._trim_track(run)
        try:
            # Off the loop, like every step below: a detector is made and
            # warmed on the wake word, and what piled up meanwhile judged.
            endpointer = await asyncio.to_thread(
                endpointer_for, self.detector_factory, float(record.silence_seconds),
                wake, command, track=track, end_on_other_voice=mode == TRIM_ON,
                settings=end_for(session.kind if session else None) if training else None)
        except Exception as exc:
            _LOGGER.warning("[wake] no endpointing for this run: %s", exc)
            record.endpoint = f"error: {exc}"
            return
        record.voice, record.speech = endpointer.voice, endpointer.segments
        try:
            await self._follow(run, websocket, endpointer, split_ms)
        finally:
            record.segments = [[split_ms + round(start * 1000), split_ms + round(end * 1000)]
                               for start, end in endpointer.segments]

    async def _follow(self, run: _Run, websocket: WebSocket, endpointer, split_ms: int) -> None:
        """Feed the run's command to its endpointer until it ends, and tell
        Home Assistant where speech began and where the command ended."""
        record = run.record
        offset, spoke = split_ms * _BYTES_PER_MS, False
        while True:
            chunk = await run.feed.wait_beyond(offset)
            if not chunk:
                break
            offset += len(chunk)
            ended = await asyncio.to_thread(endpointer.process, chunk)
            if not spoke and endpointer.speech_started_at is not None:
                spoke = True
                await self._emit(run, websocket, {
                    "type": "stt-vad-start",
                    "timestamp": split_ms + round(endpointer.speech_started_at * 1000)})
            if ended:
                record.endpoint = endpointer.reason
                voice_end = endpointer.voice_ended_at
                if voice_end is not None and voice_end < endpointer.ended_at - 1e-9:
                    record.voice_end_ms = split_ms + round(voice_end * 1000)
                await self._emit(run, websocket, {
                    "type": "stt-vad-end",
                    "timestamp": split_ms + round(endpointer.ended_at * 1000)})
                return
        if run.feed.overflowed:
            # As much as a run holds: the command ends there.
            record.endpoint = "max_run_ms"
            await self._emit(run, websocket, {
                "type": "stt-vad-end", "timestamp": len(record.audio) // _BYTES_PER_MS})
            return
        record.endpoint = "audio ended"

    async def _emit(self, run: _Run, websocket: WebSocket, event: dict) -> None:
        """An endpointing event for Home Assistant: held back until the wake
        word is accepted (the verdict comes first), dropped if it is refused."""
        run.record.on_endpointer_event(event)
        message = json.dumps(event)
        async with run.send_lock:
            if not run.verdict_sent:
                run.pending_events.append(message)
            elif not run.rejected.is_set():
                try:
                    await websocket.send_text(message)
                except Exception:
                    pass

    # -- the speech-to-text side ---------------------------------------------
    def _remember(self, record: RunRecord) -> None:
        self._prune_recent(time.monotonic())
        self._recent.append(record)
        ahead = self._ahead.pop(record.satellite_id or "", None)
        if ahead is not None and not record.has_wake_word \
                and record.started - ahead.started <= _BESIDE_SECONDS:
            record.heard = ahead

    def _prune_recent(self, now: float) -> None:
        self._recent = [r for r in self._recent if now - r.started <= _TURN_SECONDS]

    def claim_turn(self, *, arrived_at: Optional[float] = None,
                   satellite_id: Optional[str] = None,
                   head: bytes = b"") -> Optional[WakeTurn]:
        """The run a speech-to-text session's command comes from, if it is
        certain which: Home Assistant gives the handler neither the
        satellite nor the wake word audio, and the run has both.

        ``arrived_at`` is when the session's first audio came (monotonic),
        ``head`` its first bytes (16 kHz mono PCM). A run whose audio holds
        those bytes is the one; failing that, the one run still streaming
        that nobody has claimed. Each run is claimed once; refused runs
        never reach speech-to-text and are not offered."""
        now = time.monotonic()
        arrived_at = now if arrived_at is None else arrived_at
        self._prune_recent(now)
        candidates = [
            r for r in self._recent
            if r.stt_link is None and r.final_verdict != REJECTED and r.started <= arrived_at
            and (not satellite_id or r.satellite_id in (None, satellite_id))
        ]
        chosen: Optional[RunRecord] = None
        link = None
        stt_start_ms = None
        head = bytes(head[:_TURN_HEAD_BYTES])
        if len(head) == _TURN_HEAD_BYTES and any(head):
            by_audio = [r for r in candidates if head in r.audio]
            if len(by_audio) == 1:
                chosen, link = by_audio[0], "audio"
                stt_start_ms = chosen.audio.find(head) // _BYTES_PER_MS
        if chosen is None:
            live = [r for r in candidates if id(r) in self._live]
            pool = live or candidates
            if len(pool) == 1:
                chosen, link = pool[0], "time"
            elif pool:
                _LOGGER.debug("[wake] %d runs could be this command's; none taken", len(pool))
        if chosen is None or link is None:
            return None
        chosen.stt_link = link
        chosen.stt_after_ms = round((arrived_at - chosen.started) * 1000, 1)
        chosen.stt_start_ms = stt_start_ms
        return WakeTurn(
            satellite_id=chosen.satellite_id, wake_word=chosen.wake_word_phrase,
            verdict=chosen.final_verdict, started_at=chosen.started_at,
            wake_word_audio_ms=chosen.wake_word_audio_ms, boundary_ms=chosen.boundary_ms,
            wake_audio=chosen.pre_roll() if chosen.has_wake_word else b"", link=link,
            stt_start_ms=stt_start_ms, run=chosen,
        )

    # -- wake words a satellite hands over itself --------------------------------
    def hear(self, satellite_id: str, phrase: str, audio: bytes, wake_ms: int) -> None:
        """Take a wake word that a satellite sent beside its run, up to
        ``wake_ms`` into the audio, and check it like any other."""
        record = RunRecord(satellite_id=satellite_id, wake_word_phrase=phrase,
                           wake_word_audio_ms=wake_ms, sent=True)
        record.on_audio(audio)
        beside = next((r for r in reversed(self._recent) if r.satellite_id == satellite_id
                       and record.started - r.started <= _BESIDE_SECONDS), None)
        if beside is None:
            self._ahead[satellite_id] = record
        elif not beside.has_wake_word and beside.heard is None:
            beside.heard = record
        task = asyncio.create_task(self._judge_sent(record))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _judge_sent(self, record: RunRecord) -> None:
        self._mark_training(record)
        config = self.config_for(record.wake_word_phrase)
        verdict, decider = ACCEPTED, None
        samples = np.frombuffer(record.audio, dtype="<i2").astype(np.int32)
        if int(np.max(np.abs(samples))) < _SILENT_PEAK:
            record.mode, record.reason = MODE_UNVERIFIED, "silent wake word audio"
            record.authority = "unverified"
        elif self.usable(config):
            record.mode = MODE_CASCADE
            stages = [s for s in config["stages"] if s["role"] != ROLE_OFF]
            record.stage_order = [s["id"] for s in stages]
            # A voice is compared once it is known where the wake word is.
            for voices in (False, True):
                some = [s for s in stages if (s["kind"] == KIND_VOICE) == voices]
                row = {"wake_word": record.wake_word_phrase,
                       "wake_word_audio_ms": record.wake_word_audio_ms}
                results = await asyncio.gather(*(
                    self._offline_stage(s, row, bytes(record.audio), MAX_TAIL_MS,
                                        search_ms=record.wake_word_audio_ms) for s in some))
                for result in results:
                    result.ms = (time.monotonic() - record.started) * 1000
                    record.stages[result.id] = result
                if not voices:
                    self._cut_to_wake_word(record)
            verdict, decider = decide([record.stages[sid] for sid in record.stage_order],
                                      config.get("rule", RULE_ALL))
            record.authority = decider.id if decider else "unverified"
        else:
            record.mode = record.authority = MODE_COLLECT
            record.reason = "collected, not checked"
        record.boundary_ms = record.wake_word_audio_ms
        if verdict == REJECTED:
            record.reason = _why_refused(decider)
            record.would_refuse = not self.senders.refuses(record.satellite_id)
        record.final_verdict = ACCEPTED if record.would_refuse else verdict
        self._finish(record, None)

    @staticmethod
    def _cut_to_wake_word(record: RunRecord) -> None:
        """The satellite's report came late by who knows how much. Where a
        model went off is where the satellite did: put the mark there, and
        keep as much before it as other satellites send."""
        found = [r.detail["before_end_ms"] for r in record.stages.values()
                 if r.verdict == ACCEPTED and r.detail.get("before_end_ms") is not None]
        end_ms = len(record.audio) // _BYTES_PER_MS
        if not found or end_ms - min(found) < _MIN_WAKE_AUDIO_MS:
            return
        # Of several models the last: the wake word is over by then.
        wake_ms = end_ms - min(found)
        start_ms = max(0, wake_ms - _SENT_WAKE_MS)
        del record.audio[:start_ms * _BYTES_PER_MS]
        record.wake_word_audio_ms = wake_ms - start_ms

    def sender_status(self) -> dict:
        """The satellites with a key and when each last sent something, and
        those that could be given one: not a satellite whose wake words
        come through Home Assistant."""
        last: dict[str, dict] = {}
        need_none = set()
        for row in self.history():
            if row.get("sent"):
                last[row["satellite_id"]] = row
            elif row.get("wake_word_audio_ms"):
                need_none.add(row.get("satellite_id"))
        senders = self.senders.listing()
        for sender in senders:
            row = last.get(sender["satellite_id"]) or {}
            sender.update(last_at=_epoch(row.get("at")), last_word=row.get("wake_word"))
        known = {s["satellite_id"] for s in senders}
        return {"senders": senders,
                "satellites": [s for s in self.training_satellites()
                               if s not in known and s not in need_none]}

    async def _open_remote_stages(self, run: _Run, start: dict) -> list[asyncio.Task]:
        """Connect the Voice Support apps this run's cascade asks."""
        word = run.config["id"]
        sources = []
        for stage in run.config["stages"]:
            if stage["kind"] != KIND_REMOTE or stage["role"] == ROLE_OFF:
                continue
            source = stage["source"]
            if source not in self.urls:
                run.remote_missing[source] = (SKIPPED, "not configured")
            elif not self.reachable(source):
                run.remote_missing[source] = (SKIPPED, "not reachable")
            elif word not in self.verifies.get(source, set()):
                run.remote_missing[source] = (SKIPPED, "does not verify this wake word")
            elif source not in sources:
                sources.append(source)

        async def connect(source: str):
            try:
                return source, await self._connect(_ws_url(self.urls[source]))
            except Exception as exc:
                _LOGGER.info("[wake] %s verifier not reachable for a run: %s", source, exc)
                return source, None

        tasks = []
        for source, upstream in await asyncio.gather(*(connect(s) for s in sources)):
            if upstream is None:
                run.remote_missing[source] = (ERROR, "unreachable")
                continue
            run.upstreams.append(upstream)
            future: asyncio.Future = asyncio.get_running_loop().create_future()
            run.remote[source] = future
            feeder = asyncio.create_task(self._feed_target(upstream, start, run.feed))
            tasks += [feeder, asyncio.create_task(
                self._remote_answers(run.record, source, upstream, future, feeder))]
        return tasks

    async def _remote_answers(self, record: RunRecord, source: str, upstream: Upstream,
                              future: asyncio.Future, feeder: asyncio.Task) -> None:
        """A verification connection's first verdict; then it is let go."""
        try:
            async for message in upstream:
                if not isinstance(message, str):
                    continue
                try:
                    event = json.loads(message)
                except ValueError:
                    continue
                if event.get("type") in ("wake-word-end", "wake-word-rejected", "error"):
                    record.on_app_event(source, event)
                    if not future.done():
                        future.set_result(event)
                    break
        finally:
            if not future.done():
                future.set_result(None)
            feeder.cancel()

    async def _stage(self, run: _Run, stage: dict) -> StageResult:
        record = run.record
        result = StageResult(id=stage["id"], kind=stage["kind"], role=stage["role"])
        try:
            if stage["kind"] == KIND_MODEL:
                await self._model_stage(result, stage, run)
            elif stage["kind"] == KIND_REMOTE:
                source = stage["source"]
                if source in run.remote_missing:
                    result.verdict, result.reason = run.remote_missing[source]
                else:
                    _remote_result(result, await run.remote[source])
            elif stage["kind"] == KIND_VOICE:
                if self.tools is None:
                    result.reason = "no speaker model"
                else:
                    await run.feed.wait_for(record.pre_roll_bytes)
                    self._maybe_start_wake_check(run)
                    if run.wake_task is not None:
                        await run.wake_task
                    _voice_result(result, run.wake_view)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            result.verdict, result.reason = ERROR, str(exc) or type(exc).__name__
        result.ms = (time.monotonic() - record.started) * 1000
        return result

    async def _model_stage(self, result: StageResult, stage: dict, run: _Run) -> None:
        record = run.record
        model = self.models.get(stage.get("model"))
        if model is None:
            result.verdict = ERROR
            result.reason = self.models.errors.get(stage.get("model")) or "model not loaded"
            return
        tail = int(run.config.get("tail_ms", DEFAULT_TAIL_MS))
        await run.feed.wait_for((record.wake_word_audio_ms + tail) * _BYTES_PER_MS)
        window = analysis_window(bytes(record.audio), record.wake_word_audio_ms, tail)
        score = await asyncio.to_thread(model.score, window, stage.get("threshold"),
                                        stage.get("frames"))
        _model_result(result, score)

    async def _decide(self, run: _Run, websocket: WebSocket) -> None:
        """Run the cascade, and tell Home Assistant as soon as it is certain."""
        record = run.record
        deadline = record.started + _VERDICT_DEADLINE_SECONDS
        stages = [s for s in run.config["stages"] if s["role"] != ROLE_OFF]
        by_id = {s["id"]: s for s in stages}
        rule = run.config.get("rule", RULE_ALL)

        # Wake word audio that is not a recording is no evidence either way.
        # (No stage loses time to this: each needs the wake word audio too.)
        try:
            await asyncio.wait_for(run.feed.wait_for(record.pre_roll_bytes),
                                   timeout=max(0.0, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            pass
        pre_roll = np.frombuffer(record.pre_roll(), dtype="<i2")
        if not len(pre_roll) or int(np.max(np.abs(pre_roll.astype(np.int32)))) < _SILENT_PEAK:
            record.mode, record.reason = MODE_UNVERIFIED, "silent wake word audio"
            record.final_verdict, record.authority = ACCEPTED, "unverified"
            record.boundary_ms = record.wake_word_audio_ms
            await self._send_verdict(run, websocket, ACCEPTED)
            return
        for stage in stages:
            run.stage_tasks[stage["id"]] = asyncio.create_task(self._stage(run, stage))

        results: dict[str, StageResult] = {}
        pending = {task: sid for sid, task in run.stage_tasks.items()}
        outcome = decide_early(stages, results, rule)
        while outcome is None and pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done, _ = await asyncio.wait(set(pending), timeout=remaining,
                                         return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                sid = pending.pop(task)
                results[sid] = _task_result(task, by_id[sid])
            outcome = decide_early(stages, results, rule)
        if outcome is None:
            for task, sid in pending.items():
                stage = by_id[sid]
                if stage["role"] in (ROLE_REQUIRED, ROLE_FALLBACK):
                    results[sid] = StageResult(id=sid, kind=stage["kind"], role=stage["role"],
                                               verdict=TIMEOUT, reason="no answer in time")
            outcome = decide([results[s["id"]] for s in stages if s["id"] in results], rule)
        verdict, decider = outcome
        record.stages.update(results)
        record.final_verdict = verdict
        record.authority = decider.id if decider else "unverified"
        record.boundary_ms = (decider.boundary_ms if decider and decider.boundary_ms
                              else record.wake_word_audio_ms)
        if verdict == REJECTED and decider is not None:
            record.reason = _why_refused(decider)
        await self._send_verdict(run, websocket, verdict)

    async def _send_verdict(self, run: _Run, websocket: WebSocket, verdict: str) -> None:
        record = run.record
        if verdict == ACCEPTED:
            message = {"type": "wake-word-end", "wake_word_output": {
                "wake_word_phrase": record.wake_word_phrase,
                "wake_word_audio_ms": int(record.boundary_ms or record.wake_word_audio_ms or 0),
            }}
        else:
            message = {"type": "wake-word-rejected", "wake_word_output": {
                "wake_word_phrase": record.wake_word_phrase, "reason": record.reason,
            }}
        async with run.send_lock:
            try:
                await websocket.send_text(json.dumps(message))
            except Exception:
                pass
            run.verdict_sent = True
            if verdict == REJECTED:
                run.pending_events.clear()
                run.rejected.set()
                return
            for pending in run.pending_events:
                try:
                    await websocket.send_text(pending)
                except Exception:
                    break
            run.pending_events.clear()

    def _collect_stages(self, run: _Run) -> None:
        """Every stage's final word for the log, the late ones included."""
        if run.config is None:
            return
        by_id = {s["id"]: s for s in run.config["stages"]}
        for sid, task in run.stage_tasks.items():
            stage = by_id[sid]
            if task.done() and not task.cancelled():
                result = _task_result(task, stage)
                earlier = run.record.stages.get(sid)
                if earlier is not None and earlier.verdict == TIMEOUT:
                    result.detail = {**result.detail, "late": True}
                run.record.stages[sid] = result
            elif sid not in run.record.stages:
                run.record.stages[sid] = StageResult(
                    id=sid, kind=stage["kind"], role=stage["role"], verdict=TIMEOUT,
                    reason="no answer before the run ended")

    @staticmethod
    async def _close(up: Optional[Upstream]) -> None:
        if up is None:
            return
        try:
            await asyncio.wait_for(up.close(), timeout=1.0)
        except (asyncio.TimeoutError, Exception):
            pass

    def _maybe_start_wake_check(self, run: _Run) -> None:
        record = run.record
        if (
            run.wake_task is None and self.tools is not None and record.has_wake_word
            and len(record.audio) >= record.pre_roll_bytes
        ):
            run.wake_task = asyncio.create_task(self._wake_check(run, record.pre_roll()))

    async def _wake_check(self, run: _Run, clip: bytes) -> None:
        try:
            run.wake_embedding = await self.tools.embed_wake(clip)
            run.wake_view = self.prints.match(run.wake_embedding)
        except Exception as exc:
            run.wake_view = SpeakerView(error=str(exc) or type(exc).__name__)

    # -- after the run -----------------------------------------------------
    def _finish(self, record: RunRecord, run: Optional[_Run]) -> None:
        self._live.pop(id(record), None)
        task = asyncio.create_task(self._analyse(record, run))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def wait_idle(self, timeout: float = 5.0) -> None:
        """For tests: let open runs end and their analyses finish."""
        deadline = time.monotonic() + timeout
        while (self._active or self._background) and time.monotonic() < deadline:
            if self._background:
                await asyncio.gather(*list(self._background), return_exceptions=True)
            else:
                await asyncio.sleep(0.01)

    def _window_label(self) -> Optional[str]:
        if self.labelling and self.labelling[1] > time.time():
            return self.labelling[0]
        self.labelling = None
        return None

    async def _analyse(self, record: RunRecord, run: Optional[_Run]) -> None:
        wake_view: Optional[SpeakerView] = None
        embedding: Optional[np.ndarray] = None
        command_view: Optional[SpeakerView] = None
        learnt: Optional[str] = None
        if record.has_wake_word and record.label is None:
            # A label given while the run was in progress ("Fehlalarm" said
            # into it) stands; otherwise an open window decides.
            record.label = self._window_label()
            if self.prints.window_speaker() is not None and record.label is None:
                record.label = LABEL_WAKE   # an enrolment is meant wake words
        # Off the loop: writing the files and pruning the old ones is disk
        # work, and another run may be streaming meanwhile.
        clip_name = record.clip = await asyncio.to_thread(self._store_clip, record)
        trim_audio = await asyncio.to_thread(self._store_trim_audio, record, clip_name)
        training_audio = await asyncio.to_thread(self._store_training_audio, record) \
            if record.training else None

        if record.has_wake_word and self.tools is not None:
            if run is not None and run.wake_task is not None:
                try:
                    await run.wake_task
                except Exception:
                    pass
                embedding, wake_view = run.wake_embedding, run.wake_view
            if embedding is None:
                clip = record.pre_roll()
                if clip:
                    try:
                        embedding = await self.tools.embed_wake(clip)
                        wake_view = self.prints.match(embedding)
                    except Exception as exc:
                        wake_view = SpeakerView(error=str(exc) or type(exc).__name__)
            # A voiceprint is of one wake word: a collected word, which
            # nothing checks, could be another (or none) and teaches nothing.
            # One sent by itself has no command here to tell whose it is.
            if embedding is not None and record.mode != MODE_COLLECT and not record.sent:
                learnt, command_view = await self._learn(record, embedding, clip_name)

        voice_would = self._voice_would_accept(record, wake_view)
        en, de = record.verdicts.get(EN, Verdict()), record.verdicts.get(DE, Verdict())
        stages = [record.stages[sid].to_row() for sid in record.stage_order
                  if sid in record.stages]
        row = {
            "at": record.started_at,
            "satellite_id": record.satellite_id,
            "wake_word": record.wake_word_phrase,
            "wake_word_audio_ms": record.wake_word_audio_ms,
            "silence_seconds": record.silence_seconds,
            "mode": record.mode,
            "authority": record.authority,
            "verdict": record.verdict,
            "reason": record.reason,
            "boundary_ms": record.boundary_ms,
            "stages": stages,
            "en": en.verdict, "en_reason": en.reason,
            "en_ms": round(en.ms, 1) if en.ms is not None else None,
            "de": de.verdict, "de_reason": de.reason,
            "de_ms": round(de.ms, 1) if de.ms is not None else None,
            "vad_start_ms": record.vad_start_ms,
            "vad_end_ms": record.vad_end_ms,
            "endpoint": record.endpoint,
            "audio_ms": round(record.audio_bytes_seen / _BYTES_PER_MS),
            "error": record.error,
            "stt_link": record.stt_link,
            "stt_after_ms": record.stt_after_ms,
            "stt_start_ms": record.stt_start_ms,
            "voice": record.voice.summary() if record.voice is not None else None,
            "voice_windows": [
                [w.start, w.end, w.distance, w.label] for w in record.voice.windows
            ] if record.voice is not None else None,
            "voice_end_ms": record.voice_end_ms,
            "trim_speaker": record.trim_speaker,
            "trim_note": record.trim_note,
            "label": record.label,
            "wake_speaker": wake_view.speaker if wake_view else None,
            "wake_nearest": wake_view.nearest if wake_view else None,
            "wake_distance": round(wake_view.distance, 4)
            if wake_view and wake_view.distance is not None else None,
            "wake_error": wake_view.error if wake_view else None,
            "command_speaker": command_view.speaker if command_view else None,
            "command_distance": round(command_view.distance, 4)
            if command_view and command_view.distance is not None else None,
            "voice_would_accept": voice_would,
            "learnt": learnt,
            "clip": clip_name,
            "sent": record.sent,
            "would_refuse": record.would_refuse,
            "heard_clip": record.heard.clip if record.heard is not None else None,
            "trim_audio": trim_audio,
            "segments": record.segments,
            "training": record.training,
            "training_role": record.training_role,
            "training_audio": training_audio,
        }
        self.records.append(row)
        del self.records[:-_KEEP_RUNS]
        self._append_jsonl(row)
        if record.label and clip_name:
            await asyncio.to_thread(self.dataset.update, row, self.runs_dir / clip_name)
        if record.training and self.training.add_run(record.training, {
                "at": record.started_at, "role": record.training_role,
                "wake_word": record.wake_word_phrase, "mode": record.mode,
                "verdict": record.verdict, "label": record.label,
                "audio": training_audio, "clip": clip_name, "audio_ms": row["audio_ms"],
                "endpoint": record.endpoint, "segments": record.segments}):
            await asyncio.to_thread(self.training.write, self.training.snapshot())
        training = (f" · training {record.training} ({record.training_role})"
                    if record.training else "")
        if record.has_wake_word:
            _LOGGER.info(
                "[wake] %s: %s — %s → %s (%s) · voice %s%s · end %s%s%s%s%s",
                record.satellite_id or "?", record.wake_word_phrase,
                " · ".join(_describe_stage(s) for s in stages) or record.mode,
                record.verdict or "no verdict", record.authority,
                _describe_view(wake_view),
                " (known, would have accepted)" if voice_would else "",
                _describe_end(record),
                f" · stt by {record.stt_link}" if record.stt_link else "",
                f" · label {record.label}" if record.label else "",
                f" · learnt for {learnt}" if learnt else "", training,
            )
        else:
            _LOGGER.log(logging.INFO if record.training else logging.DEBUG,
                        "[wake] %s: run without a wake word, %d ms, end %s%s%s",
                        record.satellite_id or "?", row["audio_ms"], _describe_end(record),
                        f" · stt by {record.stt_link}" if record.stt_link else "", training)

    def _voice_would_accept(self, record: RunRecord,
                            view: Optional[SpeakerView]) -> Optional[dict]:
        """What a rule not in force yet makes of a refused wake word.

        A model in doubt and a known voice together would accept it. Kept
        with the run, so the rule can be judged on wake words it was not
        fitted to before it decides anything.
        """
        if (
            record.verdict != REJECTED or view is None
            or view.nearest is None or view.distance is None
            or view.distance > _DOUBT_VOICE_DISTANCE
        ):
            return None
        best: Optional[StageResult] = None
        for result in record.stages.values():
            if result.kind != KIND_MODEL or result.score is None or not result.threshold:
                continue
            meta = self.models.meta.get(result.id.partition(":")[2]) or {}
            # openWakeWord's scores are probabilities, crowded at both ends;
            # any other model is measured against its own threshold.
            floor = (_DOUBT_OWW_SCORE if meta.get("kind") == MODEL_OWW
                     else _DOUBT_SHARE_OF_THRESHOLD * result.threshold)
            if result.score >= floor and (
                best is None
                or result.score / result.threshold > best.score / best.threshold
            ):
                best = result
        if best is None:
            return None
        return {"speaker": view.nearest, "distance": round(view.distance, 4),
                "stage": best.id, "score": best.score}

    async def _learn(self, record: RunRecord, embedding: np.ndarray,
                     clip_name: Optional[str]) -> tuple[Optional[str], Optional[SpeakerView]]:
        """Add this wake word to someone's voiceprint, if it is known whose."""
        window = self.prints.window_speaker()
        if window is not None:
            sid, name = window
            n = self.prints.add(sid, name, embedding, source="enroll", clip=clip_name)
            return f"{name} (enrolment, {n})", None
        if record.verdict != ACCEPTED or record.label == LABEL_FALSE:
            return None, None
        try:
            view = await self.tools.verify_command(record.command())
        except Exception as exc:
            return None, SpeakerView(error=str(exc) or type(exc).__name__)
        # Only an unambiguous command teaches: a wrong print is worse than none.
        if view.is_match and view.speaker_id is not None and view.distance is not None \
                and view.threshold is not None and view.distance <= view.threshold - 0.05:
            n = self.prints.add(view.speaker_id, view.speaker or str(view.speaker_id),
                                embedding, source="auto", clip=clip_name)
            return f"{view.speaker} (auto, {n})", view
        return None, view

    # -- storage -------------------------------------------------------------
    def _store_clip(self, record: RunRecord) -> Optional[str]:
        if self.runs_dir is None or not record.has_wake_word or not record.audio:
            return None
        try:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            satellite = (record.satellite_id or "unknown").split(".")[-1][:40]
            name = f"{stamp}-{satellite}-{record.verdict or 'none'}.wav"
            with wave.open(str(self.runs_dir / name), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(_RATE)
                w.writeframes(record.stored_clip())
            clips = sorted(self.runs_dir.glob("*.wav"))
            for old in clips[:-_KEEP_RUNS]:
                old.unlink(missing_ok=True)
            return name
        except OSError as exc:
            _LOGGER.debug("Could not store wake clip: %s", exc)
            return None

    @property
    def _trim_dir(self) -> Optional[Path]:
        return self.runs_dir / "trim" if self.runs_dir else None

    def _store_trim_audio(self, record: RunRecord, clip_name: Optional[str]) -> bool:
        """The whole run, wake word and command, when it was endpointed with
        trimming on or observed — whether or not anyone was followed: what
        trimming can be measured again on. Kept under the wake clip's name."""
        folder = self._trim_dir
        if folder is None or clip_name is None or record.trim_mode is None:
            return False
        end = len(record.audio)
        if record.vad_end_ms:
            end = min(end, (record.vad_end_ms + _TRIM_TAIL_MS) * _BYTES_PER_MS)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with wave.open(str(folder / clip_name), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(_RATE)
                w.writeframes(bytes(record.audio[: end - end % 2]))
            for old in sorted(folder.glob("*.wav"))[:-_KEEP_TRIM_RUNS]:
                old.unlink(missing_ok=True)
            return True
        except OSError as exc:
            _LOGGER.debug("Could not store the run for trimming: %s", exc)
            return False

    def _store_training_audio(self, record: RunRecord) -> Optional[str]:
        """A training run whole, wake word and all, up to a little after
        where speech ended: in its session's folder, kept until deleted."""
        end = len(record.audio)
        if record.vad_end_ms:
            end = min(end, (record.vad_end_ms + _TRIM_TAIL_MS) * _BYTES_PER_MS)
        return self.training.store_audio(record.training, record.training_role or "run",
                                         bytes(record.audio[: end - end % 2]))

    @property
    def _jsonl(self) -> Optional[Path]:
        return self.runs_dir / "runs.jsonl" if self.runs_dir else None

    def _append_jsonl(self, row: dict) -> None:
        path = self._jsonl
        if path is None:
            return
        try:
            cached = self._history_key is not None and self._history_key == _file_key(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if cached:
                # Read already: the new row goes onto what was read.
                self._history_rows.append(_upgrade_row(dict(row)))
                self._history_key = _file_key(path)
            if len(self._history_rows) > _KEEP_HISTORY or self._history_key is None:
                self._prune_history()
        except OSError as exc:
            _LOGGER.debug("Could not append wake run: %s", exc)

    def _prune_history(self) -> None:
        """Only the newest ``_KEEP_HISTORY`` rows stay in the file."""
        rows = self.history()
        if len(rows) <= _KEEP_HISTORY:
            return
        self._write_history(rows[-_KEEP_HISTORY:])

    def _write_history(self, rows: list[dict]) -> None:
        path = self._jsonl
        if path is None:
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                       encoding="utf-8")
        tmp.replace(path)
        self._history_rows = [dict(r) for r in rows]
        self._history_key = _file_key(path)

    def history(self) -> list[dict]:
        """Every recorded run, oldest first (memory holds only since start).

        The file is read again only when it changed; callers get copies."""
        path = self._jsonl
        if path is None or not path.exists():
            return list(self.records)
        key = _file_key(path)
        if key != self._history_key:
            rows = []
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rows.append(_upgrade_row(json.loads(line)))
                except ValueError:
                    continue
            self._history_rows, self._history_key = rows, key
        return [dict(r) for r in self._history_rows]

    def _relabel(self, label: Optional[str], match: Callable[[dict], bool]) -> list[dict]:
        """Set the label of every recorded wake word run `match` picks, on
        disk and in memory; return the rows changed."""
        rows = self.history()
        changed = [row for row in rows if row.get("wake_word") and match(row)]
        for row in changed:
            row["label"] = label
            if label == LABEL_FALSE:
                # A voiceprint must not keep what a false alarm taught it.
                self.prints.remove_clip(row.get("clip"))
        if changed:
            self._write_history(rows)
        for row in changed:
            if row.get("clip") and self.runs_dir is not None:
                self.dataset.update(row, self.runs_dir / row["clip"])
        keys = {(r.get("at"), r.get("clip")) for r in changed}
        for row in self.records:
            if (row.get("at"), row.get("clip")) in keys:
                row["label"] = label
        return changed

    async def keep_judged(self) -> None:
        """Keep the recordings judged before there was a place for them, as
        far as they are still there."""
        if self.runs_dir is None:
            return
        added = await asyncio.to_thread(self.dataset.collect, self.history(), self.runs_dir)
        if added:
            _LOGGER.info("Kept %d judged wake word recording(s) for training", added)

    def label_range(self, label: Optional[str], start: str, end: str) -> int:
        """Label (or, with None, unlabel) the recorded wake words in [start, end]."""
        if label is not None and label not in LABELS:
            raise ValueError(f"label must be one of {', '.join(LABELS)}")
        return len(self._relabel(label, lambda r: start <= (r.get("at") or "") <= end))

    def label_last(self, label: str, target: str = TARGET_LATEST,
                   max_age: float = _LABEL_MAX_AGE_SECONDS) -> Optional[dict]:
        """Label the last wake word run, for a "that was a false alarm" button
        or sentence. Returns what was labelled, or None if nothing recent fits.

        ``latest`` may pick a run still in progress — the false run a
        "Fehlalarm" was said into; its label is then applied when it ends.
        ``finished`` skips runs in progress, ``rejected`` takes the newest
        refusal (a missed wake word).
        """
        if label not in LABELS:
            raise ValueError(f"label must be one of {', '.join(LABELS)}")
        if target not in TARGETS:
            raise ValueError(f"target must be one of {', '.join(TARGETS)}")
        now = time.monotonic()
        live = None
        if target == TARGET_LATEST:
            running = [r for r in self._live.values()
                       if r.has_wake_word and now - r.started <= max_age]
            live = max(running, key=lambda r: r.started, default=None)
        row = None
        for candidate in reversed(self.history()):
            if not candidate.get("wake_word"):
                continue
            age = _age_seconds(candidate.get("at"))
            if age is None or age > max_age:
                break
            if target == TARGET_REJECTED and candidate.get("verdict") != REJECTED:
                continue
            row = candidate
            break
        if live is not None and (row is None or live.started_at >= (row.get("at") or "")):
            live.label = label
            return {"at": live.started_at, "satellite_id": live.satellite_id,
                    "wake_word": live.wake_word_phrase, "verdict": live.verdict,
                    "label": label, "in_progress": True}
        if row is None:
            return None
        self._relabel(label, lambda r: (r.get("at"), r.get("clip"))
                      == (row.get("at"), row.get("clip")))
        return {"at": row.get("at"), "satellite_id": row.get("satellite_id"),
                "wake_word": row.get("wake_word"), "verdict": row.get("verdict"),
                "label": label, "in_progress": False}

    def report(self, days: int = 7) -> dict:
        """Per day: wake word runs, what Home Assistant was told, and what
        was marked — false alarms that got through, wake words it missed."""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
        per_day: dict[str, dict] = {}
        for row in self.history():
            at = row.get("at") or ""
            if not row.get("wake_word") or at < cutoff:
                continue
            day = per_day.setdefault(at[:10], {
                "runs": 0, "accepted": 0, "rejected": 0, "no_verdict": 0,
                "false_alarms_through": 0, "false_alarms_caught": 0,
                "missed": 0, "en_accepted": 0, "de_accepted": 0,
                "voice_would_accept": 0, "voice_would_accept_false": 0,
            })
            day["runs"] += 1
            verdict = row.get("verdict")
            day[verdict if verdict in (ACCEPTED, REJECTED) else "no_verdict"] += 1
            if row.get("en") == ACCEPTED:
                day["en_accepted"] += 1
            if row.get("de") == ACCEPTED:
                day["de_accepted"] += 1
            if row.get("voice_would_accept"):
                day["voice_would_accept"] += 1
                if row.get("label") == LABEL_FALSE:
                    day["voice_would_accept_false"] += 1
            if row.get("label") == LABEL_FALSE:
                day["false_alarms_through" if verdict == ACCEPTED
                    else "false_alarms_caught"] += 1
            elif row.get("label") == LABEL_WAKE and verdict == REJECTED:
                day["missed"] += 1
        totals: dict[str, int] = {}
        for day in per_day.values():
            for key, value in day.items():
                totals[key] = totals.get(key, 0) + value
        return {"days": days, "per_day": dict(sorted(per_day.items())), "totals": totals}

    def open_label_window(self, label: str, seconds: float) -> None:
        if label not in LABELS:
            raise ValueError(f"label must be one of {', '.join(LABELS)}")
        self.labelling = (label, time.time() + seconds)

    def close_label_window(self) -> None:
        self.labelling = None

    # -- training --------------------------------------------------------------
    @property
    def can_train(self) -> bool:
        """Whether Murdock can have Home Assistant open a satellite."""
        return self._start_conversation is not None

    async def start_training(self, satellite_id: str, *, kind: str,
                             word: Optional[str] = None, count: int = 5,
                             seconds: Optional[float] = None, message: Optional[str] = None,
                             speaker: Optional[str] = None, language: str = "de") -> dict:
        """Make the satellite's runs training for a while, and have Home
        Assistant say the prompt on it and listen. The call to Home
        Assistant runs on its own: it lasts as long as the prompt."""
        if self._start_conversation is None:
            raise RuntimeError("trainings need the connection to Home Assistant")
        if not satellite_id:
            raise ValueError("name the satellite")
        if kind not in TRAINING_KINDS:
            raise ValueError(f"kind must be one of {', '.join(TRAINING_KINDS)}")
        word = (word or "").strip() or None
        count = max(1, min(TRAINING_MAX_COUNT, int(count)))
        text = (message or "").strip() or prompt_for(kind, word, count, language)
        session = self.training.start(
            satellite_id, kind=kind, word=word, count=count, message=text,
            seconds=seconds if seconds else default_seconds(kind, count), speaker=speaker)
        _LOGGER.info("[wake] training %s on %s: %s%s, %d s", session.id, satellite_id, kind,
                     f" {word}" if word else "", round(session.until - session.started))
        task = asyncio.create_task(self._announce_training(session.id, satellite_id, text))
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return session.to_dict()

    async def _announce_training(self, session_id: str, satellite_id: str,
                                 message: str) -> None:
        try:
            await self._start_conversation(satellite_id, message)
            return
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        session = self.training.get(session_id)
        _LOGGER.warning("[wake] training %s: Home Assistant did not open %s: %s",
                        session_id, satellite_id, error)
        if session is None:
            return
        session.error = error
        # Runs that came meanwhile show the satellite did listen (the call
        # may only have outlasted its timeout): then the training goes on.
        if session.state == TRAINING_STARTING:
            session.state = TRAINING_ERROR
            session.until = time.time()
        await asyncio.to_thread(self.training.write, self.training.snapshot())

    def stop_training(self, satellite_id: Optional[str] = None) -> list[dict]:
        """End the trainings going on (on one satellite, or all). Runs
        already under way stay training runs."""
        return [s.to_dict() for s in self.training.stop(satellite_id)]

    def training_satellites(self) -> list[str]:
        """The satellites that have run through here, to train on."""
        rows = [*self.history()[-1000:], *self.records]
        return sorted({r["satellite_id"] for r in rows if r.get("satellite_id")})

    def training_status(self, limit: int = 30) -> dict:
        return {
            "available": self.can_train,
            "kinds": list(TRAINING_KINDS),
            "max_count": TRAINING_MAX_COUNT,
            "satellites": self.training_satellites(),
            "words": [w["phrase"] for w in self.listed_wake_words()],
            "sessions": self.training.listing(limit),
        }

    # -- calibration -----------------------------------------------------------
    def comparison(self) -> dict:
        """How each verifier did on the labelled wake words, and how often
        the two agreed on the rest."""
        rows = [r for r in self.history() if r.get("wake_word")]
        out: dict[str, Any] = {}
        for label in LABELS:
            labelled = [r for r in rows if r.get("label") == label]
            out[label] = {
                "runs": len(labelled),
                **{f"{s}_accepted": sum(1 for r in labelled if r.get(s) == ACCEPTED)
                   for s in SOURCES},
                **{f"{s}_judged": sum(1 for r in labelled if r.get(s)) for s in SOURCES},
            }
        both = [r for r in rows if r.get("en") and r.get("de")]
        out["unlabelled_agreement"] = {
            "runs": len(both),
            "agree": sum(1 for r in both if r["en"] == r["de"]),
            "de_only_accepted": sum(1 for r in both
                                    if r["de"] == ACCEPTED and r["en"] != ACCEPTED),
            "en_only_accepted": sum(1 for r in both
                                    if r["en"] == ACCEPTED and r["de"] != ACCEPTED),
        }
        return out

    def _stored_runs(self, *, wake_word: Optional[str], label: Optional[str],
                     limit: int) -> list[tuple[dict, bytes]]:
        if self.runs_dir is None:
            raise ValueError("no data directory")
        word = _normalize(wake_word) if wake_word else None
        rows = [r for r in self.history()
                if r.get("clip") and r.get("wake_word")
                and (word is None or _normalize(r.get("wake_word")) == word)
                and (label is None or r.get("label") == label)][-limit:]
        out = []
        for row in rows:
            path = self.runs_dir / row["clip"]
            if not path.exists():
                continue
            with wave.open(str(path), "rb") as w:
                out.append((row, w.readframes(w.getnframes())))
        return out

    async def replay(self, source: str, *, label: Optional[str] = None,
                     limit: int = 100) -> dict:
        """Send stored clips through a verifier again: after changing its
        thresholds, this says what it now makes of the same wake words."""
        if source not in self.urls:
            raise ValueError(f"no {source} verifier configured")
        results = []
        for row, audio in self._stored_runs(wake_word=None, label=label, limit=limit):
            verdict, reason = await self._replay_one(source, row, audio)
            results.append({"at": row.get("at"), "clip": row["clip"],
                            "label": row.get("label"), "verdict": verdict,
                            "reason": reason, "recorded": row.get(source)})
        summary: dict[str, dict] = {}
        for result in results:
            key = result["label"] or "unlabelled"
            entry = summary.setdefault(key, {"runs": 0, "accepted": 0, "rejected": 0,
                                             "no_verdict": 0})
            entry["runs"] += 1
            entry[result["verdict"] or "no_verdict"] += 1
        return {"source": source, "summary": summary, "results": results}

    async def _replay_one(self, source: str, row: dict,
                          audio: bytes) -> tuple[Optional[str], Optional[str]]:
        try:
            upstream = await self._connect(_ws_url(self.urls[source]))
        except Exception as exc:
            return None, f"unreachable: {exc}"
        try:
            await upstream.send(json.dumps({
                "type": "run-start",
                "satellite_id": row.get("satellite_id"),
                "wake_word_phrase": row.get("wake_word"),
                "wake_word_audio_ms": row.get("wake_word_audio_ms") or 1500,
                "silence_seconds": None,
            }))
            for i in range(0, len(audio), _CHUNK_BYTES):
                await upstream.send(audio[i:i + _CHUNK_BYTES])

            async def verdict() -> tuple[Optional[str], Optional[str]]:
                async for message in upstream:
                    if not isinstance(message, str):
                        continue
                    event = json.loads(message)
                    output = event.get("wake_word_output") or {}
                    if event.get("type") == "wake-word-end":
                        return ACCEPTED, None
                    if event.get("type") == "wake-word-rejected":
                        return REJECTED, output.get("reason")
                return None, "closed without a verdict"

            try:
                return await asyncio.wait_for(verdict(), timeout=_REPLAY_VERDICT_SECONDS)
            except asyncio.TimeoutError:
                return None, "no verdict in time"
        finally:
            try:
                await upstream.send(json.dumps({"type": "audio-end"}))
            except Exception:
                pass
            await self._close(upstream)

    async def evaluate(self, stages: list[dict], *, wake_word: Optional[str] = None,
                       label: Optional[str] = None, limit: int = 100,
                       tail_ms: int = DEFAULT_TAIL_MS, rule: str = RULE_ALL) -> dict:
        """Judge stored wake words with these stages, as a cascade would: a
        model before it goes live, or a cascade before it decides.

        Per label: how many the cascade accepts, and per model stage the
        scores, so a threshold can be chosen on the real clips — the
        highest one that keeps every labelled wake word, and how many
        labelled false alarms it then catches.
        """
        stages = [dict(s) for s in stages if s.get("role", ROLE_REQUIRED) != ROLE_OFF]
        for stage in stages:
            stage.setdefault("role", ROLE_REQUIRED)
            stage["id"] = stage_id(stage)
        rows = []
        for row, audio in self._stored_runs(wake_word=wake_word, label=label, limit=limit):
            results = [await self._offline_stage(stage, row, audio, tail_ms)
                       for stage in stages]
            verdict, decider = decide(results, rule)
            rows.append({"at": row.get("at"), "clip": row["clip"], "label": row.get("label"),
                         "wake_word": row.get("wake_word"), "recorded": row.get("verdict"),
                         "verdict": verdict, "decided_by": decider.id if decider else None,
                         "stages": [r.to_row() for r in results]})
        summary: dict[str, dict] = {}
        for row in rows:
            entry = summary.setdefault(row["label"] or "unlabelled",
                                       {"runs": 0, "accepted": 0, "rejected": 0})
            entry["runs"] += 1
            entry[row["verdict"]] += 1
        thresholds = {}
        for stage in stages:
            if stage["kind"] != KIND_MODEL:
                continue
            # A judged clip without a score is one the model found no trace
            # of the wake word in: below any threshold.
            scores = {lab: [s.get("score") for r in rows if r["label"] == lab
                            for s in r["stages"] if s["id"] == stage["id"]
                            and s["verdict"] in (ACCEPTED, REJECTED)]
                      for lab in LABELS}
            wake, false = scores[LABEL_WAKE], scores[LABEL_FALSE]
            keep_all = (min(wake) if wake and all(s is not None for s in wake) else None)
            scored_false = [s for s in false if s is not None]
            thresholds[stage["id"]] = {
                "wake_scores": sorted(s for s in wake if s is not None),
                "wake_unmatched": sum(1 for s in wake if s is None),
                "false_scores": sorted(scored_false),
                "highest_false": max(scored_false) if scored_false else None,
                "keeps_every_wake": keep_all,
                "false_caught_there": (sum(1 for s in false if s is None or s < keep_all)
                                       if keep_all is not None else None),
                "false_labelled": len(false),
            }
        return {"stages": stages, "summary": summary, "thresholds": thresholds,
                "results": rows}

    async def _offline_stage(self, stage: dict, row: dict, audio: bytes,
                             tail_ms: int, search_ms: int = SEARCH_MS) -> StageResult:
        result = StageResult(id=stage["id"], kind=stage["kind"], role=stage["role"])
        wake_ms = int(row.get("wake_word_audio_ms") or 1500)
        word = _normalize(row.get("wake_word"))
        try:
            if stage["kind"] == KIND_MODEL:
                model = self.models.get(stage.get("model"))
                if model is None:
                    result.verdict = ERROR
                    result.reason = self.models.errors.get(stage.get("model")) or "no such model"
                else:
                    window = analysis_window(audio, wake_ms, tail_ms, search_ms)
                    _model_result(result, await asyncio.to_thread(
                        model.score, window, stage.get("threshold"), stage.get("frames")))
            elif stage["kind"] == KIND_REMOTE:
                source = stage.get("source")
                if source not in self.urls:
                    result.reason = "not configured"
                elif word not in self.verifies.get(source, set()):
                    result.reason = "does not verify this wake word"
                else:
                    verdict, reason = await self._replay_one(source, row, audio)
                    result.verdict = verdict or ERROR
                    result.reason = reason
            elif stage["kind"] == KIND_VOICE and self.tools is not None:
                embedding = await self.tools.embed_wake(audio[: wake_ms * _BYTES_PER_MS])
                _voice_result(result, self.prints.match(embedding))
        except Exception as exc:
            result.verdict, result.reason = ERROR, str(exc) or type(exc).__name__
        return result

    async def evaluate_trimming(
        self, *, since: Optional[str] = None, until: Optional[str] = None,
        limit: int = 10, window: float = WINDOW_SECONDS, hop: float = HOP_SECONDS,
    ) -> dict:
        """Follow stored runs through their commands again, as trimming does
        now, and measure every window against more readings of the speaker
        as well: the end of the wake word (``wake``), all of its speech
        (``wake_voiced``), each enrolled person's wake word voiceprint
        (``prints:``), profile (``profile:``) and same-microphone profile
        (``mic:``). The first reference is what judged: the profile of the
        person the wake word sounds like (``speaker:``), or, with nobody,
        the end of the wake word. Nothing is changed. ``since``/``until``
        are ISO times as in the run list."""
        folder = self._trim_dir
        if folder is None:
            raise ValueError("no data directory")
        if self.detector_factory is None:
            raise ValueError("no speech detector")
        embed = self.tools.voice_model() if self.tools is not None else None
        if embed is None:
            raise ValueError("no speaker model")
        rows = [r for r in self.history()
                if r.get("trim_audio") and r.get("clip")
                and (since is None or (r.get("at") or "") >= since)
                and (until is None or (r.get("at") or "") <= until)][-limit:]
        prints = {f"prints:{name}": centroid
                  for _sid, name, centroid, _n in self.prints._centroids()}
        runs = []
        for row in rows:
            path = folder / row["clip"]
            if not path.exists():
                continue
            with wave.open(str(path), "rb") as w:
                audio = w.readframes(w.getnframes())
            runs.append(await self._follow_again(row, audio, embed, prints, window, hop))
        return {"window": window, "hop": hop, "runs": runs}

    async def _follow_again(self, row: dict, audio: bytes, embed: Embed,
                            prints: dict[str, np.ndarray], window: float,
                            hop: float) -> dict:
        split_ms = int(row.get("wake_word_audio_ms") or 0)
        split = split_ms * _BYTES_PER_MS
        wake = audio[max(0, split - int(WAKE_SECONDS * 1000) * _BYTES_PER_MS):split]
        command = audio[split:]
        others: dict[str, np.ndarray] = {}
        view: Optional[SpeakerView] = None
        try:
            wake_voiced = await self.tools.embed_wake(audio[:split])
            others["wake_voiced"] = wake_voiced
            view = self.prints.match(wake_voiced)
        except Exception as exc:
            _LOGGER.debug("No voiced wake word for %s: %s", row.get("clip"), exc)
        others.update(prints)
        try:
            profiles = await asyncio.to_thread(self.tools.voiceprints, row.get("satellite_id"))
        except Exception as exc:
            _LOGGER.debug("No speaker profiles: %s", exc)
            profiles = []
        for profile in profiles:
            others[f"profile:{profile['name']}"] = profile["centroid"]
            if profile.get("satellite") is not None:
                others[f"mic:{profile['name']}"] = profile["satellite"]
        speaker, voice, why = pick_trim_speaker(
            view, profiles, float(self.prints.settings["min_margin"]))
        if speaker is not None:
            try:
                tail = wake[-int(REFERENCE_SECONDS * _RATE) * 2:]
                others = {"wake": await asyncio.to_thread(embed, tail), **others}
            except Exception as exc:
                _LOGGER.debug("No wake word reference for %s: %s", row.get("clip"), exc)

        def make_track(frame_bytes: int) -> Optional[VoiceTrack]:
            options = {"others": others, "window_seconds": window, "hop_seconds": hop}
            if speaker is not None:
                return VoiceTrack.for_speaker(voice, embed, frame_bytes, **options)
            return VoiceTrack.from_wake(wake, embed, frame_bytes, **options)

        def follow():
            endpointer = endpointer_for(
                self.detector_factory, float(row.get("silence_seconds") or 0.7),
                wake, command[:GAIN_WINDOW_MS * _BYTES_PER_MS], track=make_track)
            endpointer.process(command)
            return endpointer

        endpointer = await asyncio.to_thread(follow)
        track = endpointer.voice
        first = f"speaker:{speaker}" if speaker is not None else "wake"
        names = [first] + (track.other_names if track is not None else [])
        return {
            "at": row.get("at"), "satellite_id": row.get("satellite_id"),
            "clip": row["clip"], "label": row.get("label"),
            "endpoint": row.get("endpoint"), "endpoint_again": endpointer.reason,
            "speaker": speaker, "speaker_note": why,
            "wake_nearest": row.get("wake_nearest"),
            "command_speaker": row.get("command_speaker"),
            "references": names,
            "windows": [[w.start, w.end, w.distance, *(w.others.get(n) for n in names[1:])]
                        for w in track.windows] if track is not None else [],
            "error": None if track is not None else "the wake word could not be embedded",
        }

    def status(self, recent: int = 20) -> dict[str, Any]:
        window = self.prints.window_speaker()
        label = self._window_label()
        return {
            "upstreams": dict(self.urls),
            "reachable": {s: self.reachable(s) for s in self.urls},
            "endpointing": self.detector_factory is not None,
            "trimming": self.trimming_mode(),
            "verifies": {k: sorted(v) for k, v in self.verifies.items()},
            "settings": dict(self.prints.settings),
            "wake_words": self.listed_wake_words(),
            "enrolling": {"speaker": window[1], "seconds_left": round(
                self.prints.enrolling[2] - time.time())} if window else None,
            "labelling": {"label": label, "seconds_left": round(
                self.labelling[1] - time.time())} if label else None,
            "voiceprints": self.prints.stats(),
            "comparison": self.comparison(),
            "training": [s.to_dict() for s in self.training.sessions if s.active],
            "recent": self.records[-recent:] if recent else [],
        }


def _file_key(path: Path) -> Optional[tuple[int, int]]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _upgrade_row(row: dict) -> dict:
    # Rows from before the second verifier had one verdict: the app's.
    if "en" not in row and "verdict" in row:
        row["en"], row["en_reason"] = row.get("verdict"), row.get("reason")
    return row


def _task_result(task: asyncio.Task, stage: dict) -> StageResult:
    try:
        return task.result()
    except BaseException as exc:  # cancelled or failed: no judgement
        return StageResult(id=stage["id"], kind=stage["kind"], role=stage["role"],
                           verdict=ERROR, reason=str(exc) or type(exc).__name__)


def _model_result(result: StageResult, score) -> None:
    result.verdict = ACCEPTED if score.accepted else REJECTED
    result.score, result.threshold = score.score, score.threshold
    result.detail = {"peak": score.peak, "frames": score.frames}
    if score.detail.get("before_end_ms") is not None:
        result.detail["before_end_ms"] = score.detail["before_end_ms"]


def _why_refused(decider: StageResult) -> str:
    return decider.reason or (
        f"{decider.id}: {decider.score}" if decider.score is not None else decider.id)


def _epoch(at: Optional[str]) -> Optional[float]:
    return datetime.fromisoformat(at).timestamp() if at else None


def _remote_result(result: StageResult, event: Optional[dict]) -> None:
    if event is None:
        result.verdict, result.reason = ERROR, "closed without a verdict"
        return
    output = event.get("wake_word_output") or {}
    if event.get("type") == "wake-word-end":
        result.verdict = ACCEPTED
        boundary = output.get("wake_word_audio_ms")
        result.boundary_ms = int(boundary) if isinstance(boundary, int) else None
    elif event.get("type") == "wake-word-rejected":
        result.verdict, result.reason = REJECTED, output.get("reason")
    else:
        result.verdict = ERROR
        result.reason = f"{event.get('code')}: {event.get('message')}"


def _voice_result(result: StageResult, view: Optional[SpeakerView]) -> None:
    if view is None or view.error:
        result.verdict, result.reason = SKIPPED, view.error if view else "not checked"
        return
    result.verdict = ACCEPTED if view.is_match else REJECTED
    result.score = round(view.distance, 4) if view.distance is not None else None
    result.threshold = view.threshold
    result.detail = {"speaker": view.speaker, "nearest": view.nearest}


def _age_seconds(at: Optional[str]) -> Optional[float]:
    """Seconds since a run's local ISO start time."""
    if not at:
        return None
    try:
        return (datetime.now() - datetime.fromisoformat(at)).total_seconds()
    except ValueError:
        return None


async def listen_for_labels(proxy: WakeProxy, context) -> None:
    """Take "label the last wake word" requests over MQTT.

    Home Assistant publishes to ``<prefix>/wake/label`` — from a script, a
    dashboard button or a sentence trigger — and needs no YAML or token for
    it. The payload is ``{"label": "false"|"wake", "target": "latest"|
    "finished"|"rejected"}``, or just ``false`` / ``missed``. The answer goes
    to ``<prefix>/wake/label/result``.

    A connection of its own, separate from Murdock's MQTT integration: it
    publishes no discovery and no availability, so it runs even where that
    integration is switched off (the beta next to a stable instance).
    """
    try:
        import aiomqtt
    except ImportError:  # pragma: no cover
        _LOGGER.info("aiomqtt missing — wake word labels over MQTT are off")
        return

    backoff = 5.0
    while True:
        host = context.get_mqtt_host()
        if not host:
            await asyncio.sleep(60)
            continue
        topic = f"{context.get_mqtt_topic_prefix()}/wake/label"
        kwargs: dict[str, Any] = {"hostname": host, "port": context.get_mqtt_port(),
                                  "keepalive": 60}
        if context.get_mqtt_username():
            kwargs["username"] = context.get_mqtt_username()
        if context.get_mqtt_password():
            kwargs["password"] = context.get_mqtt_password()
        try:
            async with aiomqtt.Client(**kwargs) as client:
                await client.subscribe(topic)
                _LOGGER.info("Wake word labels: listening on %s", topic)
                backoff = 5.0
                async for message in client.messages:
                    result = _handle_label_message(proxy, message.payload)
                    await client.publish(f"{topic}/result", json.dumps(result))
        except aiomqtt.MqttError as exc:
            _LOGGER.info("Wake word labels: MQTT unavailable (%s), retrying", exc)
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 300.0)


def _handle_label_message(proxy: WakeProxy, payload) -> dict:
    """Turn one MQTT label request into a label, and say what happened."""
    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8", "replace")
    text = str(payload or "").strip()
    try:
        request = json.loads(text) if text.startswith("{") else {"label": text}
    except ValueError:
        return {"ok": False, "error": "payload is not JSON"}
    label = str(request.get("label") or "").lower()
    target = request.get("target")
    if label == "missed":
        label, target = LABEL_WAKE, target or TARGET_REJECTED
    target = target or (TARGET_REJECTED if label == LABEL_WAKE else TARGET_LATEST)
    try:
        labelled = proxy.label_last(label, target)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if labelled is None:
        _LOGGER.info("[wake] label %s (%s): no recent wake word to label", label, target)
        return {"ok": False, "error": "no recent wake word"}
    _LOGGER.info("[wake] labelled %s %s as %s (%s)", labelled.get("satellite_id") or "?",
                 labelled.get("at"), label, target)
    return {"ok": True, "labelled": labelled}


def _describe_stage(stage: dict) -> str:
    text = f"{stage['id']} {stage['verdict']}"
    if stage.get("score") is not None:
        text += f" {stage['score']}"
    if stage.get("reason"):
        text += f" ({stage['reason']})"
    if stage.get("role") != ROLE_REQUIRED:
        text += f" [{stage.get('role')}]"
    return text


def _describe_end(record: RunRecord) -> str:
    if record.vad_end_ms is not None:
        text = f"{record.vad_end_ms} ms ({record.endpoint})"
    else:
        text = record.endpoint or "–"
    if record.voice is not None:
        who = f" ({record.trim_speaker})" if record.trim_speaker else ""
        text += f" · voices{who} {_describe_voice(record.voice)}"
        if record.voice_end_ms is not None:
            text += f", without the other voice at {record.voice_end_ms} ms"
    elif record.trim_mode is not None and record.trim_note:
        text += f" · voices not followed: {record.trim_note}"
    return text


def _describe_voice(track: VoiceTrack) -> str:
    """"own 4, unsure 1, other 3 (d 0.41–0.93)" for the log."""
    s = track.summary()
    if not s["windows"]:
        return "none judged"
    return (f"own {s['own']}, unsure {s['unsure']}, other {s['other']} "
            f"(d {s['min']:.2f}–{s['max']:.2f})")


def _describe_view(view: Optional[SpeakerView]) -> str:
    if view is None:
        return "not checked"
    if view.error:
        return f"– ({view.error})"
    if view.is_match:
        return f"{view.speaker} d={view.distance:.3f}"
    return f"no match, nearest {view.nearest} d={view.distance:.3f}"


async def run_wake_proxy(proxy: WakeProxy, host: str, port: int) -> None:
    """Serve the proxy next to the web UI, on its own port and without the
    web API's authentication: Home Assistant's client sends no token, and
    the real app has none either."""
    import uvicorn

    config = uvicorn.Config(
        proxy.build_app(), host=host, port=port, log_level="warning",
        access_log=False, ws_max_size=16 * 1024 * 1024, proxy_headers=False,
    )
    server = uvicorn.Server(config)
    _LOGGER.info(
        "Voice Support app on %s:%d — endpointing %s, verifiers %s, authority %s, "
        "%d uploaded model(s)", host, port,
        "with Silero" if proxy.detector_factory is not None else "off (no VAD model)",
        ", ".join(f"{k} {v}" for k, v in proxy.urls.items()) or "none",
        proxy.prints.settings.get("authority"), len(proxy.models.meta))
    refresher = asyncio.create_task(proxy.keep_info_fresh())
    try:
        await proxy.keep_judged()
        await serve_beside(server, port)
    finally:
        refresher.cancel()


__all__ = [
    "DE",
    "EN",
    "LABELS",
    "RunRecord",
    "SpeakerTools",
    "SpeakerView",
    "Upstream",
    "WakePrints",
    "WakeProxy",
    "WakeTurn",
    "listen_for_labels",
    "run_wake_proxy",
    "speaker_tools_for",
]
