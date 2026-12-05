"""Trimming: the command of the person who said the wake word, and no one else's.

A television, or someone else in the room, talking before, between and
after the user's words keeps a command open until its longest allowed
length, and ends up in the transcript. Trimming follows who speaks:

* The command is judged in windows of ``WINDOW_SECONDS``, one every
  ``HOP_SECONDS``, as it streams. A window that is mostly speech gets a
  CAM++ embedding and its cosine distance to the wake word's.
* Far from the wake word (``OTHER_DISTANCE`` and beyond) is another voice.
  Close (``OWN_DISTANCE`` and nearer) is the speaker's own. Between the two
  nothing is decided, and the audio is kept: losing the user's words is
  worse than keeping a stranger's.
* The command ends when the speaker stops, whatever the other voice goes
  on saying (see ``Endpointer``), and the other voice is cut out of what is
  transcribed, keeping the speaker's words on both sides of it. Long pauses
  are shortened.

The idea follows Kiosk Satellite Ground Control's "Trimming" as its
documentation describes it; none of its code or models are used.

The distances were measured on the user's own recordings (2026-12-03,
1 s windows against a 1.2 s Satori clip): their speech from another
session 0.59 median, 0.74 at the 95th percentile, 0.82 at the 99th;
German television 0.93 median, 0.79 at the 5th percentile. Within one
session the user's own distances run about 0.2 lower.

Live on a Voice PE (2026-12-05) a television in the room measured 0.44 to
0.81, mostly "own": these numbers do not hold there and are being measured
again on stored runs (``WakeProxy.evaluate_trimming``).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

import numpy as np

RATE = 16000
BYTES_PER_SECOND = RATE * 2

WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.5
MIN_SPEECH_SHARE = 0.6
"""A window with less speech than this is not judged."""

OTHER_DISTANCE = 0.80
OWN_DISTANCE = 0.65

REFERENCE_SECONDS = 1.2
"""How much audio before the command holds the wake word."""

MIN_CUT_SECONDS = 0.5
"""Less of another voice than this is not worth a second transcription."""
MIN_KEPT_SECONDS = 0.5
LONG_PAUSE_SECONDS = 0.6
PAUSE_EDGE_SECONDS = 0.15
"""What is kept of a long pause, on each side."""

OWN = "own"
OTHER = "other"
UNSURE = "unsure"

TRIM_OFF = "off"
TRIM_OBSERVE = "observe"
TRIM_ON = "on"
TRIM_MODES = (TRIM_OFF, TRIM_OBSERVE, TRIM_ON)

Embed = Callable[[bytes], np.ndarray]


@dataclass(frozen=True)
class VoiceWindow:
    """One judged window, in seconds from the start of the command."""

    start: float
    end: float
    distance: float
    label: str
    others: dict = field(default_factory=dict, compare=False)
    """Distances to the track's other references, by name: measured for
    calibration, never used to judge."""


def _unit(vector) -> Optional[np.ndarray]:
    vec = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else None


def label_for(distance: float) -> str:
    if distance >= OTHER_DISTANCE:
        return OTHER
    if distance <= OWN_DISTANCE:
        return OWN
    return UNSURE


class VoiceTrack:
    """Who speaks in a command, window by window, as it streams.

    Fed one detector frame at a time with whether it was speech (``push``).
    Judging a window costs one embedding, done in the caller's thread; the
    endpointer calls it off the event loop. Others may read the track while
    it grows: ``snapshot`` copies it under a lock.
    """

    def __init__(
        self, reference: np.ndarray, embed: Embed, frame_bytes: int, *,
        others: Optional[Mapping[str, np.ndarray]] = None,
        window_seconds: float = WINDOW_SECONDS, hop_seconds: float = HOP_SECONDS,
    ) -> None:
        """``others``: more voices to measure each window against, by name
        (another reading of the speaker, for calibration). Only
        ``reference`` decides a window's label."""
        self.reference = np.asarray(reference, dtype=np.float32)
        self._embed = embed
        self.frame_bytes = frame_bytes
        self.frame_seconds = frame_bytes / BYTES_PER_SECOND
        self._window_frames = max(1, round(window_seconds / self.frame_seconds))
        self._hop_frames = max(1, round(hop_seconds / self.frame_seconds))
        self._others: dict[str, np.ndarray] = {}
        for name, vector in (others or {}).items():
            unit = _unit(vector)
            if unit is not None and unit.shape == self.reference.ravel().shape:
                self._others[name] = unit
        self._audio = bytearray()
        self._speech: list[bool] = []
        self._windows: list[VoiceWindow] = []
        self._lock = threading.Lock()
        self.errors = 0

    @classmethod
    def from_wake(cls, wake: bytes, embed: Embed, frame_bytes: int,
                  **options) -> Optional["VoiceTrack"]:
        """A track judged against the wake word at the end of ``wake``; None
        when it is too short or the model cannot embed it. ``options`` go to
        the constructor."""
        clip = wake[-int(REFERENCE_SECONDS * RATE) * 2:]
        if len(clip) < int(0.5 * RATE) * 2:
            return None
        try:
            reference = embed(clip)
        except Exception:
            return None
        return cls(reference, embed, frame_bytes, **options)

    @property
    def other_names(self) -> list[str]:
        return list(self._others)

    # -- feeding -----------------------------------------------------------
    def push(self, frame: bytes, speech: bool) -> Optional[VoiceWindow]:
        """One frame of the command; at every hop the window ending here is
        judged, if it is mostly speech. Returns the window judged, if any."""
        with self._lock:
            self._audio += frame
            self._speech.append(bool(speech))
            n = len(self._speech)
            if n < self._window_frames or (n - self._window_frames) % self._hop_frames:
                return None
            first = n - self._window_frames
            share = sum(self._speech[first:n]) / self._window_frames
            if share < MIN_SPEECH_SHARE:
                return None
            pcm = bytes(self._audio[first * self.frame_bytes:n * self.frame_bytes])
        try:
            embedding = np.asarray(self._embed(pcm), dtype=np.float32)
        except Exception:
            self.errors += 1
            return None
        distance = float(1.0 - np.dot(embedding, self.reference))
        others = {}
        if self._others:
            unit = _unit(embedding)
            for name, vector in self._others.items():
                others[name] = round(float(1.0 - np.dot(unit, vector)), 4) \
                    if unit is not None and unit.shape == vector.shape else None
        window = VoiceWindow(
            start=round(first * self.frame_seconds, 3), end=round(n * self.frame_seconds, 3),
            distance=round(distance, 4), label=label_for(distance), others=others,
        )
        with self._lock:
            self._windows.append(window)
        return window

    # -- reading -----------------------------------------------------------
    @property
    def seconds(self) -> float:
        return len(self._speech) * self.frame_seconds

    @property
    def windows(self) -> list[VoiceWindow]:
        with self._lock:
            return list(self._windows)

    def snapshot(self) -> tuple[list[bool], list[VoiceWindow]]:
        with self._lock:
            return list(self._speech), list(self._windows)

    @property
    def own_heard(self) -> bool:
        """The speaker's own voice was recognised somewhere in the command."""
        return any(w.label == OWN for w in self.windows)

    @property
    def other_now(self) -> bool:
        """The voice heard right now is someone else's: the last two judged
        windows, one hop apart, ending at most a hop ago, both far away."""
        with self._lock:
            if len(self._windows) < 2:
                return False
            last, before = self._windows[-1], self._windows[-2]
            now = len(self._speech) * self.frame_seconds
        hop = self._hop_frames * self.frame_seconds
        return (
            last.label == OTHER and before.label == OTHER
            and abs((last.start - before.start) - hop) < self.frame_seconds / 2
            and now - last.end <= hop + 1e-9
        )

    def summary(self) -> dict:
        windows = self.windows
        distances = [w.distance for w in windows]
        return {
            "windows": len(windows),
            OWN: sum(w.label == OWN for w in windows),
            UNSURE: sum(w.label == UNSURE for w in windows),
            OTHER: sum(w.label == OTHER for w in windows),
            "min": min(distances) if distances else None,
            "max": max(distances) if distances else None,
            "errors": self.errors,
        }


@dataclass
class TrimResult:
    """What trimming did, or would do. ``applied`` is True only when another
    voice was cut; otherwise ``audio`` is the command as it came."""

    applied: bool
    audio: bytes
    cut_other_seconds: float = 0.0
    cut_pause_seconds: float = 0.0
    kept_seconds: float = 0.0
    kept_speech_seconds: float = 0.0
    reason: Optional[str] = None
    """Why nothing was cut, when nothing was."""

    def as_dict(self) -> dict:
        return {
            "applied": self.applied,
            "cut_other_s": round(self.cut_other_seconds, 2),
            "cut_pause_s": round(self.cut_pause_seconds, 2),
            "kept_s": round(self.kept_seconds, 2),
            "reason": self.reason,
        }


def other_frames(speech: list[bool], windows: list[VoiceWindow], frame_seconds: float) -> list[bool]:
    """Per frame: True where every judged window covering it is another
    voice's. A frame no judged window covers is kept."""
    n = len(speech)
    covered = [0] * n
    other = [0] * n
    for w in windows:
        first = max(0, round(w.start / frame_seconds))
        last = min(n, round(w.end / frame_seconds))
        for i in range(first, last):
            covered[i] += 1
            if w.label == OTHER:
                other[i] += 1
    return [covered[i] > 0 and covered[i] == other[i] for i in range(n)]


def trim(pcm: bytes, track: VoiceTrack, offset_seconds: float = 0.0) -> TrimResult:
    """Cut another voice and long pauses out of ``pcm`` (16 kHz mono PCM).

    ``pcm`` starts ``offset_seconds`` after the track does (before, when
    negative). Audio the track did not judge is kept as it is."""
    speech, windows = track.snapshot()
    fb, fs = track.frame_bytes, track.frame_seconds
    if not speech:
        return TrimResult(False, pcm, reason="no track")
    if not any(w.label == OWN for w in windows):
        return TrimResult(False, pcm, reason="own voice not heard")
    drop = other_frames(speech, windows, fs)
    if sum(drop) * fs < MIN_CUT_SECONDS - 1e-9:
        return TrimResult(False, pcm, reason="no other voice")

    shift = int(round(offset_seconds * RATE)) * 2
    # Frame i of the track is pcm[i*fb - shift : (i+1)*fb - shift].
    first_frame = max(0, -(-shift // fb)) if shift > 0 else 0
    pieces: list[tuple[int, int, bool]] = []      # (start, end, speech) kept, in pcm bytes
    head_end = max(0, min(len(pcm), first_frame * fb - shift))
    if head_end > 0:
        pieces.append((0, head_end, True))
    cut_other = 0.0
    position = head_end
    for i in range(first_frame, len(speech)):
        start, end = i * fb - shift, (i + 1) * fb - shift
        if start >= len(pcm):
            break
        start, end = max(start, position), min(end, len(pcm))
        if end <= start:
            continue
        position = end
        if drop[i]:
            cut_other += (end - start) / BYTES_PER_SECOND
            continue
        pieces.append((start, end, speech[i]))
    if position < len(pcm):
        pieces.append((position, len(pcm), True))

    # Long pauses (in what is kept) down to their edges.
    edge = int(PAUSE_EDGE_SECONDS * RATE) * 2
    longest = int(LONG_PAUSE_SECONDS * RATE) * 2
    out = bytearray()
    cut_pause = 0.0
    kept_speech = 0.0
    run: list[tuple[int, int]] = []

    def flush_pause() -> None:
        nonlocal cut_pause
        if not run:
            return
        audio = b"".join(pcm[s:e] for s, e in run)
        run.clear()
        if len(audio) > longest:
            cut_pause += (len(audio) - 2 * edge) / BYTES_PER_SECOND
            out.extend(audio[:edge])
            out.extend(audio[-edge:])
        else:
            out.extend(audio)

    for start, end, is_speech in pieces:
        if is_speech:
            flush_pause()
            out.extend(pcm[start:end])
            kept_speech += (end - start) / BYTES_PER_SECOND
        else:
            run.append((start, end))
    flush_pause()

    if kept_speech < MIN_KEPT_SECONDS - 1e-9:
        return TrimResult(False, pcm, cut_other_seconds=cut_other, reason="too little left")
    return TrimResult(
        applied=True, audio=bytes(out), cut_other_seconds=cut_other,
        cut_pause_seconds=cut_pause, kept_seconds=len(out) / BYTES_PER_SECOND,
        kept_speech_seconds=kept_speech,
    )


__all__ = [
    "OTHER", "OWN", "UNSURE",
    "OTHER_DISTANCE", "OWN_DISTANCE",
    "TRIM_MODES", "TRIM_OBSERVE", "TRIM_OFF", "TRIM_ON",
    "TrimResult", "VoiceTrack", "VoiceWindow",
    "label_for", "other_frames", "trim",
]
