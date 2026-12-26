"""Training: wake words, near misses and background, recorded on purpose.

Murdock asks Home Assistant to open a satellite's microphone with a spoken
prompt (``assist_satellite.start_conversation``: "say Satori five times")
and for a while treats that satellite's runs as training:

* the run the prompt opens brings no wake word audio. It is endpointed
  patiently, so the pauses between repetitions do not end it, and it is
  kept whole;
* every wake word the satellite detects meanwhile starts a run of its own:
  a Voice PE stops listening when it hears its wake word again. Those runs
  bring the wake word audio and are labelled. They are "wake" when the
  training is for that word, and "false" when it is for near misses or
  background, or when the satellite heard another word;
* speech-to-text gets nothing to say, so the conversation agent stays
  silent.

Everything is kept in ``<data_dir>/wake_runs/training``: ``sessions.json``,
and per session a folder with the whole of every run as a WAV, together
with where speech was. It stays until it is deleted, because it was
recorded on purpose.

A person's voice is learnt the same way (``KIND_VOICE``, run by
``voice_training``): the prompts are questions, and the runs their answers.
Those are somebody talking about themselves, so they are not kept like the
rest: they go once the voice samples are chosen, or after
``VOICE_KEEP_SECONDS``.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .endpointer import EndOfSpeech
from .wake_cascade import normalize_wake_word

_LOGGER = logging.getLogger("murdock.wake_training")

_RATE = 16000

KIND_WAKE, KIND_SIMILAR, KIND_BACKGROUND = "wake", "similar", "background"
#: The wake word trainings. ``KIND_VOICE`` is no such, but a person's.
KINDS = (KIND_WAKE, KIND_SIMILAR, KIND_BACKGROUND)
KIND_VOICE = "voice"
#: The run the prompt opened (no wake word audio), or one the satellite
#: started on detecting a wake word during the training.
ROLE_OPEN, ROLE_DETECTED = "open", "detected"
STATE_STARTING, STATE_LISTENING, STATE_DONE, STATE_STOPPED, STATE_ERROR = (
    "starting", "listening", "done", "stopped", "error")
#: A voice training after its questions: the answers are being cut into
#: samples, wait for somebody to choose, or are being saved.
STATE_CUTTING, STATE_READY, STATE_SAVING = "cutting", "ready", "saving"

#: How a training run ends. A pause between two repetitions must not end it,
#: so it waits for 2 s of silence (a command waits for under one). It also
#: gives up after 10 s without speech, and stops at 25 s, short of the 30 s
#: a run holds.
TRAINING_END = EndOfSpeech(silence_seconds=2.0, max_seconds=25.0, no_speech_seconds=10.0)
#: How an answer to a question ends: people stop to think in the middle of
#: one, and the next question is better than a long monologue.
VOICE_END = EndOfSpeech(silence_seconds=2.5, max_seconds=20.0, no_speech_seconds=8.0)
#: What nobody chose voice samples from is deleted after a week.
VOICE_KEEP_SECONDS = 7 * 24 * 3600.0

MAX_COUNT = 20
MIN_SECONDS, MAX_SECONDS = 15.0, 300.0
#: Sessions kept; the oldest go, their audio with them.
_KEEP_SESSIONS = 200
_SAFE_NAME = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]*$")

PROMPTS = {
    "de": {
        KIND_WAKE: "Training für {word}. Sag jetzt {count} mal {word}, "
                   "mit kurzen Pausen dazwischen.",
        KIND_SIMILAR: "Training für {word}. Sag jetzt Wörter, die ähnlich klingen wie "
                      "{word}, aber nicht {word} sind. Mit kurzen Pausen dazwischen.",
        KIND_BACKGROUND: "Training. Ich höre jetzt eine Weile nur zu. Bitte nichts sagen, "
                         "Fernseher oder Musik dürfen laufen.",
    },
    "en": {
        KIND_WAKE: "Training for {word}. Now say {word} {count} times, "
                   "with short pauses in between.",
        KIND_SIMILAR: "Training for {word}. Now say words that sound like {word} "
                      "but are not {word}, with short pauses in between.",
        KIND_BACKGROUND: "Training. I'll just listen for a while. Please don't say "
                         "anything; the TV or music may play.",
    },
}


def default_seconds(kind: str, count: int) -> float:
    """How long a session lasts by default: the prompt itself takes a few
    seconds, every repetition about four."""
    if kind == KIND_WAKE:
        return min(MAX_SECONDS, 20.0 + 4.0 * count)
    return 45.0


def prompt_for(kind: str, word: Optional[str], count: int, language: str = "de") -> str:
    texts = PROMPTS.get(language) or PROMPTS["de"]
    return texts[kind].format(word=word or "", count=count)


def end_for(kind: Optional[str]) -> EndOfSpeech:
    return VOICE_END if kind == KIND_VOICE else TRAINING_END


def label_for(kind: str, word: Optional[str], heard: Optional[str]) -> Optional[str]:
    """The label of a wake word the satellite detected during a training:
    meant only when it is the word being trained. In the middle of an
    answer nobody can say: they may have meant it."""
    if kind == KIND_VOICE:
        return None
    if kind == KIND_WAKE and word and normalize_wake_word(heard) == normalize_wake_word(word):
        return "wake"
    return "false"


def _safe(name: str) -> bool:
    return bool(_SAFE_NAME.match(name)) and ".." not in name


@dataclass
class TrainingSession:
    id: str
    satellite_id: str
    kind: str
    word: Optional[str]
    count: int
    message: str
    started_at: str
    started: float
    """Wall clock."""
    until: float
    """Wall clock: until then, the satellite's runs are training."""
    speaker: Optional[str] = None
    state: str = STATE_STARTING
    error: Optional[str] = None
    runs: list[dict] = field(default_factory=list)
    question: int = 0
    """Of a voice training: the question it is at."""
    speech_seconds: float = 0.0
    """How much speech the answers had so far."""
    clips: list[dict] = field(default_factory=list)
    """What the answers were cut into, to choose voice samples from."""
    sounds_like: Optional[str] = None
    """Somebody else enrolled, whom the answers sound like."""
    unlike_profile: bool = False
    """The person is enrolled, and the answers do not sound like them."""

    @property
    def active(self) -> bool:
        return self.state in (STATE_STARTING, STATE_LISTENING) and time.time() < self.until

    @property
    def effective_state(self) -> str:
        if self.state in (STATE_STARTING, STATE_LISTENING) and time.time() >= self.until:
            return STATE_DONE
        return self.state

    def to_dict(self) -> dict:
        data = asdict(self)
        data["state"] = self.effective_state
        data["active"] = self.active
        data["seconds_left"] = max(0, round(self.until - time.time())) if self.active else 0
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingSession":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


class TrainingStore:
    """The training sessions, ``sessions.json`` and one folder per session."""

    def __init__(self, root: Optional[Path]) -> None:
        self.root = root
        self.sessions: list[TrainingSession] = []      # oldest first
        #: Snapshots made, and the newest written: a write off the loop
        #: must neither interleave with another nor undo a newer one.
        self._made = 0
        self._written = 0
        self._lock = threading.Lock()
        self._load()

    @property
    def _path(self) -> Optional[Path]:
        return self.root / "sessions.json" if self.root else None

    def _load(self) -> None:
        path = self._path
        if path is None or not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.sessions = [TrainingSession.from_dict(s) for s in data.get("sessions") or []]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            _LOGGER.warning("Unreadable %s: %s", path, exc)
        # A session that was going on when Murdock stopped is over.
        for session in self.sessions:
            if session.kind == KIND_VOICE:
                if session.state == STATE_SAVING:
                    session.state = STATE_READY
                elif session.state in (STATE_STARTING, STATE_LISTENING, STATE_CUTTING):
                    session.state, session.error = STATE_ERROR, "Murdock was restarted"
            elif session.state in (STATE_STARTING, STATE_LISTENING):
                session.state = STATE_DONE
        self.expire()

    def expire(self) -> None:
        """Delete the voice trainings nobody came back to."""
        before = time.time() - VOICE_KEEP_SECONDS
        old = [s for s in self.sessions if s.kind == KIND_VOICE and s.started < before]
        for session in old:
            self.sessions.remove(session)
            self.remove_audio(session.id)
        if old:
            _LOGGER.info("Deleted %d voice trainings nobody chose samples from", len(old))
            self.save()

    def snapshot(self) -> tuple[int, str]:
        """``sessions.json`` as it should be now: made where the sessions
        change (the event loop), so it can be written elsewhere."""
        self._made += 1
        return self._made, json.dumps({"sessions": [asdict(s) for s in self.sessions]},
                                      ensure_ascii=False)

    def write(self, snapshot: tuple[int, str]) -> None:
        path = self._path
        if path is None:
            return
        number, text = snapshot
        with self._lock:
            if number < self._written:
                return      # a newer one is on disk already
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(path)
                self._written = number
            except OSError as exc:
                _LOGGER.warning("Could not save the training sessions: %s", exc)

    def save(self) -> None:
        self.write(self.snapshot())

    def get(self, session_id: str) -> Optional[TrainingSession]:
        return next((s for s in self.sessions if s.id == session_id), None)

    def active_for(self, satellite_id: Optional[str]) -> Optional[TrainingSession]:
        if not satellite_id:
            return None
        return next((s for s in reversed(self.sessions)
                     if s.satellite_id == satellite_id and s.active), None)

    def start(self, satellite_id: str, *, kind: str, word: Optional[str], count: int,
              seconds: float, message: str, speaker: Optional[str] = None) -> TrainingSession:
        if kind not in (*KINDS, KIND_VOICE):
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        if kind not in (KIND_BACKGROUND, KIND_VOICE) and not word:
            raise ValueError("name the wake word to train")
        self.expire()
        if self.active_for(satellite_id) is not None:
            raise RuntimeError(f"a training is already running on {satellite_id}")
        now = time.time()
        base = datetime.now().strftime("%Y%m%d-%H%M%S")
        session_id, n = base, 2
        while self.get(session_id) is not None:
            session_id, n = f"{base}-{n}", n + 1
        session = TrainingSession(
            id=session_id, satellite_id=satellite_id, kind=kind, word=word,
            count=max(1, min(MAX_COUNT, int(count))), message=message,
            started_at=datetime.now().isoformat(timespec="seconds"), started=now,
            until=now + max(MIN_SECONDS, min(MAX_SECONDS, float(seconds))),
            speaker=speaker or None,
        )
        self.sessions.append(session)
        self._prune()
        self.save()
        return session

    def stop(self, satellite_id: Optional[str] = None) -> list[TrainingSession]:
        stopped = []
        for session in self.sessions:
            if session.active and (satellite_id is None or session.satellite_id == satellite_id):
                session.state = STATE_STOPPED
                session.until = time.time()
                stopped.append(session)
        if stopped:
            self.save()
        return stopped

    def forget(self, session_id: str) -> bool:
        """Drop a session from the list (its audio stays until
        ``remove_audio``, which may run off the loop)."""
        session = self.get(session_id)
        if session is None:
            return False
        self.sessions.remove(session)
        self.save()
        return True

    def delete(self, session_id: str) -> bool:
        if not self.forget(session_id):
            return False
        self.remove_audio(session_id)
        return True

    def _prune(self) -> None:
        while len(self.sessions) > _KEEP_SESSIONS:
            old = self.sessions.pop(0)
            self.remove_audio(old.id)

    def remove_audio(self, session_id: str) -> None:
        if self.root is None or not _safe(session_id):
            return
        shutil.rmtree(self.root / session_id, ignore_errors=True)

    def store_audio(self, session_id: str, role: str, pcm: bytes) -> Optional[str]:
        """Write one run's audio into its session's folder; its file name."""
        if self.root is None or not pcm or not _safe(session_id):
            return None
        folder = self.root / session_id
        stamp = datetime.now().strftime("%H%M%S-%f")[:-3]
        name = f"{stamp}-{role}.wav"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with wave.open(str(folder / name), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(_RATE)
                w.writeframes(pcm)
            return name
        except OSError as exc:
            _LOGGER.warning("Could not store a training run: %s", exc)
            return None

    def add_run(self, session_id: str, run: dict) -> bool:
        """Note one of a session's runs; whether there was the session.
        Not saved: the caller writes ``snapshot()`` where it may block."""
        session = self.get(session_id)
        if session is None:
            return False
        session.runs.append(run)
        return True

    def audio_path(self, session_id: str, name: str) -> Optional[Path]:
        """A stored training WAV, or None: nothing outside the folder."""
        if self.root is None or not _safe(session_id) or not _safe(name) \
                or not name.endswith(".wav"):
            return None
        path = self.root / session_id / name
        return path if path.is_file() else None

    def listing(self, limit: int = 30, *, voice: bool = False) -> list[dict]:
        """The newest sessions first: the wake word trainings, or the
        people's (``voice``)."""
        chosen = [s for s in self.sessions if (s.kind == KIND_VOICE) == voice]
        return [s.to_dict() for s in reversed(chosen[-limit:])]


__all__ = [
    "KINDS",
    "KIND_BACKGROUND",
    "KIND_SIMILAR",
    "KIND_VOICE",
    "KIND_WAKE",
    "ROLE_DETECTED",
    "ROLE_OPEN",
    "TRAINING_END",
    "TrainingSession",
    "TrainingStore",
    "VOICE_END",
    "default_seconds",
    "end_for",
    "label_for",
    "prompt_for",
]
