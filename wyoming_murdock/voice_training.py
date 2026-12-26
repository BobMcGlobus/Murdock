"""Learning a person's voice at a satellite, in about a minute.

Voice samples have to come from the satellite they are meant for: every
microphone colours a voice, and with ``SATELLITE_PROFILE_MIN_SAMPLES`` of
them a person gets a profile for that one. Collected one command at a time
that takes days, and nobody wants to have friends say a sentence over and
over. So the satellite asks a few questions and Murdock keeps the answers:

1. Every question is a conversation Home Assistant starts on the satellite
   (as in a wake word training, whose sessions this uses): it says the
   question and listens. Speech-to-text gets nothing to say, so the
   assistant stays silent, and nobody has to say the wake word.
2. The next question follows once the answer has ended, until there is
   enough speech (``ENOUGH_SECONDS``) or the questions run out. Somebody who
   says nothing twice has left.
3. The answers are cut into samples, and those that sound like somebody
   else are marked (``murdock.core.voice_clips``). They then wait for a
   person to listen and choose: nothing enters a profile by itself.

What was said stays in the training's folder until the samples are saved or
discarded, and no longer than ``wake_training.VOICE_KEEP_SECONDS``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from murdock.core.voice_clips import ClipVoice, cut, halves, judge

from .wake_training import (
    KIND_VOICE,
    KIND_WAKE,
    MAX_SECONDS,
    STATE_CUTTING,
    STATE_ERROR,
    STATE_READY,
    STATE_SAVING,
    TrainingSession,
)

if TYPE_CHECKING:
    from .wake_proxy import WakeProxy

_LOGGER = logging.getLogger("murdock.voice_training")

ENOUGH_SECONDS = 40.0
"""Speech after which no further question is asked. A profile gains little
beyond 24 s (see ``voice_clips``), and some of it is not usable."""

_SAID_SOMETHING_SECONDS = 1.0
_SILENT_QUESTIONS = 2
"""This many unanswered in a row: nobody is there any more."""

#: How long after the question the satellite may take to listen, how long an
#: answer can take in all (Home Assistant ends it at 15 s, which the first
#: question announces, ``VOICE_END`` at 20 s), and how long
#: nothing may follow it before the next question: a wake word heard in the
#: middle of an answer ends that run and starts another.
_START_SECONDS = 10.0
_ANSWER_SECONDS = 40.0
_QUIET_SECONDS = 0.8
_POLL_SECONDS = 0.05

#: How often the wake word is to be said, when it is wanted as well.
_WAKE_COUNT = 5

#: Open questions: the answers should be sentences, not a word.
QUESTIONS = {
    "de": (
        "Hallo {name}. Ich möchte deine Stimme kennenlernen und stelle dir ein paar Fragen. "
        "Antworte einfach in ein paar Sätzen, so wie du immer redest. "
        "Nach 15 Sekunden kommt jeweils die nächste Frage. "
        "Was hast du heute schon gemacht?",
        "Danke. Was isst du am liebsten, und wie macht man das?",
        "Erzähl mir von deinem letzten Urlaub oder Ausflug.",
        "Beschreib mir den Raum, in dem du gerade bist.",
        "Welchen Film oder welche Serie kannst du empfehlen, und worum geht es da?",
        "Womit verbringst du die meiste Zeit in der Woche?",
        "Wie sieht für dich ein richtig guter Sonntag aus?",
        "Eine letzte Frage: Worauf freust du dich gerade am meisten?",
    ),
    "en": (
        "Hello {name}. I would like to get to know your voice, so I'll ask you a few "
        "questions. Just answer in a few sentences, the way you always talk. "
        "After 15 seconds the next question follows. "
        "What have you done today?",
        "Thank you. What do you like to eat most, and how is it made?",
        "Tell me about your last holiday or trip.",
        "Describe the room you are in right now.",
        "Which film or series would you recommend, and what is it about?",
        "What do you spend most of your week on?",
        "What does a really good Sunday look like for you?",
        "One last question: what are you looking forward to most?",
    ),
}
THANKS = {
    "de": "Danke {name}, das war's schon.",
    "en": "Thank you {name}, that was all.",
}


def _read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes())


class VoiceTraining:
    """Asks the questions and prepares the samples, for one ``WakeProxy``."""

    def __init__(self, proxy: "WakeProxy") -> None:
        self.proxy = proxy
        #: Trainings to end with the answer they are at.
        self._stopping: set[str] = set()

    @property
    def available(self) -> bool:
        return self.proxy.can_train and self.proxy.tools is not None

    def status(self, limit: int = 10) -> dict:
        self.proxy.training.expire()
        sessions = self.proxy.training.listing(limit, voice=True)
        for session in sessions:
            session["stopping"] = session["id"] in self._stopping
            live = [r for r in self.proxy._live.values() if r.training == session["id"]]
            session["listening"] = bool(live)
            if live and session["active"]:
                session["speech_seconds"] = round(session["speech_seconds"] + sum(
                    end - start for r in live for start, end in list(r.speech)), 1)
        return {
            "available": self.available,
            "enough_seconds": ENOUGH_SECONDS,
            "questions": len(QUESTIONS["de"]),
            "satellites": self.proxy.training_satellites(),
            "words": [w["phrase"] for w in self.proxy.listed_wake_words()],
            "sessions": sessions,
        }

    # -- asking ------------------------------------------------------------------
    async def start(self, satellite_id: str, speaker: str, *, language: str = "de",
                    word: Optional[str] = None) -> dict:
        """Have the satellite ask ``speaker``. With ``word`` it asks for that
        wake word at the end: a wake word training of its own, whose
        recordings are kept to train the wake word on."""
        if not self.available:
            raise RuntimeError("trainings need the connection to Home Assistant")
        speaker, word = (speaker or "").strip(), (word or "").strip() or None
        if not satellite_id:
            raise ValueError("name the satellite")
        if not speaker:
            raise ValueError("Speaker name cannot be empty")
        language = language if language in QUESTIONS else "de"
        session = self.proxy.training.start(
            satellite_id, kind=KIND_VOICE, word=word, count=1, speaker=speaker,
            seconds=MAX_SECONDS, message=QUESTIONS[language][0].format(name=speaker))
        _LOGGER.info("[voice] training %s on %s started", session.id, satellite_id)
        task = asyncio.create_task(self._run(session, language))
        self.proxy._background.add(task)
        task.add_done_callback(self.proxy._background.discard)
        return session.to_dict()

    def stop(self, session_id: str) -> bool:
        """Ask no further question; the answer going on is still taken. The
        satellite may be in the middle of a question, and what is answered
        to it must not reach the assistant."""
        session = self.proxy.training.get(session_id)
        if session is None or session.kind != KIND_VOICE or not session.active:
            return False
        self._stopping.add(session_id)
        return True

    async def _run(self, session: TrainingSession, language: str) -> None:
        try:
            await self._ask(session, language)
        except Exception as exc:
            _LOGGER.exception("[voice] training %s failed", session.id)
            session.error = str(exc) or type(exc).__name__
        # Stopped, nobody is to be asked for anything more.
        finished = session.active and session.error is None and session.id not in self._stopping
        self._stopping.discard(session.id)
        if not session.runs:
            session.state = STATE_ERROR
            session.error = session.error or "nothing was recorded"
            await self._save()
            return
        # From here on the satellite's runs are its own again.
        session.state = STATE_CUTTING
        await self._save()
        goodbye = asyncio.create_task(self._goodbye(session, language)) if finished else None
        try:
            await self._cut(session)
        except Exception as exc:
            _LOGGER.exception("[voice] training %s: no samples", session.id)
            session.state, session.error = STATE_ERROR, str(exc) or type(exc).__name__
        await self._save()
        if goodbye is not None:
            await goodbye

    async def _ask(self, session: TrainingSession, language: str) -> None:
        silent = 0
        for number, question in enumerate(QUESTIONS[language], start=1):
            if not session.active or session.id in self._stopping:
                return
            session.question = number
            before = len(session.runs)
            try:
                await self.proxy._start_conversation(
                    session.satellite_id, question.format(name=session.speaker))
            except Exception as exc:
                # The call lasts as long as the question and may only have
                # outlasted its timeout: a run shows the satellite listens.
                if not self._listening(session) and len(session.runs) == before:
                    session.error = str(exc) or type(exc).__name__
                    _LOGGER.warning("[voice] training %s: Home Assistant did not open %s: %s",
                                    session.id, session.satellite_id, session.error)
                    return
            answer = await self._answer(session, before)
            if answer is None:
                session.error = "the satellite did not listen"
                return
            session.speech_seconds = round(session.speech_seconds + answer, 1)
            await self._save()
            if session.speech_seconds >= ENOUGH_SECONDS:
                return
            silent = 0 if answer >= _SAID_SOMETHING_SECONDS else silent + 1
            if silent >= _SILENT_QUESTIONS:
                return

    def _listening(self, session: TrainingSession) -> bool:
        return any(r.training == session.id for r in self.proxy._live.values())

    async def _answer(self, session: TrainingSession, before: int) -> Optional[float]:
        """Wait for the answer to end; the seconds of speech in it. None:
        the satellite never listened."""
        until = time.monotonic() + _START_SECONDS
        while not self._listening(session) and len(session.runs) == before:
            if time.monotonic() >= until or not session.active:
                return None if session.active else 0.0
            await asyncio.sleep(_POLL_SECONDS)
        until, quiet_since = time.monotonic() + _ANSWER_SECONDS, None
        while (now := time.monotonic()) < until:
            if self._listening(session) or len(session.runs) == before:
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= _QUIET_SECONDS:
                break
            await asyncio.sleep(_POLL_SECONDS)
        return sum(self._speech(run) for run in session.runs[before:])

    @staticmethod
    def _speech(run: dict) -> float:
        end = run.get("endpoint") or ""
        if end in ("not asked", "no detector") or end.startswith("error"):
            return (run.get("audio_ms") or 0) / 1000    # nothing looked for speech
        return sum(end - start for start, end in run.get("segments") or []) / 1000

    async def _goodbye(self, session: TrainingSession, language: str) -> None:
        """Say thank you, or go on to the wake word."""
        try:
            if session.word:
                await self.proxy.start_training(
                    session.satellite_id, kind=KIND_WAKE, word=session.word,
                    count=_WAKE_COUNT, speaker=session.speaker, language=language)
            elif self.proxy._announce is not None:
                await self.proxy._announce(
                    session.satellite_id, THANKS[language].format(name=session.speaker))
        except Exception as exc:
            _LOGGER.info("[voice] training %s: no last words: %s", session.id, exc)

    # -- samples -----------------------------------------------------------------
    async def _cut(self, session: TrainingSession) -> None:
        """Cut the answers into samples and judge whose voice they are."""
        tools, store = self.proxy.tools, self.proxy.training
        cuts: list[tuple[bytes, float]] = []
        for run in list(session.runs):
            path = store.audio_path(session.id, run.get("audio") or "")
            if path is None:
                continue
            pcm = await asyncio.to_thread(_read_wav, path)
            cuts += cut(pcm, await tools.speech(pcm))
        if not cuts:
            session.state, session.error = STATE_ERROR, "too little speech for a voice sample"
            return
        voices = []
        for pcm, seconds in cuts:
            voices.append(ClipVoice(await tools.embed(pcm), seconds,
                                    [await tools.embed(half) for half in halves(pcm)]))
        known = await asyncio.to_thread(tools.voiceprints, session.satellite_id)
        found = judge(voices, known, session.speaker)
        clips = []
        for number, ((pcm, seconds), verdict) in enumerate(zip(cuts, found.clips), start=1):
            name = await asyncio.to_thread(
                store.store_audio, session.id, f"clip{number:02d}", pcm)
            if name is None:
                raise RuntimeError("the voice samples could not be stored")
            clips.append({
                "name": name, "seconds": round(seconds, 1), "ok": verdict.ok,
                "why": verdict.why, "sounds_like": verdict.sounds_like,
                "distance": None if verdict.distance is None else round(verdict.distance, 3)})
        session.clips = clips
        session.sounds_like, session.unlike_profile = found.sounds_like, found.unlike_profile
        session.state, session.error = STATE_READY, None
        _LOGGER.info("[voice] training %s: %.0f s of speech, %d samples, %d of them one voice",
                     session.id, session.speech_seconds, len(clips),
                     sum(1 for c in clips if c["ok"]))

    def take(self, session_id: str, names: list[str]) -> tuple[TrainingSession, list[Path]]:
        """The chosen samples' files, to be saved: from now on nobody else
        can save them too. ``release`` or ``finish`` follows."""
        session = self.proxy.training.get(session_id)
        if session is None or session.kind != KIND_VOICE:
            raise KeyError(session_id)
        if session.state != STATE_READY:
            raise RuntimeError("these voice samples are not ready")
        known = {c["name"] for c in session.clips}
        paths = [self.proxy.training.audio_path(session_id, name)
                 for name in dict.fromkeys(names) if name in known]
        if not paths or None in paths:
            raise ValueError("choose at least one voice sample")
        session.state = STATE_SAVING
        return session, paths

    async def release(self, session: TrainingSession) -> None:
        """They could not be saved: they wait again."""
        session.state = STATE_READY
        await self._save()

    async def finish(self, session: TrainingSession) -> None:
        """Forget the training, and delete everything that was said in it."""
        self.proxy.training.forget(session.id)
        await asyncio.to_thread(self.proxy.training.remove_audio, session.id)

    async def _save(self) -> None:
        store = self.proxy.training
        await asyncio.to_thread(store.write, store.snapshot())


__all__ = ["ENOUGH_SECONDS", "QUESTIONS", "VoiceTraining"]
