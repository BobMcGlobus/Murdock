"""Where a command starts and ends: Murdock's own endpointer.

Home Assistant's Voice Support protocol makes the app it talks to
authoritative on endpointing: the app says where speech begins
(``stt-vad-start``) and where the command ends (``stt-vad-end``). Murdock
used to leave that to the official app; it now does it itself, so it needs
no other app running.

Adapted from the official app's endpointer (``voice_support/voice/vad.py``
in https://github.com/OHF-Voice/app-voice-support, Apache License 2.0, see
``LICENSE.app-voice-support`` next to this file). The numbers are its
measurements. Changes: Silero alone (the app adds microVAD where it is
installed, and falls back to Silero alone where it is not), Murdock's own
Silero session behind a ``Detector``, and the level in numpy.

How it decides, in the app's words: a chunk is speech at
``speech_threshold`` and stays so until it falls below
``silence_threshold``. The command begins after ``speech_seconds`` of
speech and ends after ``silence_seconds`` of silence, which speech
restarts only after ``resume_seconds`` in a row, so a cough pauses the
count rather than resetting it.

The wake word audio does two things. It sets the gain the detector hears
the command at, since Silero misses speech far below full scale. And it
warms Silero, which started cold at the split scored a command said
straight after the wake word ~0.4 against ~0.8 having heard it all along.

Some satellites (Kiosk Satellite's tablets) send no wake word audio, and
their command starts with the last of the wake word. That tail is not the
command: with it counted, a second's pause after the wake word ended the
run before anything was said (see ``TAIL_SECONDS``).

With a ``VoiceTrack`` (trimming, ``murdock.core.trimming``) it also follows
who speaks. Once the speaker's own voice was heard, another voice counts
as silence on a second count: the command would end when the speaker
stops, not when the television does. ``voice_ended_at`` says when that
was; with ``end_on_other_voice`` the command does end there.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np

from murdock.core.trimming import VoiceTrack

_LOGGER = logging.getLogger("murdock.endpointer")

_RATE = 16000
_BYTES_PER_SECOND = _RATE * 2

VAD_LEVEL_DBFS = -30.0
"""Where Silero hears the wake word's loudest moment. Gain only ever raises."""

MAX_VAD_GAIN = 16.0

WAKE_SECONDS = 1.2
"""How much audio before the split holds the wake word: a door slam two
seconds before anyone spoke must not set the gain."""

GAIN_WINDOW_MS = 500
"""How much of the command to judge its level by, as well as the wake word."""

SETTLE_SECONDS = 0.2
"""After a warm start, the chunks that count for nothing: what Silero
carries over from the wake word lasts ~0.15 s, and a pause after the wake
word must not end a command not yet said."""

SILENCE_SECONDS_OFFSET = 0.3
"""Added to the silence Home Assistant asks for. Its 0.7 s default is
calibrated against its own segmenter; against Silero, whose probabilities
fall about half a second after the speech does, the same wait is 1.0 s."""

TAIL_SECONDS = 0.45
"""Without wake word audio, speech that is there from the first moment and
over by now was the end of the wake word. Measured on a tablet: 0.2-0.3 s.
A command said without a pause goes on for longer, and counts from here."""

TAIL_START_SECONDS = 0.05
"""How soon that speech has to start: the satellite was in the middle of it."""

MIN_SILENCE_SECONDS = 0.3
MAX_SILENCE_SECONDS = 5.0


@dataclass(frozen=True)
class EndOfSpeech:
    """How the end of a command is found. The one number a person chose
    arrives as ``silence_seconds``."""

    speech_threshold: float = 0.5
    silence_threshold: float = 0.35
    speech_seconds: float = 0.2
    """Speech before the command has begun."""
    silence_seconds: float = 1.0
    """Silence after it that ends it."""
    resume_seconds: float = 0.1
    """Speech in a row that starts the silence over."""
    max_seconds: float = 15.0
    """The longest a command may be, matching Home Assistant's segmenter."""
    no_speech_seconds: float = 8.0
    """With no speech by then, nothing was said."""
    tail_seconds: float = 0.0
    """Until when speech from the first moment on may be the wake word's
    tail; 0 where there can be none."""


def is_wake_tail(segments, tail_seconds: float = TAIL_SECONDS) -> bool:
    """Whether all the speech there was, ``[start, end]`` in seconds from the
    split, can be the end of the wake word."""
    return bool(segments) and segments[0][0] < TAIL_START_SECONDS \
        and segments[-1][1] <= tail_seconds + 1e-9


def for_silence_seconds(silence_seconds: float) -> EndOfSpeech:
    """Settings for the silence Home Assistant asked for."""
    return EndOfSpeech(silence_seconds=min(
        MAX_SILENCE_SECONDS,
        max(MIN_SILENCE_SECONDS, float(silence_seconds) + SILENCE_SECONDS_OFFSET),
    ))


#: One chunk of 16 kHz 16-bit PCM in, the probability of speech out (None
#: while the detector has nothing to say yet). ``chunk_bytes`` says how big.
Detector = Callable[[bytes], Optional[float]]

_FRAME = 512


def vad_gain(pcm: bytes) -> float:
    """The loudest 32 ms of ``pcm`` brought up to ``VAD_LEVEL_DBFS``, at
    least 1 and at most ``MAX_VAD_GAIN``."""
    samples = np.frombuffer(pcm[: len(pcm) // (_FRAME * 2) * (_FRAME * 2)], dtype="<i2")
    if not len(samples):
        return 1.0
    frames = samples.astype(np.float64).reshape(-1, _FRAME) / 32768.0
    loudest = float(np.sqrt(np.mean(frames * frames, axis=1)).max())
    if loudest <= 0.0:
        return MAX_VAD_GAIN
    return min(MAX_VAD_GAIN, max(1.0, 10 ** (VAD_LEVEL_DBFS / 20) / loudest))


def amplify(chunk: bytes, gain: float) -> bytes:
    """``chunk`` louder by ``gain``, clipped rather than wrapped."""
    if gain == 1.0:
        return chunk
    samples = np.frombuffer(chunk[: len(chunk) - len(chunk) % 2], dtype="<i2")
    louder = np.clip(samples.astype(np.float64) * gain, -32768, 32767).astype("<i2")
    return louder.tobytes()


class Endpointer:
    """Marks the start and the end of the command, chunk by chunk."""

    def __init__(
        self,
        detector: Detector,
        chunk_bytes: int,
        settings: Optional[EndOfSpeech] = None,
        gain: float = 1.0,
        warm: bytes = b"",
        voice: Optional[VoiceTrack] = None,
        end_on_other_voice: bool = False,
    ) -> None:
        """``warm`` is the audio before the split and ``gain`` what the
        detector hears the command raised by: both the wake word's.
        ``voice`` follows who speaks (see the module's docstring)."""
        self.settings = settings or EndOfSpeech()
        self.voice = voice
        self.end_on_other_voice = end_on_other_voice and voice is not None
        self._voice_run = 0.0
        self.voice_silence_seconds = 0.0
        self.voice_ended_at: Optional[float] = None
        """When the command ended with another voice counted as silence."""
        self._detector = detector
        self.chunk_bytes = chunk_bytes
        self.gain = gain
        self._chunk_seconds = chunk_bytes / _BYTES_PER_SECOND
        self._leftover = b""
        self._run = 0.0
        self._settle = 0
        self.speaking = False
        self.speech_seconds = 0.0
        self.silence_seconds = 0.0
        self.elapsed = 0.0
        """Seconds of command audio judged."""
        self.speech_started_at: Optional[float] = None
        """When the command began, in seconds from the split."""
        self.ended_at: Optional[float] = None
        self.reason: Optional[str] = None
        """Why it ended: "silence", "no_speech", "max_seconds" or
        "other_voice"."""
        self.segments: list[list[float]] = []
        """Where the detector heard speech, ``[start, end]`` in seconds from
        the split; while speech goes on, the last one ends at the newest
        chunk."""
        if warm:
            self._warm(warm)

    @property
    def ended(self) -> bool:
        return self.ended_at is not None

    def _warm(self, pcm: bytes) -> None:
        """The detector's state from the audio before the split, whose
        chunks count for nothing."""
        size = self.chunk_bytes
        pcm = pcm[len(pcm) % size:]
        for start in range(0, len(pcm), size):
            self._detector(amplify(pcm[start:start + size], self.gain))
        self._settle = round(SETTLE_SECONDS / self._chunk_seconds)

    def process(self, pcm: bytes) -> bool:
        """Feed command audio; True once the command has ended."""
        if self.ended:
            return True
        self._leftover += pcm
        size, seconds, settings = self.chunk_bytes, self._chunk_seconds, self.settings
        while len(self._leftover) >= size:
            chunk, self._leftover = self._leftover[:size], self._leftover[size:]
            probability = self._detector(amplify(chunk, self.gain))
            self.elapsed += seconds

            if self.speech_started_at is None and \
                    self.elapsed >= settings.no_speech_seconds - 1e-9:
                return self._end("no_speech")
            if self.elapsed >= settings.max_seconds - 1e-9:
                return self._end("max_seconds")
            if probability is None or self._settle:
                if probability is not None:
                    self._settle -= 1
                if self.voice is not None:
                    self.voice.push(chunk, False)
                continue

            was_speaking = self.speaking
            self.speaking = probability >= (
                settings.silence_threshold if self.speaking else settings.speech_threshold)
            if self.speaking and not was_speaking:
                self.segments.append([self.elapsed - seconds, self.elapsed])
            elif self.speaking:
                self.segments[-1][1] = self.elapsed
            if self.voice is not None:
                # The microphone's audio, not the louder copy Silero hears.
                self.voice.push(chunk, self.speaking)
            if self.speaking:
                self.speech_seconds += seconds
                self._run += seconds
                if self.speech_started_at is None:
                    if self.speech_seconds >= settings.speech_seconds - 1e-9 and \
                            not is_wake_tail(self.segments, settings.tail_seconds):
                        self.speech_started_at = self.elapsed
                elif self._run >= settings.resume_seconds - 1e-9:
                    self.silence_seconds = 0.0
            else:
                self._run = 0.0
                if self.speech_started_at is not None:
                    self.silence_seconds += seconds
                    if self.silence_seconds >= settings.silence_seconds - 1e-9:
                        if self.voice_ended_at is None and self.voice is not None:
                            self.voice_ended_at = self.elapsed
                        return self._end("silence")
                elif is_wake_tail(self.segments, settings.tail_seconds):
                    self.speech_seconds = 0.0
            if self._count_voice(seconds):
                return self._end("other_voice")
        return False

    def _count_voice(self, seconds: float) -> bool:
        """The second count, on which another voice is silence; True when it
        ends the command."""
        if self.voice is None or self.speech_started_at is None or \
                self.voice_ended_at is not None:
            return False
        settings = self.settings
        own_speech = self.speaking and not (self.voice.own_heard and self.voice.other_now)
        if own_speech:
            self._voice_run += seconds
            if self._voice_run >= settings.resume_seconds - 1e-9:
                self.voice_silence_seconds = 0.0
            return False
        self._voice_run = 0.0
        self.voice_silence_seconds += seconds
        if self.voice_silence_seconds < settings.silence_seconds - 1e-9:
            return False
        self.voice_ended_at = self.elapsed
        return self.end_on_other_voice

    def _end(self, reason: str) -> bool:
        self.ended_at = self.elapsed
        self.reason = reason
        _LOGGER.debug("Command ended after %.2fs (%s: %.2fs speech, %.2fs silence)",
                      self.elapsed, reason, self.speech_seconds, self.silence_seconds)
        return True


def endpointer_for(
    make_detector: Callable[[], tuple[Detector, int]],
    silence_seconds: float,
    wake: bytes,
    command_head: bytes,
    *,
    track: Optional[Callable[[int], Optional[VoiceTrack]]] = None,
    end_on_other_voice: bool = False,
    settings: Optional[EndOfSpeech] = None,
) -> Endpointer:
    """An endpointer for one run: warmed on the wake word, hearing the
    command at the louder of the wake word's and the command's own level —
    a wake word said into the microphone and a command said from across the
    room left the command 23 dB down, too quiet to be called speech.

    With ``track`` (a ``VoiceTrack`` made for the detector's frame size, or
    None) it follows who speaks; without one it does not. ``settings``
    replaces the ones made from ``silence_seconds`` (a training run waits
    longer than a command)."""
    detector, chunk_bytes = make_detector()
    voice = track(chunk_bytes) if track is not None else None
    # Wake word audio that is no recording (a satellite sending its buffer
    # as zeros) says nothing about the level: it would raise every command
    # to the most gain there is, and warm Silero on nothing.
    if not _recorded(wake):
        wake = b""
    if settings is None:
        settings = for_silence_seconds(silence_seconds)
        if not wake:
            settings = replace(settings, tail_seconds=TAIL_SECONDS)
    gains = [vad_gain(pcm) for pcm in (wake, command_head) if pcm]
    return Endpointer(
        detector, chunk_bytes, settings,
        gain=max(gains, default=1.0), warm=wake,
        voice=voice, end_on_other_voice=end_on_other_voice,
    )


#: Below this peak, audio is not a recording of anything.
SILENT_PEAK = 64


def _recorded(pcm: bytes) -> bool:
    samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2")
    return bool(len(samples)) and int(np.max(np.abs(samples.astype(np.int32)))) >= SILENT_PEAK


__all__ = [
    "Detector",
    "EndOfSpeech",
    "Endpointer",
    "GAIN_WINDOW_MS",
    "TAIL_SECONDS",
    "WAKE_SECONDS",
    "amplify",
    "endpointer_for",
    "for_silence_seconds",
    "is_wake_tail",
    "vad_gain",
]
