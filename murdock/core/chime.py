"""The satellite's chime, kept out of what the transcription engines hear.

When its wake word fires, a satellite plays a chime, and its own
microphone picks it up. On a Voice PE the chime is a 0.25–0.4 s tone burst
around 2 kHz, peaking at up to 92 % of full scale, which is louder than the
voice that follows it. The speaker check has always left it out. The
transcription engines got it whole, and a run that held nothing but the
chime came back from Parakeet as "Yeah." or "Hold it.". That text then went
to the conversation agent.

The chime window (``skip_leading_seconds``) is where the chime is. Inside
it, everything that is not speech is taken out.

What counts as speech is the VAD's verdict, with one correction. Silero
calls the loudest 64 ms of the Voice PE's chime speech, and no word is that
short. A segment therefore counts only if it lasts at least
:data:`MIN_SPEECH_SECONDS`, or if it runs on to the end of the window,
which is a word the window's edge cut off.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

SAMPLE_RATE = 16000

#: Shorter than any word, longer than the blip Silero hears in a chime.
MIN_SPEECH_SECONDS = 0.15

#: A segment ending this close to the window's end runs on past it. Silero
#: works in 32 ms windows, so the last one can stop short of the end.
_EDGE_SECONDS = 0.05


def window_bytes(seconds: float) -> int:
    """The chime window's length in bytes of 16 kHz mono 16-bit audio."""
    return int(max(0.0, float(seconds)) * SAMPLE_RATE) * 2


def speech_in_window(window: bytes, vad) -> List[Tuple[float, float]]:
    """The speech in the chime window, as ``(start, end)`` in seconds."""
    if not window:
        return []
    total = len(window) / (SAMPLE_RATE * 2)
    result = vad.analyze_pcm(window)
    return [
        (start, end)
        for start, end in result.segments
        if end - start >= MIN_SPEECH_SECONDS or end >= total - _EDGE_SECONDS
    ]


def quiet_spans(
    length: int, speech: Sequence[Tuple[float, float]]
) -> List[Tuple[int, int]]:
    """The byte ranges of a ``length``-byte window that are not ``speech``."""
    spans: List[Tuple[int, int]] = []
    pos = 0
    for start, end in sorted(speech):
        first = min(length, int(start * SAMPLE_RATE) * 2)
        last = min(length, int(end * SAMPLE_RATE) * 2)
        if first > pos:
            spans.append((pos, first))
        pos = max(pos, last)
    if pos < length:
        spans.append((pos, length))
    return spans


def find_chime(window: bytes, vad) -> List[Tuple[int, int]]:
    """The byte ranges of the chime window to silence."""
    return quiet_spans(len(window), speech_in_window(window, vad))


def silence(audio: bytes, spans: Sequence[Tuple[int, int]]) -> bytes:
    """``audio`` with the byte ranges in ``spans`` set to silence.

    The length stays the same, so the copy lines up with the microphone's
    recording when the two are compared in the log.
    """
    if not spans or not audio:
        return audio
    out = bytearray(audio)
    for first, last in spans:
        last = min(last, len(out))
        if first < last:
            out[first:last] = bytes(last - first)
    return bytes(out)


def silenced_seconds(spans: Sequence[Tuple[int, int]]) -> float:
    return sum(last - first for first, last in spans) / (SAMPLE_RATE * 2)
