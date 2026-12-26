"""The satellite's chime, kept out of what the transcription engines hear.

When its wake word fires, a satellite plays a chime, and its own
microphone picks it up. On a Voice PE the chime is a 0.25–0.4 s tone burst
around 2 kHz, peaking at up to 92 % of full scale, which is louder than the
voice that follows it. The speaker check has always left it out. The
transcription engines got it whole, and a run that held nothing but the
chime came back from Parakeet as "Yeah." or "Hold it.". That text then went
to the conversation agent.

The chime window (``skip_leading_seconds``) is where the chime is, if there
is one. Most runs have none: the satellite plays it only sometimes, or the
command has already begun. So only what looks like a chime is silenced: a
loud start, then a dip, then the first word or the end of the window.

Silencing everything the VAD does not call speech cost the start of the
command. Silero needs 60-200 ms to call a word speech, and on a quiet
microphone it misses the first syllable altogether: "Erzähl mir einen Witz"
arrived as "Ich sehe mir einen Witz". The cut is therefore at the quietest
moment just before the word, not where Silero notices it.

For the speaker check, which wants nothing but the voice, speech is what the
VAD says, with one correction. Silero calls the loudest 64 ms of the Voice
PE's chime speech, and no word is that short. A segment therefore counts only
if it lasts at least :data:`MIN_SPEECH_SECONDS`, or if it runs on to the end
of the window, which is a word the window's edge cut off.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000

#: Shorter than any word, longer than the blip Silero hears in a chime.
MIN_SPEECH_SECONDS = 0.15

#: A segment ending this close to the window's end runs on past it. Silero
#: works in 32 ms windows, so the last one can stop short of the end.
_EDGE_SECONDS = 0.05

#: A word begins up to this much before Silero calls it speech, or before the
#: window ends without Silero having done so.
_LEAD_SECONDS = 0.2

#: A chime is at least this loud (dB below full scale), and at least this much
#: louder than the dip after it. The end of a Voice PE's chime still has -28.
#: Quiet microphones record whole commands at -60: nothing to take out there.
_LOUD_DB = -35.0
_DIP_DB = 10.0

#: A chime is over once it is about as quiet as the dip after it.
_OVER_DB = 3.0

#: Loudness is measured over 20 ms, every 10 ms.
_FRAME, _HOP = 320, 160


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


def _loudness(window: bytes) -> np.ndarray:
    """The loudness of each frame, in dB below full scale."""
    samples = np.frombuffer(window[:len(window) // 2 * 2], dtype="<i2").astype(np.float64)
    if samples.size < _FRAME:
        return np.empty(0)
    energy = np.concatenate(([0.0], np.cumsum(samples ** 2)))
    starts = np.arange(0, samples.size - _FRAME + 1, _HOP)
    power = (energy[starts + _FRAME] - energy[starts]) / _FRAME
    return 10.0 * np.log10(np.maximum(power, 1.0) / 32768.0 ** 2)


def find_chime(window: bytes, vad) -> List[Tuple[int, int]]:
    """The byte range of the chime window to silence: one at its start, or none.

    Without a dip there is no telling a chime from a voice, so nothing is
    taken out: a chime that stays in costs less than a word that does not.
    """
    loudness = _loudness(window)
    speech = speech_in_window(window, vad) if loudness.size else []
    word = int(speech[0][0] * SAMPLE_RATE) if speech else len(window) // 2
    last = min(loudness.size - 1, (word - _FRAME) // _HOP)
    if last < 0:
        return []
    first = max(0, last - int(_LEAD_SECONDS * SAMPLE_RATE) // _HOP)
    # The latest of the quietest frames, so that a chime which only fades is
    # taken out to its end.
    dip = last - int(np.argmin(loudness[first:last + 1][::-1]))
    loudest = loudness[:dip + 1].max()
    if loudest < _LOUD_DB or loudest - loudness[dip] < _DIP_DB:
        return []
    return [(0, (dip * _HOP + _FRAME) * 2)]


def chime_end(window: bytes, spans: Sequence[Tuple[int, int]]) -> int:
    """Where the chime found by :func:`find_chime` is over, in bytes.

    Its span runs on to the first word Silero hears. Silero barely hears a
    whisper, so the start of a whispered command goes with the chime. The
    chime itself is over at the first moment after its last loud one that is
    about as quiet as the dip the span ends in.
    """
    if not spans:
        return 0
    loudness = _loudness(window)[:(spans[-1][1] // 2 - _FRAME) // _HOP + 1]
    loud = np.flatnonzero(loudness > loudness.max() - _DIP_DB)[-1]
    quiet = loudness[loud:] <= loudness[-1] + _OVER_DB
    return int((loud + np.argmax(quiet)) * _HOP + _FRAME) * 2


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
