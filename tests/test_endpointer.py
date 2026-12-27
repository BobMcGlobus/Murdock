"""Murdock's own endpointer: where a command starts and where it ends."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wyoming_murdock.endpointer import (
    MAX_VAD_GAIN,
    EndOfSpeech,
    Endpointer,
    amplify,
    endpointer_for,
    for_silence_seconds,
    is_wake_tail,
    vad_gain,
)

_CHUNK = 1024        # 32 ms of 16 kHz 16-bit PCM
_SECONDS = 0.032


def _tone(seconds: float, dbfs: float) -> bytes:
    n = int(seconds * 16000)
    amplitude = 32768 * 10 ** (dbfs / 20) * np.sqrt(2)
    wave = amplitude * np.sin(2 * np.pi * 440 * np.arange(n) / 16000)
    return wave.astype("<i2").tobytes()


class _Script:
    """A detector that says what it is told, chunk by chunk."""

    def __init__(self, probabilities):
        self.probabilities = list(probabilities)
        self.heard: list[bytes] = []

    def __call__(self, chunk: bytes):
        self.heard.append(chunk)
        return self.probabilities.pop(0) if self.probabilities else 0.0


def _run(probabilities, settings=None, **kwargs) -> Endpointer:
    endpointer = Endpointer(_Script(probabilities), _CHUNK, settings, **kwargs)
    endpointer.process(b"\x00" * _CHUNK * len(probabilities))
    return endpointer


def test_where_speech_was_is_kept():
    endpointer = _run([0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0])
    assert endpointer.segments == [
        pytest.approx([2 * _SECONDS, 5 * _SECONDS]), pytest.approx([8 * _SECONDS, 10 * _SECONDS])]


def test_home_assistants_silence_is_given_silero_s_lag_and_kept_in_bounds():
    assert for_silence_seconds(0.7).silence_seconds == pytest.approx(1.0)
    assert for_silence_seconds(0).silence_seconds == 0.3
    assert for_silence_seconds(9).silence_seconds == 5.0


def test_the_gain_brings_the_loudest_moment_to_minus_30_dbfs():
    assert vad_gain(_tone(0.5, -50)) == pytest.approx(10.0, rel=0.02)
    assert vad_gain(_tone(0.5, -10)) == 1.0               # never lowers
    assert vad_gain(b"\x00\x00" * 8000) == MAX_VAD_GAIN
    assert vad_gain(b"") == 1.0


def test_amplify_clips_rather_than_wraps():
    loud = np.array([20000, -20000, 100], dtype="<i2").tobytes()
    assert np.frombuffer(amplify(loud, 2.0), dtype="<i2").tolist() == [32767, -32768, 200]
    assert amplify(loud, 1.0) is loud


def test_speech_then_silence_ends_the_command():
    # 0.2 s of speech starts it (7 chunks), a second of silence ends it (32).
    endpointer = _run([0.9] * 20 + [0.1] * 40)
    assert endpointer.speech_started_at == pytest.approx(7 * _SECONDS)
    assert endpointer.reason == "silence"
    assert endpointer.ended_at == pytest.approx((20 + 32) * _SECONDS)


def test_between_the_thresholds_speech_goes_on_and_silence_does_not_start():
    # 0.4 keeps speech going once it has begun, but does not begin it.
    assert _run([0.4] * 30).speech_started_at is None
    endpointer = _run([0.9] * 10 + [0.4] * 40 + [0.1] * 40)
    assert endpointer.ended_at == pytest.approx((50 + 32) * _SECONDS)


def test_a_cough_in_the_silence_pauses_it_rather_than_starting_it_over():
    # 2 chunks of speech (< 0.1 s resume) after 20 of silence: still ends
    # 32 silent chunks in, counting the ones before the cough.
    endpointer = _run([0.9] * 10 + [0.1] * 20 + [0.9] * 2 + [0.1] * 40)
    assert endpointer.ended_at == pytest.approx((10 + 20 + 2 + 12) * _SECONDS)
    # Speech for longer than that starts it over.
    endpointer = _run([0.9] * 10 + [0.1] * 20 + [0.9] * 4 + [0.1] * 40)
    assert endpointer.ended_at == pytest.approx((10 + 20 + 4 + 32) * _SECONDS)


def test_nothing_said_ends_the_run_after_the_wait_for_speech():
    endpointer = _run([0.0] * 300, EndOfSpeech(no_speech_seconds=1.0))
    assert endpointer.reason == "no_speech"
    assert endpointer.ended_at == pytest.approx(32 * _SECONDS)


def test_a_command_ends_at_the_longest_it_may_be():
    endpointer = _run([0.9] * 300, EndOfSpeech(max_seconds=2.0))
    assert endpointer.reason == "max_seconds"


def test_the_wake_word_warms_the_detector_and_its_echo_is_ignored():
    script = _Script([0.9] * 10 + [0.9] * 6 + [0.1] * 40)
    endpointer = Endpointer(script, _CHUNK, warm=b"\x00" * _CHUNK * 10)
    assert len(script.heard) == 10                  # the wake word, heard first
    endpointer.process(b"\x00" * _CHUNK * 46)
    # The first 0.2 s after the split (6 chunks) count for nothing: what the
    # detector carries over from the wake word is not the command.
    assert endpointer.speech_started_at is None and endpointer.ended_at is None


def test_the_detector_hears_the_command_at_the_wake_words_level():
    script = _Script([])
    endpointer_for(lambda: (script, _CHUNK), 0.7, _tone(1.2, -50), _tone(0.5, -40))
    # The larger of the two gains wins: ×10 for the wake word at -50 dBFS.
    heard = np.frombuffer(script.heard[-1], dtype="<i2").astype(np.float64)
    assert np.sqrt(np.mean((heard / 32768) ** 2)) == pytest.approx(10 ** (-30 / 20), rel=0.05)


def test_wake_word_audio_of_zeros_neither_sets_the_gain_nor_warms():
    script = _Script([])
    endpointer = endpointer_for(lambda: (script, _CHUNK), 0.7, b"\x00\x00" * 19200,
                                _tone(0.5, -10))
    # A satellite sending its buffer as zeros: the command's own level decides.
    assert endpointer.gain == 1.0
    assert script.heard == []


_MODEL =Path(__file__).resolve().parent.parent / "models" / "silero_vad.onnx"


@pytest.mark.skipif(not _MODEL.exists(), reason="Silero VAD model not downloaded")
# --- the wake word's tail, where a satellite sends no wake word audio ----------


def _no_wake(probabilities, wake=b"") -> Endpointer:
    endpointer = endpointer_for(
        lambda: (_Script(probabilities), _CHUNK), 0.7, wake, _tone(0.5, -30))
    endpointer.process(b"\x00" * _CHUNK * len(probabilities))
    return endpointer


_TAIL = [0.9] * 8                                         # 0.26 s, as measured


@pytest.mark.parametrize("tail", [_TAIL, [0.0] + _TAIL, [0.9] * 3 + [0.1] + [0.9] * 6],
                         ids=["from the start", "a chunk later", "in two pieces"])
def test_a_pause_after_the_wake_word_does_not_end_the_run(tail):
    before = len(tail) + 60                               # almost 2 s of pause
    endpointer = _no_wake(tail + [0.1] * 60 + [0.9] * 30 + [0.1] * 40)
    assert endpointer.speech_started_at == pytest.approx((before + 7) * _SECONDS)
    assert endpointer.reason == "silence"
    assert endpointer.ended_at == pytest.approx((before + 30 + 32) * _SECONDS)


def test_a_command_right_after_the_wake_word_counts():
    endpointer = _no_wake([0.9] * 25 + [0.1] * 40)
    assert endpointer.speech_started_at == pytest.approx(15 * _SECONDS)   # past 0.45 s
    assert endpointer.ended_at == pytest.approx((25 + 32) * _SECONDS)


def test_a_short_word_that_does_not_start_at_once_is_a_command():
    endpointer = _no_wake([0.1] * 4 + _TAIL + [0.1] * 40)
    assert endpointer.reason == "silence"
    assert endpointer.ended_at == pytest.approx((4 + 8 + 32) * _SECONDS)


def test_nothing_but_the_tail_is_nothing_said():
    endpointer = _no_wake(_TAIL + [0.1] * 300)
    assert (endpointer.reason, endpointer.speech_started_at) == ("no_speech", None)


def test_with_wake_word_audio_a_short_word_still_ends_the_run():
    wake = _tone(1.2, -30)
    warm = len(wake) // _CHUNK
    script = [0.9] * warm + [0.9] * 14 + [0.1] * 40       # 0.45 s, 0.2 s of it settling
    endpointer = _no_wake(script, wake)
    assert endpointer.settings.tail_seconds == 0
    assert endpointer.reason == "silence"


def test_settings_of_their_own_know_no_tail():
    endpointer = endpointer_for(lambda: (_Script(_TAIL + [0.1] * 40), _CHUNK), 0.7, b"",
                                _tone(0.5, -30), settings=EndOfSpeech())
    endpointer.process(b"\x00" * _CHUNK * 48)
    assert endpointer.reason == "silence"


def test_what_can_be_the_tail():
    assert is_wake_tail([[0.0, 0.26]]) and is_wake_tail([(0.032, 0.1), (0.13, 0.3)])
    assert not is_wake_tail([])
    assert not is_wake_tail([[0.1, 0.3]])                 # starts on its own
    assert not is_wake_tail([[0.0, 0.6]])                 # goes on
    assert not is_wake_tail([[0.0, 0.26], [1.0, 1.6]])    # and then a command


def test_silero_streams_keep_their_own_state():
    from murdock.core.vad import SileroVAD

    vad = SileroVAD(_MODEL)
    first, second = vad.stream(), vad.stream()
    assert first.chunk_bytes == 1024
    assert first(b"\x00" * 100) is None             # not a whole chunk yet
    noise = (np.random.default_rng(0).normal(0, 3000, 512)).astype("<i2").tobytes()
    a = [first(noise) for _ in range(5)]
    # The other stream starts from scratch, whatever the first has heard.
    b = [second(noise) for _ in range(5)]
    assert a == pytest.approx(b)
    assert all(0.0 <= p <= 1.0 for p in a)
    # And a clip analysis in between disturbs neither.
    vad.analyze_pcm(noise * 20)
    assert first(noise) == pytest.approx(second(noise))
