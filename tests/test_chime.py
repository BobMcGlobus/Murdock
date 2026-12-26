"""The satellite's chime, kept away from the transcription engines.

On 2026-12-10 a run that held only the Voice PE's chime went to Parakeet,
which answered "Yeah."; the conversation agent then replied to that.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart

from murdock.config import Settings
from murdock.core.chime import (
    MIN_SPEECH_SECONDS,
    chime_end,
    find_chime,
    silence,
    speech_in_window,
)
from murdock.core.context import AppContext
from murdock.core.db import open_db
from murdock.core.recognition_log import OUTCOME_NO_SPEECH, RecognitionLog
from test_transcript_audio import (
    CHIME,
    JONAS,
    _gap,
    _heard,
    _pcm,
    _run,
    _samples,
    _seconds_of,
    _setup,
    _tone,
)
from test_whisper_detect import _room_tone, voiced
from test_whisper_profiles import _chime, _command, _DeafToWhispers
from wyoming_murdock.handler import MurdockHandler

_RATE = 16000


class _Segments:
    """A VAD that reports the segments it was given."""

    def __init__(self, *segments):
        self.segments = list(segments)

    def analyze_pcm(self, pcm):
        return SimpleNamespace(
            segments=self.segments,
            speech_seconds=sum(e - s for s, e in self.segments),
        )


class _SileroLike:
    """What Silero makes of a Voice PE chime: its loudest 64 ms are speech.

    Jonas is speech wherever he is; the rest of the chime is not.
    """

    def analyze_pcm(self, pcm):
        s = _samples(pcm)
        segments = []
        chime = np.flatnonzero(s == CHIME)
        if chime.size:
            start = chime[0] / _RATE + 0.032
            segments.append((start, start + 0.064))
        run = None
        for i in range(len(s) + 1):
            jonas = i < len(s) and s[i] == JONAS
            if jonas and run is None:
                run = i
            elif not jonas and run is not None:
                segments.append((run / _RATE, i / _RATE))
                run = None
        return SimpleNamespace(
            segments=sorted(segments),
            speech_seconds=sum(e - st for st, e in segments),
        )


# --- what counts as speech in the window ---------------------------------


def test_the_blip_silero_hears_in_a_chime_is_not_speech():
    # Measured on the Voice PE's chime: 0.032–0.096 s at 0.89 and 0.53.
    window = _pcm(_fading(12000, 0.3))
    assert speech_in_window(window, _Segments((0.032, 0.096))) == []
    assert find_chime(window, _Segments((0.032, 0.096))) == [(0, len(window))]


def test_a_word_cut_off_by_the_windows_edge_is_speech():
    window = b"\x00" * int(0.3 * _RATE) * 2
    # 32 ms windows: the last one ends at 0.288 s, short of 0.3 s.
    assert speech_in_window(window, _Segments((0.256, 0.288))) == [(0.256, 0.288)]


def test_a_word_inside_the_window_is_speech():
    window = b"\x00" * int(0.5 * _RATE) * 2
    word = (0.1, 0.1 + MIN_SPEECH_SECONDS)
    assert speech_in_window(window, _Segments(word)) == [word]


# --- what is taken out of the window -------------------------------------


def _fading(value, seconds):
    """A chime dying away, by 60 dB a second."""
    n = int(seconds * _RATE)
    return (value * 10 ** (-3 * np.arange(n) / _RATE)).astype(np.int16)


def _rising(value, seconds):
    """The start of a word, 30 dB up to ``value``."""
    n = int(seconds * _RATE)
    return (value * 10 ** (-1.5 * (1 - np.arange(n) / n))).astype(np.int16)


def _silenced(*parts, speech=()):
    [(first, last)] = find_chime(_pcm(*parts), _Segments(*speech)) or [(0, 0)]
    assert first == 0
    return last / 2 / _RATE


def test_the_cut_is_in_the_dip_before_the_word_not_where_silero_hears_it():
    # The word begins at 0.35 s; Silero says so 0.13 s later.
    parts = _fading(12000, 0.3), _gap(0.05), _rising(3000, 0.1), _tone(JONAS, 0.4)
    assert 0.3 <= _silenced(*parts, speech=[(0.48, 0.85)]) <= 0.35


def test_a_word_beginning_as_the_window_ends_is_left_whole():
    # Nothing Silero would call speech yet.
    parts = _fading(12000, 0.2), _gap(0.03), _rising(3000, 0.07)
    assert 0.2 <= _silenced(*parts) <= 0.23


def test_a_command_already_under_way_is_not_touched():
    # Said straight after the wake word: "Um die Hälfte leiser" became "Die
    # Hälfte leiser", and 12 ms went missing where the window ends.
    parts = _rising(3000, 0.1), _tone(3000, 0.2)
    assert _silenced(*parts, speech=[(0.096, 0.288)]) == 0.0


def test_a_quiet_microphone_is_not_touched():
    # A tablet's whole command at -60 dB below full scale; Silero hears none
    # of its first 0.3 s.
    parts = _gap(0.2), _tone(30, 0.1)
    assert _silenced(*parts) == 0.0
    assert _silenced(_tone(200, 0.1), _gap(0.2)) == 0.0


def test_steady_noise_is_not_a_chime():
    noise = np.random.default_rng(1).normal(0, 2000, int(0.3 * _RATE)).astype(np.int16)
    assert _silenced(noise) == 0.0


def test_a_window_too_short_to_judge_is_left_alone():
    assert find_chime(b"", _Segments()) == []
    assert find_chime(_pcm(_tone(CHIME, 0.01)), _Segments()) == []


def _whisper(value, seconds):
    """Noise in syllables, five a second."""
    t = np.arange(int(seconds * _RATE)) / _RATE
    noise = np.random.default_rng(5).normal(0, value, t.size)
    return (noise * np.abs(np.sin(2 * np.pi * 2.5 * t))).astype(np.int16)


def test_the_chime_is_over_before_a_whisper_silero_does_not_hear():
    # It hears no word, so the span runs into the whispered command.
    window = _pcm(_fading(12000, 0.3), _gap(0.1), _whisper(300, 0.6))
    [(_, cut)] = spans = find_chime(window, _Segments())
    assert cut / 2 / _RATE > 0.7
    assert 0.3 <= chime_end(window, spans) / 2 / _RATE <= 0.35


def test_a_chime_of_two_notes_is_over_after_the_second():
    notes = _fading(12000, 0.12), _gap(0.08), _fading(10000, 0.12), _gap(0.08)
    window = _pcm(*notes, _whisper(300, 0.6))
    end = chime_end(window, find_chime(window, _Segments()))
    assert 0.32 <= end / 2 / _RATE <= 0.35


def test_a_window_without_a_chime_has_no_end_of_one():
    window = _pcm(_gap(0.2), _whisper(300, 0.8))
    assert chime_end(window, find_chime(window, _Segments())) == 0


def test_silencing_keeps_the_length_and_the_rest():
    audio = bytes(range(1, 101))
    out = silence(audio, [(10, 20), (90, 200)])
    assert len(out) == len(audio)
    assert out[10:20] == bytes(10) and out[90:] == bytes(10)
    assert out[:10] == audio[:10] and out[20:90] == audio[20:90]
    assert silence(audio, []) is audio


# --- the stream to a Wyoming engine ---------------------------------------


class _Upstream:
    def __init__(self, handler):
        self.handler = handler
        self.writes: list[tuple[int, bytes]] = []

    async def write_event(self, event):
        chunk = AudioChunk.from_event(event)
        self.writes.append((self.handler._chunk_count, chunk.audio))


def _streaming(tmp_path, *, window=0.3):
    ctx = AppContext(
        settings=Settings(), db=open_db(tmp_path / "m.db"), embedder=None,
        vad=_SileroLike(), speakers=SimpleNamespace(list_speakers=lambda: []),
        unknown=None, ha=None, mqtt=None, recognition=None,
    )
    ctx.stt_services.create("Parakeet", "wyoming", {"uri": "tcp://parakeet:10300"})
    ctx.set_skip_leading_seconds(window)
    handler = MurdockHandler(
        SimpleNamespace(upstream_uri="tcp://unused:1"), ctx,
        SimpleNamespace(), SimpleNamespace(),
    )
    upstream = _Upstream(handler)

    async def _open(rate, width, channels):
        handler._upstream_client = upstream
        handler._upstream_open = True

    handler._open_upstream = _open
    return handler, upstream


def _stream(handler, pcm: bytes, *, rate=16000, channels=1, chunk=320):
    async def go():
        await handler.handle_event(
            AudioStart(rate=rate, width=2, channels=channels).event()
        )
        for i in range(0, len(pcm), chunk):
            await handler.handle_event(
                AudioChunk(rate=rate, width=2, channels=channels,
                           audio=pcm[i:i + chunk]).event()
            )
    asyncio.run(go())


def test_the_engine_hears_the_window_once_it_is_complete(tmp_path):
    handler, upstream = _streaming(tmp_path)
    pcm = _pcm(_tone(CHIME, 0.25), _gap(0.05), _tone(JONAS, 1.0))
    _stream(handler, pcm)

    (when, head), *rest = upstream.writes
    # Nothing went up before the 30th 10 ms chunk completed the window,
    # and then all of it at once, chime silenced.
    assert when == 30
    assert head == bytes(int(0.3 * _RATE) * 2)
    # After the window the stream is live, chunk for chunk, untouched.
    assert [n for n, _ in rest] == list(range(31, 31 + len(rest)))
    assert head + b"".join(a for _, a in rest) == _heard(pcm, 0.3)
    assert b"".join(a for _, a in rest) == pcm[int(0.3 * _RATE) * 2:]


def test_speech_in_the_window_reaches_the_engine(tmp_path):
    handler, upstream = _streaming(tmp_path)
    pcm = _pcm(_tone(CHIME, 0.15), _gap(0.05), _tone(JONAS, 1.0))
    _stream(handler, pcm)
    sent = b"".join(a for _, a in upstream.writes)
    assert _seconds_of(JONAS, sent) == 1.0
    assert _seconds_of(CHIME, sent) == 0


def test_the_next_run_on_the_connection_is_judged_afresh(tmp_path):
    whisper = _whisper(300, 0.6)
    first, second = _pcm(_fading(12000, 0.3), _gap(0.1), whisper), _pcm(_gap(0.4), whisper)
    handler, _ = _streaming(tmp_path, window=1.0)
    handler.context.vad = _Segments()

    async def after_chime(run):
        handler._reset_session_state()
        return await handler._after_chime(run)

    assert len(asyncio.run(after_chime(first))) < len(first)
    assert asyncio.run(after_chime(second)) == second


def test_a_look_before_the_window_is_complete_decides_nothing(tmp_path):
    # As when "Give up after silence" is set to less than the window.
    window = _pcm(_fading(12000, 0.3), _gap(0.1), _whisper(300, 0.6))
    handler, _ = _streaming(tmp_path)
    handler.context.vad = _Segments()
    handler._skip_bytes = len(window)

    async def go():
        await handler._after_chime(window[:len(window) // 2])
        return await handler._find_chime(window)

    assert asyncio.run(go()) == find_chime(window, _Segments())


def _listening_for_whispers(handler):
    handler.context.vad = _DeafToWhispers()
    handler.context.set_enable_whisper_detection(True)


@pytest.mark.parametrize("chime", [_chime(), b""], ids=["after a chime", "no chime"])
def test_a_whispered_command_reaches_the_engine_from_its_start(tmp_path, chime):
    # Without a chime it is itself what looks like one: loud, then a dip.
    handler, upstream = _streaming(tmp_path, window=1.0)
    _listening_for_whispers(handler)
    command = _command(whispered=True)
    _stream(handler, chime + command)
    sent = b"".join(a for _, a in upstream.writes)
    assert len(sent) == len(chime + command) and sent.endswith(command)
    assert np.abs(_samples(sent)).max() < 2500  # no chime but its last echo


def test_a_buffered_engine_hears_it_from_its_start_too(tmp_path):
    s = _setup(tmp_path, extraction=False)
    del s.handler.context.detect_whisper
    _listening_for_whispers(s.handler)
    s.embedder.embed_pcm = lambda pcm: np.array([1.0])
    command = _command(whispered=True)
    _run(s.handler, _chime() + command)
    [heard] = s.engine.audio
    assert heard.endswith(command) and np.abs(_samples(heard)).max() < 2500


def test_a_noisy_room_before_the_first_word_stays_silenced(tmp_path):
    # It scores as a whisper, but nobody has said anything yet.
    handler, upstream = _streaming(tmp_path, window=1.0)
    _listening_for_whispers(handler)
    sound = np.concatenate([np.zeros(int(0.45 * _RATE)), voiced(amp=0.2, seconds=1.0)])
    sound = 32767 * (sound + _room_tone(0.008, sound.size / _RATE))
    _stream(handler, _chime() + sound.astype("<i2").tobytes())
    sent = _samples(b"".join(a for _, a in upstream.writes))
    assert not sent[:int(0.8 * _RATE)].any() and sent[int(0.85 * _RATE):].any()


def test_a_stream_in_another_format_goes_up_as_it_is(tmp_path):
    handler, upstream = _streaming(tmp_path)
    pcm = _pcm(_tone(CHIME, 0.3), _tone(JONAS, 0.3))
    _stream(handler, pcm, rate=48000)
    assert b"".join(a for _, a in upstream.writes) == pcm
    assert upstream.writes[0][0] == 1


def test_no_window_no_hold(tmp_path):
    handler, upstream = _streaming(tmp_path, window=0.0)
    pcm = _pcm(_tone(CHIME, 0.3), _tone(JONAS, 0.3))
    _stream(handler, pcm)
    assert upstream.writes[0] == (1, pcm[:320])
    assert b"".join(a for _, a in upstream.writes) == pcm


def test_a_run_shorter_than_the_window_goes_up_at_its_end(tmp_path):
    handler, upstream = _streaming(tmp_path, window=0.5)
    pcm = _pcm(_tone(CHIME, 0.15), _gap(0.05), _tone(JONAS, 0.2))
    _stream(handler, pcm)
    assert upstream.writes == []

    async def stop():
        await handler._release_chime_hold()
    asyncio.run(stop())
    [(_, sent)] = upstream.writes
    assert sent == _pcm(_gap(0.2), _tone(JONAS, 0.2))


def test_without_a_stream_the_recording_decides(tmp_path):
    """The main never connected: the fallback still must not hear the chime."""
    handler, upstream = _streaming(tmp_path)

    async def _fail(rate, width, channels):
        handler._upstream_failed = True

    handler._open_upstream = _fail
    pcm = _pcm(_tone(CHIME, 0.25), _gap(0.05), _tone(JONAS, 1.0))
    _stream(handler, pcm)

    async def finish():
        await handler._release_chime_hold()
        return await handler._stt_copy(pcm)

    assert asyncio.run(finish()) == _heard(pcm, 0.3)
    assert upstream.writes == []


def test_the_log_keeps_what_the_engine_heard(tmp_path):
    db = open_db(tmp_path / "h.db")
    log = RecognitionLog(db)
    ctx = AppContext(
        settings=Settings(), db=db, embedder=None, vad=None,
        speakers=None, unknown=None, ha=None, mqtt=None, recognition=log,
    )
    ctx.stt_services.create("Parakeet", "wyoming", {"uri": "tcp://p:1"})
    handler = MurdockHandler(
        SimpleNamespace(upstream_uri="tcp://unused:1"), ctx,
        SimpleNamespace(), SimpleNamespace(),
    )
    event_id = log.record(session_id="s", satellite_id="wz", duration_sec=1.0,
                          outcome="match")
    mic = _pcm(_tone(CHIME, 0.3), _tone(JONAS, 0.7))
    handler._session_audio = mic
    handler._chime_spans = [(0, 9600)]

    async def scenario():
        handler._store_event_audio(event_id)
        await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert log.get_audio(event_id, "mic")[0] == mic
    assert log.get_audio(event_id, "upload")[0] == _heard(mic, 0.3)


# --- a run with nothing but the chime ---------------------------------------


def test_a_run_of_only_the_chime_is_no_speech(tmp_path):
    s = _setup(tmp_path)
    _run(s.handler, _pcm(_tone(CHIME, 0.3), _gap(0.7)))
    assert s.sent == [""]
    assert s.engine.audio == [] and s.fallback.audio == []
    [event] = s.handler.context.recognition.list_events(limit=1)
    assert event.outcome == OUTCOME_NO_SPEECH


def test_the_blip_alone_is_not_enough_to_answer(tmp_path):
    s = _setup(tmp_path)
    s.handler.context.vad = _SileroLike()
    s.handler.context.set_skip_leading_seconds(0.3)
    _run(s.handler, _pcm(_tone(CHIME, 0.3), _gap(0.7)))
    assert s.sent == [""]
    assert s.engine.audio == []


def test_a_short_word_after_the_chime_is_answered(tmp_path):
    s = _setup(tmp_path, extraction=False)
    pcm = _pcm(_tone(CHIME, 0.3), _gap(0.2), _tone(JONAS, 0.3), _gap(0.4))
    _run(s.handler, pcm)
    assert s.sent == ["Licht an"]
    assert s.engine.audio == [_heard(pcm)]


def test_a_whisper_is_never_taken_for_silence(tmp_path):
    s = _setup(tmp_path, extraction=False)
    s.handler.context.detect_whisper = lambda audio: SimpleNamespace(
        score=0.9, rms=0.01, is_whisper=True, stands_out=True, voiced_ratio=0.2,
    )
    s.handler.context.classify_voice_style = lambda *a, **kw: "whispered"
    s.handler.context.vad = _Segments()  # hears nothing at all
    _run(s.handler, _pcm(_tone(CHIME, 0.3), _gap(0.2), _tone(JONAS, 1.0)))
    assert s.sent == ["Licht an"]


def test_with_silence_abort_off_every_run_is_transcribed(tmp_path):
    s = _setup(tmp_path, extraction=False)
    s.handler.context.set_silence_abort_sec(0)
    _run(s.handler, _pcm(_tone(CHIME, 0.3), _gap(1.2)))
    assert s.sent == ["Licht an"]


def test_a_run_the_probe_already_judged_is_not_judged_again(tmp_path):
    s = _setup(tmp_path, extraction=False)
    s.handler._silence_probed = True
    _run(s.handler, _pcm(_tone(CHIME, 0.3), _gap(1.2)))
    assert s.sent == ["Licht an"]


# --- the speaker check ------------------------------------------------------


def test_the_speaker_check_drops_the_blip_too():
    head = _pcm(_tone(CHIME, 0.3))
    rest = _pcm(_tone(JONAS, 1.5))
    fake = SimpleNamespace(
        _session_id="s", _whisper=False,
        context=SimpleNamespace(
            vad=_SileroLike(),
            get_skip_leading_seconds=lambda: 0.3,
            settings=SimpleNamespace(min_verify_seconds=1.0),
        ),
    )
    verify = asyncio.run(MurdockHandler._drop_chime(fake, head + rest))
    assert verify == rest
    # Without a VAD the window goes entirely, whispered or not.
    fake.context.vad, fake._whisper = None, True
    assert asyncio.run(MurdockHandler._drop_chime(fake, head + rest)) == rest
