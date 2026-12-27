"""Ending a turn nobody started."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop

from test_transcript_audio import _setup
from test_whisper_detect import _room_tone, whispered
from wyoming_murdock.handler import MurdockHandler


def _handler(speech_seconds, *, floor=0.2, segments=(), wake_audio=None):
    class _VAD:
        def analyze_pcm(self, pcm):
            return SimpleNamespace(speech_seconds=speech_seconds, segments=list(segments))

    closed = []

    fake = SimpleNamespace(
        _session_id="s1",
        _no_speech=False,
        _audio_rate=16000, _audio_width=2, _audio_channels=1,
        _wake_turn=None if wake_audio is None else SimpleNamespace(wake_audio=wake_audio),
        context=SimpleNamespace(
            vad=_VAD(),
            get_silence_abort_floor=lambda: floor,
        ),
    )

    async def _close(*, send_stop):
        closed.append(send_stop)

    async def _after_chime(audio):
        return audio

    async def _whispered(audio):
        return False

    fake._close_upstream = _close
    fake._after_chime, fake._whispered = _after_chime, _whispered
    fake._only_wake_tail = lambda *a: MurdockHandler._only_wake_tail(fake, *a)
    return fake, closed


def _probe(fake, seconds=3.0):
    audio = b"\x00" * int(seconds * 16000 * 2)
    asyncio.run(MurdockHandler._probe_for_silence(fake, audio))


def test_a_turn_with_no_speech_is_dropped():
    fake, closed = _handler(0.0)
    _probe(fake)
    assert fake._no_speech is True
    # The upstream is dropped, so no transcript is even requested.
    assert closed == [False]


def test_drawing_breath_never_costs_the_turn():
    """The floor is the deciding condition; the timer only says when to look."""
    fake, _ = _handler(0.5)
    _probe(fake)
    assert fake._no_speech is False


@pytest.mark.parametrize("segments, wake_audio, seconds, dropped", [
    ([(0.0, 0.26)], None, 3.0, True),              # a tablet: the wake word's tail
    ([(0.0, 0.26)], b"", 3.0, True),               # its run found, without wake word audio
    ([(0.0, 0.26)], b"\x01\x00", 3.0, False),      # the wake word came apart from it
    ([(0.0, 0.26)], None, 1.0, False),             # may still be a short command
    ([(0.4, 0.66)], None, 3.0, False),             # said after the wake word
    ([(0.0, 0.26), (1.5, 1.8)], None, 3.0, False),
])
def test_the_wake_words_tail_is_no_command(segments, wake_audio, seconds, dropped):
    fake, _ = _handler(sum(b - a for a, b in segments), segments=segments,
                       wake_audio=wake_audio)
    _probe(fake, seconds)
    assert fake._no_speech is dropped


@pytest.mark.parametrize("seconds, nothing", [(8.0, True), (1.3, False)])
def test_a_run_over_before_the_probe_is_judged_the_same(seconds, nothing):
    fake, _ = _handler(0.26, segments=[(0.0, 0.26)])
    fake._silence_probed, fake._abort_after_sec = False, 10.0

    async def _stt_copy(audio):
        return audio

    fake._stt_copy = _stt_copy
    audio = b"\x00" * int(seconds * 32000)
    assert asyncio.run(MurdockHandler._nothing_said(fake, audio)) is nothing


def test_the_floor_is_configurable():
    fake, _ = _handler(0.5, floor=1.0)
    _probe(fake)
    assert fake._no_speech is True


def test_a_broken_vad_never_drops_a_turn():
    """Failing open matters more here than anywhere: silence is cheap."""

    class _Boom:
        def analyze_pcm(self, pcm):
            raise RuntimeError("onnx exploded")

    fake = SimpleNamespace(
        _session_id="s1",
        _no_speech=False,
        _audio_rate=16000, _audio_width=2, _audio_channels=1,
        context=SimpleNamespace(vad=_Boom(), get_silence_abort_floor=lambda: 0.2),
    )
    fake._close_upstream = None  # would explode if reached
    _probe(fake)
    assert fake._no_speech is False


def _answer(tmp_path, command, **kw):
    [text] = _whole_run(tmp_path, command, **kw).sent
    return text


def _whole_run(tmp_path, command, *, chime=True, window=1.0, room=0.001, guess=0.05):
    """A chime and then ``command``, from a satellite in a room with this much
    noise. The VAD hears no speech in any of it."""
    s = _setup(tmp_path, extraction=False)
    ctx = s.handler.context
    del ctx.detect_whisper
    ctx.set_enable_whisper_detection(True)
    ctx.set_skip_leading_seconds(window)
    ctx.vad = SimpleNamespace(
        analyze_pcm=lambda pcm: SimpleNamespace(
            segments=[], speech_seconds=0.0, peak_probability=guess
        )
    )
    t = np.arange(int(0.3 * 16000)) / 16000
    tone = chime * 0.7 * np.sin(2 * np.pi * 2000 * t) * np.exp(-12 * t)
    audio = np.concatenate([tone, np.zeros(1600), command, np.zeros(8000)])
    audio = audio + _room_tone(room, audio.size / 16000)
    pcm = (32767 * audio).astype("<i2").tobytes()

    async def go():
        await s.handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        for i in range(0, len(pcm), 2048):
            await s.handler.handle_event(
                AudioChunk(rate=16000, width=2, channels=1, audio=pcm[i:i + 2048]).event()
            )
        await s.handler.handle_event(AudioStop().event())

    asyncio.run(go())
    return s


#: One run is over before the probe looks, the other goes on after it.
_LENGTHS = pytest.mark.parametrize("seconds", [0.8, 4.0])


@_LENGTHS
@pytest.mark.parametrize("window", [1.0, 0.1], ids=["usual window", "shorter than the chime"])
def test_a_whisper_after_the_chime_is_answered(tmp_path, window, seconds):
    assert _answer(tmp_path, whispered(seconds=seconds), window=window) == "Licht an"


@_LENGTHS
@pytest.mark.parametrize("room", [0.001, 0.008, 0.02])
def test_a_room_after_the_chime_is_silence_however_loud(tmp_path, room, seconds):
    nobody = np.zeros(int(seconds * 16000))
    assert _answer(tmp_path, nobody, room=room) == ""


def test_looking_for_a_whisper_is_not_logged_as_sending(tmp_path):
    # The log shows a recording with its chime silenced as sent to the
    # service, and nothing of this run was.
    s = _whole_run(tmp_path, np.zeros(4 * 16000))
    assert s.sent == [""] and s.engine.audio == []
    assert s.handler._chime_spans is None


def test_a_loud_whispered_word_is_no_chime(tmp_path):
    # It is a loud start and then a dip, too.
    word = whispered(amp=0.4, seconds=0.35)
    assert _answer(tmp_path, word, chime=False) == "Licht an"


@pytest.mark.parametrize("guess, text", [(0.4, "Licht an"), (0.1, "")])
def test_a_whisper_the_room_drowns_out_needs_a_hint_from_the_vad(tmp_path, guess, text):
    faint = whispered(amp=0.03, seconds=1.0)
    assert _answer(tmp_path, faint, room=0.01, guess=guess) == text


def test_the_setting_clamps_and_defaults(tmp_path):
    from murdock.config import Settings
    from murdock.core.context import AppContext
    from murdock.core.db import open_db

    ctx = AppContext(
        settings=Settings(), db=open_db(tmp_path / "m.db"), embedder=None,
        vad=None, speakers=None, unknown=None, ha=None, mqtt=None,
        recognition=None,
    )
    assert ctx.get_silence_abort_sec() == 3.0
    ctx.set_silence_abort_sec(2.5)
    assert ctx.get_silence_abort_sec() == 2.5
    ctx.set_silence_abort_sec(0)          # off
    assert ctx.get_silence_abort_sec() == 0.0
    ctx.set_silence_abort_sec(9999)
    assert ctx.get_silence_abort_sec() == 30.0


def _status_ctx(tmp_path, speakers=(), events=()):
    from types import SimpleNamespace

    from murdock.config import Settings
    from murdock.core.context import AppContext
    from murdock.core.db import open_db
    from murdock.core.recognition_log import RecognitionLog

    db = open_db(tmp_path / "m.db")
    log = RecognitionLog(db)
    for outcome, speaker in events:
        log.record(session_id="s", satellite_id="wz", duration_sec=1.0,
                   outcome=outcome, matched_speaker=speaker)
    store = SimpleNamespace(
        list_speakers=lambda: [
            SimpleNamespace(name=n, enrollment_count=c) for n, c in speakers
        ]
    )
    return AppContext(
        settings=Settings(), db=db, embedder=None, vad=None, speakers=store,
        unknown=None, ha=SimpleNamespace(configured=False),
        mqtt=SimpleNamespace(connected=False), recognition=log,
    )


def test_the_setup_checklist_reports_what_is_missing(tmp_path):
    """The one screen a new user reads before they know any vocabulary."""
    import asyncio

    from murdock.api.routes_status import status

    ctx = _status_ctx(tmp_path)
    out = asyncio.run(status(ctx))
    assert out.setup_complete is False
    open_steps = [s.key for s in out.setup if not s.done]
    assert open_steps == ["stt", "speakers", "samples", "delivery", "first_recognition"]

    # The main service is named the way the user named it.
    ctx.stt_services.create("Kroko", "wyoming", {"uri": "kroko:10300"})
    out = asyncio.run(status(ctx))
    stt = next(s for s in out.setup if s.key == "stt")
    assert stt.done is True and stt.detail == "Kroko"
    assert out.stt_backend == "Kroko"

    # A speaker with too few samples is called out by name rather than
    # leaving the user to guess which profile is thin.
    ctx2 = _status_ctx(tmp_path / "b", speakers=[("Jonas", 1)])
    (tmp_path / "b").mkdir(exist_ok=True)
    out2 = asyncio.run(status(_status_ctx(tmp_path, speakers=[("Jonas", 1)])))
    samples_step = next(s for s in out2.setup if s.key == "samples")
    assert samples_step.done is False
    assert "Jonas" in samples_step.detail


def test_the_counts_match_the_log(tmp_path):
    import asyncio

    from murdock.api.routes_status import status

    ctx = _status_ctx(
        tmp_path,
        speakers=[("Jonas", 5)],
        events=[("match", "Jonas"), ("match", "Jonas"),
                ("unknown-forwarded", None)],
    )
    out = asyncio.run(status(ctx))
    assert (out.events_24h, out.matches_24h, out.unknown_24h) == (3, 2, 1)
    assert out.speakers == 1 and out.samples == 5
    assert out.last_event_at is not None
