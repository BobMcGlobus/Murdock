"""Tests for whisper voice profiles.

Two properties matter more than the feature itself:

* a whispered sample must **never** enter the normal voiceprint — it
  would drag everyone's ordinary recognition toward a voice with no
  pitch;
* the whisper centroid must only be consulted when asked, so "whisper
  detected" can never become a way past the gate for someone who never
  enrolled a whisper.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop

from murdock.api.routes_unknown import AssignBody, assign_unknown
from murdock.core.db import open_db
from murdock.core.recognition_log import OUTCOME_BLOCKED_EARLY_REJECT
from murdock.core.speaker_store import (
    STYLE_NORMAL,
    STYLE_WHISPER,
    WHISPER_PROFILE_MIN_SAMPLES,
    SpeakerStore,
)
from murdock.core.unknown_store import UnknownStore
from test_transcript_audio import _run, _setup
from test_whisper_detect import _room_tone, voiced


class _StyleEmbedder:
    """Embeds by style: whispers land far from normal speech, as in life."""

    EMBEDDING_DIM = 192

    def __init__(self):
        self.calls = 0

    def embed_pcm(self, pcm: bytes) -> np.ndarray:
        self.calls += 1
        vec = np.zeros(self.EMBEDDING_DIM, dtype=np.float32)
        # The style marker is the first PCM sample. Enrollment hands over
        # raw PCM here, and the centroid rebuild decodes the stored WAV
        # back to raw PCM, so byte 0 is the marker in both paths.
        marker = pcm[0] if pcm else 0
        if marker == 1:          # whispered
            vec[1] = 1.0
        else:                    # normal
            vec[0] = 1.0
        return vec

    @staticmethod
    def average(embs):
        return np.mean(np.stack(embs), axis=0).astype(np.float32)

    @staticmethod
    def cosine_distance(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return 2.0
        return float(1.0 - np.dot(a, b) / (na * nb))


def _pcm(marker: int, seconds: float = 2.0) -> bytes:
    """Mono 16 kHz PCM whose first sample encodes the style."""
    n = int(seconds * 16000)
    buf = bytearray(n * 2)
    buf[0] = marker
    return bytes(buf)


def _store(tmp_path):
    db = open_db(tmp_path / "m.db")
    return SpeakerStore(db, _StyleEmbedder(), vad=None, threshold=0.38)


def _enroll(store, name, marker, style, n=1):
    for _ in range(n):
        store.enroll(
            speaker_name=name,
            pcm_bytes=_pcm(marker),
            duration_sec=2.0,
            source="upload",
            style=style,
        )


def test_whisper_samples_stay_out_of_the_normal_voiceprint(tmp_path):
    store = _store(tmp_path)
    _enroll(store, "Jonas", marker=0, style=STYLE_NORMAL, n=2)
    _enroll(store, "Jonas", marker=1, style=STYLE_WHISPER, n=2)

    # A normal utterance must still match cleanly: if the whisper samples
    # had been averaged in, this distance would be roughly 0.3, not ~0.
    normal = np.zeros(192, dtype=np.float32)
    normal[0] = 1.0
    result = store.verify_embedding(normal, 0.38)
    assert result.is_match is True
    assert result.distance < 0.05


def test_whisper_matches_only_when_asked(tmp_path):
    store = _store(tmp_path)
    _enroll(store, "Jonas", marker=0, style=STYLE_NORMAL, n=2)
    _enroll(store, "Jonas", marker=1, style=STYLE_WHISPER,
            n=WHISPER_PROFILE_MIN_SAMPLES)

    whispered = np.zeros(192, dtype=np.float32)
    whispered[1] = 1.0

    # Without the flag the whisper is a stranger — this is the property
    # that keeps the feature from being a bypass.
    plain = store.verify_embedding(whispered, 0.38)
    assert plain.is_match is False

    # With it, the same-style centroid closes the gap.
    with_flag = store.verify_embedding(whispered, 0.38, whisper=True)
    assert with_flag.is_match is True
    assert with_flag.matched_speaker == "Jonas"


def test_no_whisper_profile_means_no_match(tmp_path):
    """Someone who never enrolled a whisper stays unknown when whispering."""
    store = _store(tmp_path)
    _enroll(store, "Jonas", marker=0, style=STYLE_NORMAL, n=2)

    whispered = np.zeros(192, dtype=np.float32)
    whispered[1] = 1.0
    result = store.verify_embedding(whispered, 0.38, whisper=True)
    assert result.is_match is False


def test_one_whisper_sample_is_not_enough(tmp_path):
    store = _store(tmp_path)
    _enroll(store, "Jonas", marker=0, style=STYLE_NORMAL, n=2)
    _enroll(store, "Jonas", marker=1, style=STYLE_WHISPER, n=1)

    whispered = np.zeros(192, dtype=np.float32)
    whispered[1] = 1.0
    assert store.verify_embedding(whispered, 0.38, whisper=True).is_match is False


def test_whisper_counts_are_reported(tmp_path):
    store = _store(tmp_path)
    _enroll(store, "Jonas", marker=0, style=STYLE_NORMAL, n=2)
    _enroll(store, "Jonas", marker=1, style=STYLE_WHISPER, n=3)
    speaker = store.get_speaker_by_name("Jonas")
    assert store.whisper_profile_counts()[speaker.id] == 3


def test_samples_report_their_style(tmp_path):
    store = _store(tmp_path)
    _enroll(store, "Jonas", marker=0, style=STYLE_NORMAL)
    _enroll(store, "Jonas", marker=1, style=STYLE_WHISPER)
    speaker = store.get_speaker_by_name("Jonas")
    styles = sorted(
        (s.get("style") or STYLE_NORMAL) for s in store.list_samples(speaker.id)
    )
    assert styles == [STYLE_NORMAL, STYLE_WHISPER]


def test_enrollment_count_excludes_whispers(tmp_path):
    """The headline count is about the normal voiceprint."""
    store = _store(tmp_path)
    _enroll(store, "Jonas", marker=0, style=STYLE_NORMAL, n=2)
    _enroll(store, "Jonas", marker=1, style=STYLE_WHISPER, n=2)
    speaker = store.get_speaker_by_name("Jonas")
    assert speaker.enrollment_count == 2


def test_deleting_whisper_samples_drops_the_profile(tmp_path):
    store = _store(tmp_path)
    _enroll(store, "Jonas", marker=0, style=STYLE_NORMAL, n=2)
    _enroll(store, "Jonas", marker=1, style=STYLE_WHISPER, n=2)
    speaker = store.get_speaker_by_name("Jonas")

    for s in store.list_samples(speaker.id):
        if (s.get("style") or STYLE_NORMAL) == STYLE_WHISPER:
            store.delete_sample(s["id"])

    whispered = np.zeros(192, dtype=np.float32)
    whispered[1] = 1.0
    assert store.verify_embedding(whispered, 0.38, whisper=True).is_match is False
    assert store.whisper_profile_counts().get(speaker.id, 0) == 0


# ----------------------------------------------------------------------
# Assigning a postbox sample must keep the style it was spoken in
# ----------------------------------------------------------------------


def test_assigned_whisper_sample_lands_in_the_whisper_profile(tmp_path):
    """A whispered clip assigned from the log must not pollute the
    normal voiceprint — that is the whole point of styles."""
    from types import SimpleNamespace

    from murdock.api.routes_unknown import _resolve_style

    ctx = SimpleNamespace(
        unknown=SimpleNamespace(
            get_sample=lambda sid: {"whisper_score": 0.92}
        ),
        get_whisper_threshold=lambda: 0.62,
    )
    assert _resolve_style(ctx, 1, "auto") == STYLE_WHISPER


def test_normal_sample_stays_normal(tmp_path):
    from types import SimpleNamespace

    from murdock.api.routes_unknown import _resolve_style

    ctx = SimpleNamespace(
        unknown=SimpleNamespace(get_sample=lambda sid: {"whisper_score": 0.31}),
        get_whisper_threshold=lambda: 0.62,
    )
    assert _resolve_style(ctx, 1, "auto") == STYLE_NORMAL


def test_missing_score_defaults_to_normal(tmp_path):
    """Samples recorded before whisper detection existed have no score."""
    from types import SimpleNamespace

    from murdock.api.routes_unknown import _resolve_style

    ctx = SimpleNamespace(
        unknown=SimpleNamespace(get_sample=lambda sid: {"whisper_score": None}),
        get_whisper_threshold=lambda: 0.62,
    )
    assert _resolve_style(ctx, 1, "auto") == STYLE_NORMAL


def test_explicit_style_overrides_the_score(tmp_path):
    """The detector can be wrong; the user's choice wins."""
    from types import SimpleNamespace

    from murdock.api.routes_unknown import _resolve_style

    ctx = SimpleNamespace(
        unknown=SimpleNamespace(get_sample=lambda sid: {"whisper_score": 0.92}),
        get_whisper_threshold=lambda: 0.62,
    )
    assert _resolve_style(ctx, 1, "normal") == STYLE_NORMAL
    ctx2 = SimpleNamespace(
        unknown=SimpleNamespace(get_sample=lambda sid: {"whisper_score": 0.1}),
        get_whisper_threshold=lambda: 0.62,
    )
    assert _resolve_style(ctx2, 1, "whisper") == STYLE_WHISPER


# ----------------------------------------------------------------------
# A whispered command, from the microphone to the voiceprint
# ----------------------------------------------------------------------


class _SoundEmbedder(_StyleEmbedder):
    """Embeds noise as a whisper and a tone as a normal voice.

    Quiet audio lands a little to the side (0.2): near enough to recognise
    the person, far enough for automatic learning to want the sample.
    """

    def embed_pcm(self, pcm: bytes) -> np.ndarray:
        s = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        whispered = np.mean(np.diff(np.sign(s)) != 0) > 0.2
        aside = np.abs(s).max() < 5000
        vec = np.zeros(self.EMBEDDING_DIM, dtype=np.float32)
        vec[1 if whispered else 0] = 0.8 if aside else 1.0
        vec[2] = 0.6 if aside else 0.0
        return vec


def _sound(whispered: bool, level: int, seconds: float = 2.5) -> bytes:
    t = np.arange(int(seconds * 16000)) / 16000
    if whispered:
        # In syllables: steady noise is a room with nobody in it.
        wave = np.random.default_rng(7).uniform(-1, 1, t.size)
        wave *= 0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)
    else:
        wave = np.sign(np.sin(2 * np.pi * 130 * t))
    return (level * wave).astype("<i2").tobytes()


def _command(whispered: bool, seconds: float = 2.5) -> bytes:
    return _sound(whispered, level=2000, seconds=seconds)


#: The shorter a command, the more a chime next to it weighs.
_SHORT = 1.0


def _chime() -> bytes:
    """A satellite's own, as its microphone hears it: a loud tone, a pause."""
    t = np.arange(int(0.4 * 16000)) / 16000
    wave = np.sin(2 * np.pi * 2000 * t) * np.exp(-12 * t) * (t < 0.3)
    return (25000 * wave).astype("<i2").tobytes()


class _DeafToWhispers:
    """A VAD that hears a voice, but neither a whisper nor a chime: what it
    listens for is loud enough and mostly below 1 kHz."""

    def analyze_pcm(self, pcm: bytes):
        s = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        power = np.abs(np.fft.rfft(s[:s.size // 512 * 512].reshape(-1, 512))) ** 2
        voice = power[:, 1:32].sum(axis=1) > np.maximum(0.5 * power.sum(axis=1), 1e8)
        edges = np.flatnonzero(np.diff(np.r_[False, voice, False])) * 0.032
        segments = list(zip(edges[::2], edges[1::2]))
        return SimpleNamespace(
            segments=segments, speech_seconds=sum(e - s for s, e in segments),
            peak_probability=float(voice.any()),
        )


def _teach(store, name: str, style: str) -> int:
    for _ in range(2):
        result = store.enroll(
            speaker_name=name, pcm_bytes=_sound(style == STYLE_WHISPER, level=9000),
            duration_sec=2.5, source="upload", style=style,
        )
    return result.speaker_id


def _handler(tmp_path, **kw):
    """The real handler with the real stores and the real whisper detector."""
    handler = _setup(tmp_path, extraction=False, **kw).handler
    ctx = handler.context
    ctx.vad, ctx.embedder = None, _SoundEmbedder()
    ctx.speakers = SpeakerStore(ctx.db, ctx.embedder, vad=None)
    ctx.unknown = UnknownStore(ctx.db)
    del ctx.detect_whisper
    ctx.set_enable_whisper_detection(True)
    ctx.set_unknown_logging(True)
    return handler


@pytest.mark.parametrize("enrolled", [["Mia"], []], ids=["not recognised", "nobody enrolled"])
@pytest.mark.parametrize("style", [STYLE_WHISPER, STYLE_NORMAL])
@pytest.mark.parametrize("chime", [b"", _chime()], ids=["no chime", "after a chime"])
def test_an_unknown_command_is_assigned_the_way_it_was_spoken(tmp_path, chime, enrolled, style):
    handler = _handler(tmp_path)
    ctx = handler.context
    ctx.vad = _DeafToWhispers()
    # Mia is only known by the other way of speaking, so she is never matched.
    for name in enrolled:
        _teach(ctx.speakers, name, STYLE_NORMAL if style == STYLE_WHISPER else STYLE_WHISPER)
    _run(handler, chime + _command(style == STYLE_WHISPER, _SHORT))

    [heard] = ctx.unknown.list_samples()
    jonas = asyncio.run(assign_unknown(heard.id, AssignBody(speaker_name="Jonas"), ctx=ctx))
    assert [s["style"] for s in ctx.speakers.list_samples(jonas["speaker_id"])] == [style]


#: The chime window can be set shorter than the chime, which is no reason to
#: look for a whisper next to what is left of it.
_WINDOWS = pytest.mark.parametrize("window", [1.0, 0.1], ids=["usual window", "shorter than the chime"])


@_WINDOWS
def test_a_whisper_after_the_chime_is_checked_against_the_whisper_profile(tmp_path, window):
    handler = _handler(tmp_path)
    ctx = handler.context
    ctx.set_skip_leading_seconds(window)
    ctx.vad = _DeafToWhispers()
    _teach(ctx.speakers, "Jonas", STYLE_NORMAL)
    _teach(ctx.speakers, "Jonas", STYLE_WHISPER)
    embed, checked = ctx.embedder.embed_pcm, []
    ctx.embedder.embed_pcm = lambda pcm: checked.append(pcm) or embed(pcm)

    command = _command(whispered=True, seconds=_SHORT)
    _run(handler, _chime() + command)
    [event] = ctx.recognition.list_events()
    assert (event.matched_speaker, event.whisper) == ("Jonas", True)
    # All of the command, though its start is in the chime window, and
    # nothing of the chime but its last echo.
    [heard] = checked
    assert heard.endswith(command)
    assert np.abs(np.frombuffer(heard, dtype="<i2")).max() < 2500


@_WINDOWS
@pytest.mark.parametrize("whispered", [True, False])
def test_a_whisper_after_the_chime_is_not_rejected_early(
    tmp_path, monkeypatch, whispered, window
):
    # The lock stays with the first event loop that had to wait for it.
    monkeypatch.setattr("wyoming_murdock.handler._MODEL_LOCK", asyncio.Lock())
    handler = _handler(tmp_path)
    ctx = handler.context
    ctx.vad = _DeafToWhispers()
    ctx.set_skip_leading_seconds(window)
    ctx.set_enable_early_reject(True)
    # Whoever speaks, it is not how Jonas is known.
    _teach(ctx.speakers, "Jonas", STYLE_NORMAL if whispered else STYLE_WHISPER)
    pcm = _chime() + _sound(whispered, level=500)

    async def go():
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        for i in range(0, len(pcm), 2048):
            await handler.handle_event(
                AudioChunk(rate=16000, width=2, channels=1, audio=pcm[i:i + 2048]).event()
            )
        await handler._reject_probe_task
        await handler.handle_event(AudioStop().event())

    asyncio.run(go())
    [event] = ctx.recognition.list_events()
    assert (event.outcome == OUTCOME_BLOCKED_EARLY_REJECT) is not whispered


@pytest.mark.parametrize("room", [0.001, 0.004, 0.008, 0.015])
def test_a_voice_after_the_chime_is_no_whisper_in_any_room(tmp_path, room):
    """With silence in place of the chime, that would pass for the room, and
    the noise in every pause for a whisper."""
    handler = _handler(tmp_path)
    ctx = handler.context
    ctx.vad = _DeafToWhispers()
    pause = np.zeros(8000)
    command = np.concatenate([pause, voiced(amp=6 * room, seconds=1.2), pause])
    command = 32767 * (command + _room_tone(room, command.size / 16000))
    _run(handler, _chime() + command.astype("<i2").tobytes())
    [event] = ctx.recognition.list_events()
    assert event.whisper is False and event.whisper_score < 0.3


def test_nothing_is_learned_from_a_recognised_whisper(tmp_path):
    handler = _handler(tmp_path, auto_enroll=True)
    ctx = handler.context
    jonas = _teach(ctx.speakers, "Jonas", STYLE_NORMAL)
    _teach(ctx.speakers, "Jonas", STYLE_WHISPER)

    def voiceprint():
        return ctx.speakers.voiceprints()[0]["centroid"]

    def learned():
        return [s["source"] for s in ctx.speakers.list_samples(jonas)].count("auto")

    before = voiceprint()
    _run(handler, _command(whispered=True))
    [event] = ctx.recognition.list_events()
    assert (event.matched_speaker, event.whisper) == ("Jonas", True)
    np.testing.assert_allclose(voiceprint(), before, atol=1e-6)
    assert learned() == 0

    # Spoken normally, a command as far from the voiceprint is learned from.
    _run(handler, _command(whispered=False))
    assert learned() == 1


def test_whisper_flag_and_score_reach_the_event_payload():
    from murdock.core.event_payload import build_recognition_payload

    p = build_recognition_payload(
        speaker="Jonas", is_known=True, confidence=0.9,
        satellite_id="wohnzimmer", whisper=True, whisper_score=0.87,
    )
    assert p["whisper"] is True
    assert p["whisper_score"] == pytest.approx(0.87)

    # Below the bar: no flag, but the score still travels so a consumer
    # can apply its own threshold.
    p2 = build_recognition_payload(
        speaker="Jonas", is_known=True, confidence=0.9,
        satellite_id="wohnzimmer", whisper=False, whisper_score=0.41,
    )
    assert "whisper" not in p2
    assert p2["whisper_score"] == pytest.approx(0.41)


def test_samples_api_exposes_style():
    """The UI badge reads `style`; the response model must not drop it.

    Regression: SampleOut listed every other column, so the samples list
    could never tell a whispered clip from a normal one.
    """
    from murdock.api.routes_speakers import SampleOut

    assert "style" in SampleOut.model_fields
    out = SampleOut(
        id=1, duration_sec=2.0, created_at=0.0, style="whisper",
    )
    assert out.style == "whisper"
    # A row from the store must survive the round trip unchanged.
    row = {
        "id": 2, "duration_sec": 1.5, "source": "postbox", "filename": None,
        "created_at": 1.0, "quality_score": 0.8, "satellite_id": "wohnzimmer",
        "style": "whisper",
    }
    assert SampleOut(**row).style == "whisper"
