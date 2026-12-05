"""Trimming: only the voice of whoever said the wake word reaches speech-to-text.

The speaker model is a stand-in here. Each voice is a constant sample
level and the "embedding" says which levels a clip holds, so a window's
distance to the wake word follows from how much of it is the speaker's.
"""

from __future__ import annotations

import asyncio
import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from murdock.config import Settings
from murdock.core.context import AppContext
from murdock.core.db import open_db
from murdock.core.trimming import (
    OTHER,
    OWN,
    TRIM_OBSERVE,
    TRIM_ON,
    UNSURE,
    VoiceTrack,
    label_for,
    trim,
)
from wyoming_murdock.endpointer import EndOfSpeech, Endpointer
from wyoming_murdock.handler import MurdockHandler
from wyoming_murdock.wake_proxy import WakeTurn

from test_wake_proxy import _App, _Tools, _proxy, _settle, _types

FRAME = 1024                  # 32 ms, as Silero hears it
FRAME_SECONDS = 0.032
LEVELS = {"own": 1000, "other": 3000, "third": 5000, "pause": 0}
# The speaker's own voice, the television's, and a voice in between
# (distance 0.5: neither close enough nor far enough to decide).
_VOICES = {1000: (1.0, 0.0, 0.0), 3000: (0.0, 1.0, 0.0), 5000: (0.5, 0.866, 0.0)}
OWN_VOICE = np.asarray((1.0, 0.0, 0.0), dtype=np.float32)
# The tests of the track count in 1 s windows; the default is 1.5 s.
ONE_SECOND = {"window_seconds": 1.0}


def _embed(pcm: bytes) -> np.ndarray:
    samples = np.frombuffer(pcm, dtype="<i2")
    vec = np.zeros(3)
    for level, direction in _VOICES.items():
        vec += np.count_nonzero(samples == level) * np.asarray(direction)
    vec[2] += 1e-6
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _frames(kind: str, n: int = 1) -> bytes:
    return np.full(512 * n, LEVELS[kind], dtype="<i2").tobytes()


def _track(*segments):
    """A track fed as the endpointer feeds it, and the audio it heard."""
    track = VoiceTrack(OWN_VOICE, _embed, FRAME, **ONE_SECOND)
    pcm = bytearray()
    for kind, n in segments:
        for _ in range(n):
            frame = _frames(kind)
            track.push(frame, kind != "pause")
            pcm += frame
    return track, bytes(pcm)


def _count(pcm: bytes, kind: str) -> int:
    """How many frames' worth of a voice the audio holds."""
    return int(np.count_nonzero(np.frombuffer(pcm, dtype="<i2") == LEVELS[kind])) // 512


# --- the track ---------------------------------------------------------------


def test_distances_are_labelled_with_a_band_left_undecided():
    assert label_for(0.30) == OWN and label_for(0.45) == OWN
    assert label_for(0.50) == UNSURE
    assert label_for(0.55) == OTHER and label_for(0.95) == OTHER


def test_a_wake_word_too_short_or_unembeddable_gives_no_track():
    assert VoiceTrack.from_wake(_frames("own", 10), _embed, FRAME) is None   # 0.32 s

    def broken(pcm):
        raise ValueError("too short")

    assert VoiceTrack.from_wake(_frames("own", 40), broken, FRAME) is None


def test_a_profile_is_followed_by_the_nearer_of_its_voiceprints():
    mic = np.asarray((0.0, 1.0, 0.0))
    track = VoiceTrack.for_speaker([OWN_VOICE, mic], _embed, FRAME, **ONE_SECOND)
    for _ in range(31):
        track.push(_frames("other"), True)
    # The television sounds exactly like this microphone's centroid.
    assert track.windows[0].distance == pytest.approx(0.0, abs=1e-4)
    assert VoiceTrack.for_speaker([], _embed, FRAME) is None
    assert VoiceTrack.for_speaker([np.zeros(3)], _embed, FRAME) is None


def test_by_default_windows_are_one_and_a_half_seconds_every_half_second():
    track = VoiceTrack(OWN_VOICE, _embed, FRAME)
    for _ in range(80):
        track.push(_frames("own"), True)
    # 1.5 s (47 frames) every 0.5 s (16 frames): at 47, 63, 79.
    assert [w.end for w in track.windows] == [1.504, 2.016, 2.528]


def test_a_window_is_judged_every_half_second_when_mostly_speech():
    track, _ = _track(("own", 94))
    # 1 s windows (31 frames) every 0.5 s (16 frames): at 31, 47, 63, 79.
    assert [(w.start, w.end) for w in track.windows] == [
        (0.0, 0.992), (0.512, 1.504), (1.024, 2.016), (1.536, 2.528)]
    assert {w.label for w in track.windows} == {OWN}
    silent, _ = _track(("own", 10), ("pause", 40))
    assert silent.windows == []


def test_another_voice_is_heard_now_after_two_windows_of_it():
    track, _ = _track(("own", 62), ("other", 34))
    assert track.own_heard and not track.other_now       # one window of it
    track, _ = _track(("own", 62), ("other", 62))
    assert track.other_now
    assert track.summary()[OWN] == 4 and track.summary()[OTHER] == 2


def test_other_references_are_measured_but_never_judge():
    others = {"tv": np.asarray((0.0, 1.0, 0.0)), "silent": np.zeros(3), "foreign": np.ones(5)}
    track = VoiceTrack.from_wake(_frames("own", 40), _embed, FRAME, others=others, **ONE_SECOND)
    assert track.other_names == ["tv"]          # nothing to measure against, or not comparable
    for _ in range(31):
        track.push(_frames("other"), True)
    [window] = track.windows
    assert window.label == OTHER and window.distance == pytest.approx(1.0, abs=1e-4)
    assert window.others == {"tv": pytest.approx(0.0, abs=1e-4)}


def test_window_and_hop_can_be_chosen():
    track = VoiceTrack.from_wake(_frames("own", 40), _embed, FRAME,
                                 window_seconds=2.0, hop_seconds=1.0)
    for _ in range(94):
        track.push(_frames("own"), True)
    # 2 s (62 frames) every 1 s (31 frames): at 62 and 93.
    assert [(w.start, w.end) for w in track.windows] == [(0.0, 1.984), (0.992, 2.976)]


def test_a_failing_model_is_counted_not_raised():
    calls = {"n": 0}

    def flaky(pcm):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("onnx")
        return _embed(pcm)

    track = VoiceTrack.from_wake(_frames("own", 40), flaky, FRAME, **ONE_SECOND)
    for _ in range(47):
        assert track.push(_frames("own"), True) is None
    assert track.errors == 2 and track.windows == []


# --- trimming ------------------------------------------------------------------


def test_the_television_between_the_speakers_words_is_cut():
    track, pcm = _track(("own", 47), ("other", 94), ("own", 47))
    result = trim(pcm, track)
    assert result.applied and result.reason is None
    # Every frame of the speaker's is kept, in order.
    assert _count(result.audio, "own") == 94
    own = np.frombuffer(result.audio, dtype="<i2")
    assert own[0] == LEVELS["own"] and own[-1] == LEVELS["own"]
    # Of the television's 3 s, what only "other" windows covered is gone;
    # the half windows at its edges, judged with the speaker's words, stay.
    assert result.cut_other_seconds == pytest.approx(65 * FRAME_SECONDS)
    assert _count(result.audio, "other") == 29
    assert result.kept_speech_seconds == pytest.approx(123 * FRAME_SECONDS)


def test_a_voice_neither_close_nor_far_is_kept():
    track, pcm = _track(("own", 47), ("third", 94), ("own", 47))
    result = trim(pcm, track)
    assert not result.applied and result.reason == "no other voice"
    assert result.audio is pcm


def test_without_the_speakers_own_voice_nothing_is_cut():
    # A wake word from the television: whose voice would be "own"?
    track, pcm = _track(("other", 94))
    result = trim(pcm, track)
    assert not result.applied and result.reason == "own voice not heard"


def test_long_pauses_are_shortened_to_their_edges():
    track, pcm = _track(("own", 47), ("pause", 47), ("own", 31), ("other", 94))
    result = trim(pcm, track)
    assert result.applied
    # 1.504 s of pause, 0.15 s kept on each side.
    assert result.cut_pause_seconds == pytest.approx(47 * FRAME_SECONDS - 0.3)
    assert _count(result.audio, "own") == 78


def test_audio_that_starts_later_or_earlier_than_the_track_is_cut_in_the_same_places():
    track, pcm = _track(("own", 47), ("other", 94), ("own", 47))
    whole = trim(pcm, track).audio
    half_second = 8000 * 2
    assert trim(pcm[half_second:], track, 0.5).audio == whole[half_second:]
    before = np.full(4000, 7, dtype="<i2").tobytes()          # 0.25 s, nobody
    assert trim(before + pcm, track, -0.25).audio == before + whole


def test_an_empty_track_cuts_nothing():
    track = VoiceTrack(OWN_VOICE, _embed, FRAME)
    result = trim(b"\x01\x00" * 16000, track)
    assert not result.applied and result.reason == "no track"


# --- the endpointer --------------------------------------------------------------


def _loudness(chunk: bytes) -> float:
    return 0.9 if np.abs(np.frombuffer(chunk, dtype="<i2")).mean() > 500 else 0.0


def _endpoint(*segments, end_on_other_voice: bool) -> Endpointer:
    track = VoiceTrack(OWN_VOICE, _embed, FRAME, **ONE_SECOND)
    endpointer = Endpointer(_loudness, FRAME, EndOfSpeech(), voice=track,
                            end_on_other_voice=end_on_other_voice)
    endpointer.process(b"".join(_frames(kind, n) for kind, n in segments))
    return endpointer


def test_with_trimming_on_the_command_ends_when_the_speaker_stops_not_the_tv():
    endpointer = _endpoint(("own", 62), ("other", 250), ("pause", 40), end_on_other_voice=True)
    # Two windows of the television (at 95 and 111 frames), then the
    # second of silence the command ends on, counting the TV as silence.
    assert endpointer.reason == "other_voice"
    assert endpointer.ended_at == pytest.approx(142 * FRAME_SECONDS)
    assert endpointer.voice_ended_at == endpointer.ended_at


def test_observing_only_notes_where_the_speaker_stopped():
    endpointer = _endpoint(("own", 62), ("other", 250), ("pause", 40), end_on_other_voice=False)
    assert endpointer.reason == "silence"
    assert endpointer.ended_at == pytest.approx((312 + 32) * FRAME_SECONDS)
    assert endpointer.voice_ended_at == pytest.approx(142 * FRAME_SECONDS)


def test_a_command_never_ends_on_another_voice_before_the_speakers_own():
    endpointer = _endpoint(("other", 200), ("pause", 40), end_on_other_voice=True)
    assert endpointer.reason == "silence"
    assert endpointer.ended_at == pytest.approx((200 + 32) * FRAME_SECONDS)


def test_without_a_track_the_endpointer_is_as_before():
    endpointer = Endpointer(_loudness, FRAME, EndOfSpeech(), end_on_other_voice=True)
    assert not endpointer.end_on_other_voice
    endpointer.process(_frames("own", 62) + _frames("other", 100) + _frames("pause", 40))
    assert endpointer.reason == "silence" and endpointer.voice_ended_at is None


# --- the wake proxy ----------------------------------------------------------------


class _VoiceTools(_Tools):
    def voice_model(self):
        return _embed


class _ProfileTools(_VoiceTools):
    def voiceprints(self, satellite_id):
        here = satellite_id == "assist_satellite.wohnzimmer"
        return [{"id": 1, "name": "Jonas", "centroid": OWN_VOICE,
                 "satellite": OWN_VOICE if here else None},
                {"id": 2, "name": "Sarah", "centroid": np.asarray((0.0, 0.0, 1.0)),
                 "satellite": None}]


def _jonas_proxy(tmp_path, mode, *, wake_vec=(1.0, 0.0, 0.0)):
    """A proxy whose wake words sound like Jonas (his voiceprint at the
    speaker's own voice), trimming in ``mode``."""
    tools = _ProfileTools(wake_vec=wake_vec)
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=tools)
    proxy.trimming_mode = lambda: mode
    for _ in range(5):
        proxy.prints.add(1, "Jonas", OWN_VOICE, source="enroll")
    return proxy


def _ms(kind: str, ms: int) -> list[bytes]:
    return [np.full(1600, LEVELS[kind], dtype="<i2").tobytes()] * (ms // 100)


def _send_run(client, audio) -> list[dict]:
    with client.websocket_connect("/run") as ws:
        ws.send_text(json.dumps({
            "type": "run-start", "satellite_id": "assist_satellite.wohnzimmer",
            "silence_seconds": 0.7, "wake_word_phrase": "Okay Nabu",
            "wake_word_audio_ms": 1500}))
        for chunk in audio:
            ws.send_bytes(chunk)
        events = [json.loads(ws.receive_text())]
        ws.send_text(json.dumps({"type": "audio-end"}))
        while events[-1]["type"] != "stt-vad-end":
            events.append(json.loads(ws.receive_text()))
    return events


@pytest.mark.parametrize("mode", [TRIM_ON, TRIM_OBSERVE])
def test_a_wake_run_follows_the_speaker_through_the_command(tmp_path, mode):
    proxy = _jonas_proxy(tmp_path, mode)
    audio = _ms("own", 1500) + _ms("own", 1000) + _ms("other", 6000) + _ms("pause", 1500)
    with TestClient(proxy.build_app()) as client:
        events = _send_run(client, audio)
        _settle(client, proxy)
    assert _types(events) == ["wake-word-end", "stt-vad-start", "stt-vad-end"]
    [row] = proxy.records
    assert row["trim_speaker"] == "Jonas" and row["trim_note"] is None
    assert row["voice"][OWN] >= 1 and row["voice"][OTHER] >= 2
    assert row["voice_windows"][0][3] == OWN
    if mode == TRIM_ON:
        # Over long before the television stops (at 8500 ms).
        assert row["endpoint"] == "other_voice"
        assert events[-1]["timestamp"] < 1500 + 4000
        assert row["voice_end_ms"] is None
    else:
        assert row["endpoint"] == "silence"
        assert events[-1]["timestamp"] > 8500
        assert row["voice_end_ms"] < 1500 + 4000


def test_without_trimming_the_run_follows_nobody(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_VoiceTools())
    with TestClient(proxy.build_app()) as client:
        with client.websocket_connect("/run") as ws:
            ws.send_text(json.dumps({
                "type": "run-start", "satellite_id": "assist_satellite.wohnzimmer",
                "silence_seconds": 0.7, "wake_word_phrase": "Okay Nabu",
                "wake_word_audio_ms": 1500}))
            for chunk in _ms("own", 2500) + _ms("pause", 1500):
                ws.send_bytes(chunk)
            json.loads(ws.receive_text())
            ws.send_text(json.dumps({"type": "audio-end"}))
            while json.loads(ws.receive_text())["type"] != "stt-vad-end":
                pass
        _settle(client, proxy)
    [row] = proxy.records
    assert row["voice"] is None and row["endpoint"] == "silence"
    assert row["trim_audio"] is False
    assert not (tmp_path / "wake_runs" / "trim").exists()


@pytest.mark.parametrize("wake_vec, note", [
    ((0.0, 0.0, 1.0), "wake word like nobody (nearest Jonas, 1.00)"),
    ((0.8, 0.0, 0.6), None),                    # 0.2 from Jonas: him
])
def test_the_wake_word_decides_whose_command_is_followed(tmp_path, wake_vec, note):
    proxy = _jonas_proxy(tmp_path, TRIM_ON, wake_vec=wake_vec)
    audio = _ms("own", 1500) + _ms("own", 1000) + _ms("other", 6000) + _ms("pause", 1500)
    with TestClient(proxy.build_app()) as client:
        events = _send_run(client, audio)
        _settle(client, proxy)
    [row] = proxy.records
    assert row["trim_note"] == note and row["trim_audio"] is True
    if note:
        # Nobody followed: the command ends as it always did.
        assert row["trim_speaker"] is None and row["voice"] is None
        assert row["endpoint"] == "silence" and events[-1]["timestamp"] > 8500
    else:
        assert row["trim_speaker"] == "Jonas" and row["endpoint"] == "other_voice"


def test_whose_command_is_followed_is_picked_from_the_voiceprints_and_profiles():
    from wyoming_murdock.wake_proxy import SpeakerView, pick_trim_speaker

    profiles = _ProfileTools().voiceprints("assist_satellite.wohnzimmer")
    jonas = SpeakerView(nearest="Jonas", nearest_id=1, distance=0.5, margin=None)
    name, voice, why = pick_trim_speaker(jonas, profiles, 0.05)
    assert name == "Jonas" and len(voice) == 2 and why is None     # centroid and this mic's
    assert pick_trim_speaker(SpeakerView(nearest="Jonas", nearest_id=1, distance=0.5,
                                         margin=0.01), profiles, 0.05)[2] \
        == "wake word between Jonas and someone else"
    assert pick_trim_speaker(SpeakerView(nearest="Ben", nearest_id=9, distance=0.3),
                             profiles, 0.05)[2] == "Ben has no speaker profile"
    assert pick_trim_speaker(SpeakerView(error="no wake voiceprints yet"), profiles, 0.05)[2] \
        == "no wake voiceprints yet"
    assert pick_trim_speaker(None, profiles, 0.05)[2] == "wake word not recognised in time"


def test_an_observed_run_is_kept_whole_and_measured_again_against_every_reference(tmp_path):
    proxy = _jonas_proxy(tmp_path, TRIM_OBSERVE)
    audio = _ms("own", 1500) + _ms("own", 1000) + _ms("other", 3000) + _ms("pause", 1500)
    with TestClient(proxy.build_app()) as client:
        _send_run(client, audio)
        _settle(client, proxy)
        [row] = proxy.records
        result = client.portal.call(proxy.evaluate_trimming)
        later = client.portal.call(lambda: proxy.evaluate_trimming(since="2999-01-01"))
    assert row["trim_audio"] is True
    stored = tmp_path / "wake_runs" / "trim" / row["clip"]
    # The wake word, the command, and 0.3 s after where it ended.
    with wave.open(str(stored), "rb") as w:
        assert w.getnframes() == (row["vad_end_ms"] + 300) * 16
    [run] = result["runs"]
    assert run["speaker"] == "Jonas" and run["speaker_note"] is None
    assert run["references"] == ["speaker:Jonas", "wake", "wake_voiced", "prints:Jonas",
                                 "profile:Jonas", "mic:Jonas", "profile:Sarah"]
    assert run["endpoint_again"] == row["endpoint"] == "silence"
    # The very windows, at the very distances, the run itself measured.
    assert [w[:3] for w in run["windows"]] == [w[:3] for w in row["voice_windows"]]
    first, last = run["windows"][0], run["windows"][-1]
    # The first 1.5 s: one second of Jonas, half a second of television.
    assert first[2] < 0.45
    assert first[2:8] == pytest.approx([first[2]] * 6, abs=1e-4)     # all of them Jonas
    assert first[8] == pytest.approx(1.0, abs=1e-4)                 # Sarah
    assert last[2:] == pytest.approx([1.0] * 7, abs=1e-4)
    assert later["runs"] == []


def test_a_run_whose_speaker_is_unknown_is_measured_against_the_wake_word(tmp_path):
    proxy = _jonas_proxy(tmp_path, TRIM_OBSERVE, wake_vec=(0.0, 0.0, 1.0))
    audio = _ms("own", 1500) + _ms("own", 2000) + _ms("pause", 1500)
    with TestClient(proxy.build_app()) as client:
        _send_run(client, audio)
        _settle(client, proxy)
        result = client.portal.call(proxy.evaluate_trimming)
    [run] = result["runs"]
    assert run["speaker"] is None and run["references"][0] == "wake"
    assert run["speaker_note"].startswith("wake word like nobody")
    assert run["windows"]


def test_measuring_again_needs_a_speaker_model(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"))
    with pytest.raises(ValueError, match="speaker model"):
        asyncio.run(proxy.evaluate_trimming())


# --- the recognition log ---------------------------------------------------------------


def test_the_trimmed_recording_is_served_next_to_the_others(tmp_path):
    from murdock.api.routes_recognition import event_audio
    from murdock.core.recognition_log import RecognitionLog

    log = RecognitionLog(open_db(tmp_path / "log.db"))
    event_id = log.record(session_id="s1", satellite_id="wz", duration_sec=1.0,
                          outcome="match")
    log.store_audio(event_id, "trimmed", b"\x01\x00" * 1600)
    assert log.audio_for([event_id]) == {event_id: ["trimmed"]}
    response = asyncio.run(event_audio(event_id, "trimmed", SimpleNamespace(recognition=log)))
    assert response.media_type == "audio/wav"


# --- the speech-to-text handler ------------------------------------------------------


class _Log:
    def __init__(self):
        self.shadows = []

    def add_shadow_result(self, event_id, **kwargs):
        self.shadows.append((event_id, kwargs))
        return True


def _handler(tmp_path, mode, track, *, stt_start_ms=1500):
    ctx = AppContext(
        settings=Settings(), db=open_db(tmp_path / "m.db"), embedder=None,
        vad=None, speakers=SimpleNamespace(list_speakers=lambda: []),
        unknown=None, ha=None, mqtt=SimpleNamespace(), recognition=_Log(),
    )
    ctx.stt_services.create("Main", "voxtral", {"api_key": "k"})
    ctx.set_trimming_mode(mode)
    handler = MurdockHandler(SimpleNamespace(upstream_uri="tcp://unused:1"), ctx,
                             SimpleNamespace(), SimpleNamespace())
    handler._wake_turn = WakeTurn(
        satellite_id="assist_satellite.wohnzimmer", wake_word="Okay Nabu",
        verdict="accepted", started_at="2026-12-03T20:00:00", wake_word_audio_ms=1500,
        boundary_ms=1540, wake_audio=b"", link="audio", stt_start_ms=stt_start_ms,
        run=SimpleNamespace(voice=track),
    )
    return handler


def test_trimming_on_hands_everything_after_it_the_trimmed_command(tmp_path):
    track, pcm = _track(("own", 47), ("other", 94), ("own", 47))
    handler = _handler(tmp_path, TRIM_ON, track)
    audio, duration = asyncio.run(handler._apply_trimming(pcm, len(pcm) / 32000))
    assert handler._trimmed and audio == trim(pcm, track).audio
    assert duration == pytest.approx(len(audio) / 32000)
    timing = handler._timing_with_rescue()
    assert timing["trim_applied"] is True
    assert timing["trim_other_ms"] == round(65 * FRAME_SECONDS * 1000)


def test_observing_keeps_the_command_and_transcribes_the_trimmed_one_on_the_side(tmp_path):
    track, pcm = _track(("own", 47), ("other", 94), ("own", 47))
    handler = _handler(tmp_path, TRIM_OBSERVE, track)
    handler.context.get_enable_stt_prep = lambda: False
    heard = []

    async def fake_call(service, audio, *, prepared, language):
        heard.append(audio)
        return {"text": "mach das licht an", "ms": 120.0, "error": None}

    handler._call_service = fake_call

    async def scenario():
        audio, _ = await handler._apply_trimming(pcm, len(pcm) / 32000)
        handler._spawn_trim_comparison(7)
        await asyncio.gather(*(t for t in asyncio.all_tasks() if t is not asyncio.current_task()))
        return audio

    audio = asyncio.run(scenario())
    assert audio is pcm and not handler._trimmed
    assert heard == [trim(pcm, track).audio]
    [(event_id, shadow)] = handler.context.recognition.shadows
    assert event_id == 7 and shadow["engine"] == "Main (trimmed)"
    assert shadow["transcript"] == "mach das licht an" and shadow["service_id"] is None
    assert handler._timing_with_rescue()["trim_applied"] is False


def test_the_stt_audio_is_cut_where_the_run_judged_it(tmp_path):
    # Speech-to-text started 0.5 s into the command the run judged.
    track, pcm = _track(("own", 47), ("other", 94), ("own", 47))
    handler = _handler(tmp_path, TRIM_ON, track, stt_start_ms=2000)
    audio, _ = asyncio.run(handler._apply_trimming(pcm[16000:], 0.0))
    assert audio == trim(pcm, track).audio[16000:]


def test_without_a_linked_run_or_with_trimming_off_nothing_happens(tmp_path):
    track, pcm = _track(("own", 47), ("other", 94), ("own", 47))
    handler = _handler(tmp_path, "off", track)
    assert asyncio.run(handler._apply_trimming(pcm, 1.0)) == (pcm, 1.0)
    assert handler._trim is None
    unlinked = tmp_path / "unlinked"
    unlinked.mkdir()
    handler = _handler(unlinked, TRIM_ON, None)
    assert asyncio.run(handler._apply_trimming(pcm, 1.0)) == (pcm, 1.0)
    assert "trim_applied" not in (handler._timing_with_rescue() or {})
