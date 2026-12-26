"""Learning a voice at a satellite: questions, answers, samples, profile."""

from __future__ import annotations

import asyncio
import functools
import json
import queue
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from wyoming.audio import AudioChunk, AudioStart, AudioStop

from murdock.api.routes_voice_training import router as voice_router
from murdock.api.routes_wake import router as wake_router
from murdock.config import Settings
from murdock.core.context import AppContext
from murdock.core.db import open_db
from murdock.core.speaker_store import SpeakerStore
from test_wake_proxy import _Tools, _proxy, _settle
from test_wake_training import _drive_open
from wyoming_murdock import voice_training as mod
from wyoming_murdock import wake_training
from wyoming_murdock.handler import MurdockHandler
from wyoming_murdock.voice_training import QUESTIONS
from wyoming_murdock.wake_proxy import RunRecord, WakeTurn
from wyoming_murdock.wake_training import TrainingStore

SATELLITE = "assist_satellite.wohnzimmer"
ANNA, BEN = 0x10, 0x20      # how loud they are tells them apart here


def _said(seconds: float, who: int = ANNA) -> bytes:
    return bytes([1, who]) * round(seconds * 16000)


def _pause(seconds: float) -> bytes:
    return b"\0\0" * round(seconds * 16000)


class _Ears(_Tools):
    """A speaker model for which a voice is how loud it is."""

    def __init__(self, profiles=()):
        super().__init__()
        self.profiles = list(profiles)

    @staticmethod
    def vector(who: int) -> np.ndarray:
        return np.asarray([who == ANNA, who == BEN, 0.1], dtype=np.float32)

    async def embed(self, audio):
        loud = np.frombuffer(audio, np.int16)
        counts = {who: int(np.sum(loud >> 8 == who)) for who in (ANNA, BEN)}
        return self.vector(max(counts, key=counts.get))

    async def speech(self, audio):
        loud = np.frombuffer(audio, np.int16)[::160] != 0
        edges = np.flatnonzero(np.diff(np.concatenate([[0], loud, [0]])))
        return [(a / 100, b / 100) for a, b in zip(edges[::2], edges[1::2])]

    def voiceprints(self, satellite_id):
        return self.profiles


@pytest.fixture(autouse=True)
def _soon(monkeypatch):
    monkeypatch.setattr(mod, "_START_SECONDS", 0.3)
    monkeypatch.setattr(mod, "_QUIET_SECONDS", 0.03)
    monkeypatch.setattr(mod, "_POLL_SECONDS", 0.005)


class _Satellite:
    """Asks what it is told to, and hears the next answer: speech as PCM,
    None when it does not listen, an exception when it cannot be opened."""

    def __init__(self, tmp_path, *answers, tools=None):
        self.answers = list(answers)
        self.asked: list[str] = []
        self.announced: list[str] = []
        self.before_answer = lambda: None
        self.proxy = _proxy(tmp_path, tools=tools or _Ears())
        self.proxy._start_conversation = self._ask
        self.proxy._announce = self._say

    async def _say(self, satellite_id, message):
        self.announced.append(message)

    async def _ask(self, satellite_id, message):
        self.asked.append(message)
        answer = self.answers.pop(0) if self.answers else b""
        self.before_answer()
        if isinstance(answer, Exception):
            raise answer
        if answer is not None:
            self._hear(satellite_id, answer)

    def _hear(self, satellite_id, *answers, role="open"):
        store = self.proxy.training
        session = store.active_for(satellite_id)
        record = RunRecord(training=session.id, training_role=role)
        self.proxy._live[id(record)] = record

        async def listen():
            await asyncio.sleep(0.02)
            self.proxy._live.pop(id(record))
            for pcm in answers:
                segments = [[a * 1000, b * 1000] for a, b in await _Ears().speech(pcm)]
                store.add_run(session.id, {
                    "role": role, "audio": store.store_audio(session.id, role, pcm),
                    "segments": segments, "audio_ms": len(pcm) // 32,
                    "endpoint": "silence" if segments else "no_speech"})

        self.task = asyncio.get_running_loop().create_task(listen())

    async def train(self, speaker="Anna", **kwargs):
        started = await self.proxy.voices.start(SATELLITE, speaker, **kwargs)
        await self.proxy.wait_idle()
        return self.proxy.training.get(started["id"])


def _on_a_loop(test):
    @functools.wraps(test)
    def run(*args, **kwargs):
        asyncio.run(test(*args, **kwargs))
    return run


@_on_a_loop
async def test_questions_are_asked_until_there_is_enough_speech(tmp_path):
    satellite = _Satellite(tmp_path, *[_said(15)] * 8)
    session = await satellite.train()
    assert satellite.asked == [q.format(name="Anna") for q in QUESTIONS["de"][:3]]
    assert "Anna" in satellite.asked[0]
    assert session.state == "ready" and session.error is None
    assert session.speech_seconds == 45.0
    # Fifteen seconds without a pause make three samples of five.
    assert [c["seconds"] for c in session.clips] == [5.0] * 9
    assert all(c["ok"] for c in session.clips)
    for clip in session.clips:
        assert satellite.proxy.training.audio_path(session.id, clip["name"]) is not None
    assert satellite.announced == ["Danke Anna, das war's schon."]
    assert satellite.proxy.training.active_for(SATELLITE) is None


@_on_a_loop
async def test_somebody_else_talking_is_marked(tmp_path):
    answers = [_said(6) + _pause(1) + _said(5, BEN), _said(16), _said(16)]
    ears = _Ears([{"id": 2, "name": "Ben", "centroid": _Ears.vector(BEN), "satellite": None}])
    session = await _Satellite(tmp_path, *answers, tools=ears).train()
    assert [(c["ok"], c["sounds_like"]) for c in session.clips[:3]] == [
        (True, None), (False, "Ben"), (True, None)]
    assert sum(c["ok"] for c in session.clips) == len(session.clips) - 1


@_on_a_loop
async def test_nobody_answering_ends_it(tmp_path):
    satellite = _Satellite(tmp_path, _said(5), b"\0\0" * 16000, b"\0\0" * 16000, _said(20))
    session = await satellite.train()
    assert len(satellite.asked) == 3 and session.state == "ready"
    assert len(session.clips) == 1
    # Not a word at all: nothing to choose from, and that is said.
    silent = _Satellite(tmp_path / "other", b"\0\0" * 16000, b"\0\0" * 16000)
    session = await silent.train()
    assert (session.state, session.error) == ("error", "too little speech for a voice sample")


@_on_a_loop
async def test_a_satellite_that_cannot_be_opened_or_does_not_listen(tmp_path):
    refused = await _Satellite(tmp_path, RuntimeError("entity not found")).train()
    assert (refused.state, refused.error) == ("error", "entity not found")
    deaf = await _Satellite(tmp_path / "b", None).train()
    assert (deaf.state, deaf.error) == ("error", "the satellite did not listen")
    # Lost on the way: what was said until then is still there.
    satellite = _Satellite(tmp_path / "c", _said(12), RuntimeError("gone"))
    lost = await satellite.train()
    assert lost.state == "ready" and len(lost.clips) == 2 and satellite.announced == []


@_on_a_loop
async def test_a_wake_word_in_the_middle_of_an_answer_starts_another_run(tmp_path):
    """The satellite stops listening when it hears one, and starts again:
    both runs are the one answer, and no question comes between them."""
    satellite = _Satellite(tmp_path, _said(5), _said(40))
    hear = satellite._hear

    def twice(satellite_id, pcm):
        if len(satellite.asked) == 1:
            hear(satellite_id, pcm)
            first = satellite.task

            async def again():
                await first
                hear(satellite_id, _said(6), role="detected")
            asyncio.get_running_loop().create_task(again())
        else:
            hear(satellite_id, pcm)

    satellite._hear = twice
    session = await satellite.train()
    assert len(satellite.asked) == 2
    assert [r["role"] for r in session.runs] == ["open", "detected", "open"]
    assert session.speech_seconds == 51.0
    assert wake_training.label_for("voice", None, "Satori") is None


@_on_a_loop
async def test_stopped_it_takes_the_answer_going_on_and_asks_no_more(tmp_path):
    satellite = _Satellite(tmp_path, *[_said(8)] * 8)
    voices = satellite.proxy.voices

    def stop():
        if len(satellite.asked) == 2:
            [active] = [s for s in voices.status()["sessions"] if s["active"]]
            assert voices.stop(active["id"])
            assert voices.status()["sessions"][0]["stopping"] is True

    satellite.before_answer = stop
    session = await satellite.train(word="Satori")
    assert len(satellite.asked) == 2 and session.speech_seconds == 16.0
    assert session.state == "ready"
    assert satellite.announced == [] and len(satellite.proxy.training.sessions) == 1
    assert voices.stop(session.id) is False


@_on_a_loop
async def test_the_wake_word_is_asked_for_at_the_end(tmp_path):
    satellite = _Satellite(tmp_path, _said(20), _said(21))
    session = await satellite.train(word="Satori")
    voice, wake = satellite.proxy.training.sessions
    assert voice is session and session.state == "ready"
    assert (wake.kind, wake.word, wake.speaker, wake.count) == ("wake", "Satori", "Anna", 5)
    assert "Satori" in satellite.asked[-1] and satellite.announced == []
    # Each has its own list.
    assert [s["id"] for s in satellite.proxy.voices.status()["sessions"]] == [voice.id]
    assert [s["id"] for s in satellite.proxy.training_status()["sessions"]] == [wake.id]


@_on_a_loop
async def test_one_at_a_time_on_a_satellite_and_only_with_a_name(tmp_path):
    satellite = _Satellite(tmp_path, _said(41))
    voices = satellite.proxy.voices
    with pytest.raises(ValueError):
        await voices.start(SATELLITE, "  ")
    await voices.start(SATELLITE, "Anna")
    with pytest.raises(RuntimeError):
        await voices.start(SATELLITE, "Ben")
    await satellite.proxy.wait_idle()
    satellite.proxy._start_conversation = None
    assert voices.status()["available"] is False
    with pytest.raises(RuntimeError):
        await voices.start(SATELLITE, "Anna")


def test_what_nobody_chose_from_is_deleted_after_a_week(tmp_path):
    store = TrainingStore(tmp_path)
    old = store.start(SATELLITE, kind="voice", word=None, count=1, seconds=60, message="",
                      speaker="Anna")
    store.store_audio(old.id, "open", _said(1))
    old.state = "ready"
    wake = store.start("assist_satellite.flur", kind="wake", word="Satori", count=1,
                       seconds=60, message="")
    old.started -= 8 * 24 * 3600
    wake.started -= 8 * 24 * 3600
    store.save()
    again = TrainingStore(tmp_path)
    assert [s.id for s in again.sessions] == [wake.id]
    assert not (tmp_path / old.id).exists()


def test_a_restart_ends_the_questions_but_not_the_choice(tmp_path):
    store = TrainingStore(tmp_path)
    states = {}
    for i, state in enumerate(("listening", "cutting", "ready", "saving")):
        session = store.start(f"assist_satellite.s{i}", kind="voice", word=None, count=1,
                              seconds=60, message="", speaker="Anna")
        session.state = state
        states[session.id] = state
    store.save()
    after = {states[s.id]: s.state for s in TrainingStore(tmp_path).sessions}
    assert after == {"listening": "error", "cutting": "error", "ready": "ready",
                     "saving": "ready"}


# --- as Home Assistant drives it ---------------------------------------------------------


def test_from_the_question_to_the_samples_over_the_real_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "ENOUGH_SECONDS", 8.0)
    monkeypatch.setattr(mod, "_START_SECONDS", 10.0)
    asked: queue.Queue = queue.Queue()

    async def ask(satellite_id, message):
        asked.put(message)

    proxy = _proxy(tmp_path, tools=_Ears())
    proxy._start_conversation = ask
    chunk = 3200
    # A pause to think, two seconds long, does not end the answer.
    answer = _said(3) + _pause(2) + _said(2.5) + _pause(3)
    with TestClient(proxy.build_app()) as client:
        started = client.portal.call(functools.partial(
            proxy.voices.start, SATELLITE, "Anna", language="en"))
        for number in range(2):
            assert asked.get(timeout=5) == QUESTIONS["en"][number].format(name="Anna")
            events = _drive_open(
                client, [answer[i:i + chunk] for i in range(0, len(answer), chunk)])
            assert events[-1]["type"] == "stt-vad-end" and events[-1]["timestamp"] >= 7500
        _settle(client, proxy)
    session = proxy.training.get(started["id"])
    assert asked.empty() and session.state == "ready", session.error
    assert [c["seconds"] for c in session.clips] == [5.5, 5.5]
    assert all(r["label"] is None for r in proxy.records)


def test_the_status_counts_along_while_somebody_answers(tmp_path):
    proxy = _proxy(tmp_path, tools=_Ears())
    session = proxy.training.start(SATELLITE, kind="voice", word=None, count=1, seconds=60,
                                   message="", speaker="Anna")
    session.speech_seconds = 12.0
    [before] = proxy.voices.status()["sessions"]
    record = RunRecord(training=session.id, training_role="open")
    record.speech = [[0.5, 3.0], [4.0, 5.5]]
    proxy._live[1] = record
    [during] = proxy.voices.status()["sessions"]
    assert (before["listening"], before["speech_seconds"]) == (False, 12.0)
    assert (during["listening"], during["speech_seconds"]) == (True, 16.0)
    assert session.speech_seconds == 12.0


def test_the_history_keeps_no_second_copy_of_an_answer(tmp_path):
    stored = []
    ctx = AppContext(
        settings=Settings(), db=open_db(tmp_path / "m.db"), embedder=None, vad=None,
        speakers=SimpleNamespace(list_speakers=lambda: []), unknown=None, ha=None,
        mqtt=SimpleNamespace(get_active_satellite=lambda: None,
                             get_active_satellite_area=lambda: None),
        recognition=SimpleNamespace(record=lambda **kw: 7),
    )
    ctx.stt_services.create("Main", "voxtral", {"api_key": "k"})
    store = TrainingStore(tmp_path / "t")
    session = store.start(SATELLITE, kind="voice", word=None, count=1, seconds=60, message="",
                          speaker="Anna")
    run = RunRecord(training=session.id, training_role="open")
    turn = WakeTurn(satellite_id=SATELLITE, wake_word=None, verdict=None,
                    started_at="2026-12-26T12:00:00", wake_word_audio_ms=None,
                    boundary_ms=None, wake_audio=b"", link="time", run=run)
    ctx.wake_proxy = SimpleNamespace(claim_turn=lambda **kw: turn, training=store)
    handler = MurdockHandler(SimpleNamespace(upstream_uri="tcp://unused:1"), ctx,
                             SimpleNamespace(), SimpleNamespace())
    handler._store_event_audio = lambda event_id: stored.append(handler._session_audio)
    sent = []

    async def write_event(event):
        sent.append(event)

    handler.write_event = write_event

    async def scenario():
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        await handler.handle_event(AudioChunk(
            rate=16000, width=2, channels=1, audio=_said(2)).event())
        await handler.handle_event(AudioStop().event())

    asyncio.run(scenario())
    assert [e.data["text"] for e in sent if e.type == "transcript"] == [""]
    assert stored == [b""]


# --- into the profile ---------------------------------------------------------------------


class _Embedder:
    def __init__(self):
        self.calls = 0

    def embed_pcm(self, pcm):
        self.calls += 1
        vector = np.zeros(192, dtype=np.float32)
        vector[np.frombuffer(pcm, np.int16)[len(pcm) // 4] >> 8] = 1.0
        return vector


def _store(tmp_path):
    return SpeakerStore(open_db(tmp_path / "s.db"), _Embedder())


def test_many_samples_at_once_make_one_profile(tmp_path):
    speakers = _store(tmp_path)
    speakers.enroll("Anna", _said(3), 3.0)
    speaker, total = speakers.enroll_many(
        "Anna", [_said(4), _said(5), _said(6)], satellite_id=SATELLITE, source="satellite")
    assert (speaker.name, total, speaker.enrollment_count) == ("Anna", 4, 4)
    samples = speakers.list_samples(speaker.id)
    assert [s["source"] for s in samples].count("satellite") == 3
    assert {s["satellite_id"] for s in samples} == {None, SATELLITE}
    [print_] = speakers.voiceprints(SATELLITE)
    assert print_["satellite"] is not None and print_["centroid"][ANNA] == pytest.approx(1.0)
    # A new person is made on the way.
    ben, total = speakers.enroll_many("Ben", [_said(4, BEN)])
    assert total == 1 and {s.name for s in speakers.list_speakers()} == {"Anna", "Ben"}


def test_all_samples_or_none(tmp_path, monkeypatch):
    speakers = _store(tmp_path)
    for bad in ([], [_said(4), _said(0.5)]):
        with pytest.raises(ValueError):
            speakers.enroll_many("Anna", bad)
    with pytest.raises(ValueError):
        speakers.enroll_many("Anna", [_said(4)], source="nowhere")
    monkeypatch.setattr(speakers, "_write_centroid", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        speakers.enroll_many("Anna", [_said(4)])
    assert speakers.list_speakers() == []


def _api(proxy, speakers=None, *, silent=(), hearing=(SATELLITE,), away=False):
    async def status():
        if away:
            raise RuntimeError("Home Assistant does not answer")
        return {"silent": list(silent), "hearing": list(hearing)}

    recalibrated = []
    app = FastAPI()
    app.state.context = SimpleNamespace(
        wake_proxy=proxy, speakers=speakers, quiet=SimpleNamespace(status=status),
        schedule_recalibration=lambda: recalibrated.append(1))
    app.include_router(voice_router)
    app.include_router(wake_router)
    return TestClient(app), recalibrated


def _ready(client, proxy):
    until = time.monotonic() + 5
    while time.monotonic() < until:
        [session] = client.get("/api/voice-training").json()["sessions"]
        if session["state"] in ("ready", "error"):
            return session
        time.sleep(0.02)
    raise AssertionError(session)


def test_the_api_from_start_to_the_profile(tmp_path):
    satellite = _Satellite(tmp_path, _said(20) + _pause(1) + _said(4, BEN), _said(21))
    speakers = _store(tmp_path)
    client, recalibrated = _api(satellite.proxy, speakers)
    base = "/api/voice-training"
    with client:
        status = client.get(base).json()
        assert status["available"] and status["sessions"] == []
        started = client.post(base, json={"satellite_id": SATELLITE, "speaker": "Anna"})
        assert started.status_code == 200, started.text
        assert client.delete(f"{base}/{started.json()['id']}").status_code == 409
        session = _ready(client, satellite.proxy)
        url = f"{base}/{session['id']}"
        good = [c["name"] for c in session["clips"] if c["ok"]]
        assert len(good) == len(session["clips"]) - 1
        heard = client.get(f"{url}/audio/{good[0]}")
        assert heard.status_code == 200 and heard.headers["content-type"] == "audio/wav"
        assert client.get(f"{url}/audio/nothing.wav").status_code == 404
        assert client.post(f"{url}/save", json={"clips": ["../x.wav"]}).status_code == 400
        saved = client.post(f"{url}/save", json={"clips": good}).json()
        assert (saved["speaker_name"], saved["saved"]) == ("Anna", len(good))
        # Gone from the list, and everything that was said with it.
        assert client.get(base).json()["sessions"] == []
        assert client.post(f"{url}/save", json={"clips": good}).status_code == 404
    assert not (tmp_path / "wake_runs" / "training" / session["id"]).exists()
    assert recalibrated == [1]
    assert speakers.list_satellite_profiles(saved["speaker_id"]) == {SATELLITE: len(good)}


def test_the_api_keeps_the_samples_when_saving_fails(tmp_path):
    satellite = _Satellite(tmp_path, _said(41))
    broken = SimpleNamespace(enroll_many=lambda *a, **k: 1 / 0)
    client, _ = _api(satellite.proxy, broken)
    with client:
        client.post("/api/voice-training", json={"satellite_id": SATELLITE, "speaker": "Anna"})
        session = _ready(client, satellite.proxy)
        url = f"/api/voice-training/{session['id']}"
        names = [c["name"] for c in session["clips"]]
        assert client.post(f"{url}/save", json={"clips": names}).status_code == 500
        assert _ready(client, satellite.proxy)["state"] == "ready"
        assert client.delete(url).json() == {"deleted": session["id"]}
        assert client.delete(url).status_code == 404


@pytest.mark.parametrize("hearing, silent, detail", [
    ([], [SATELLITE], "the satellite's microphone is off"),
    ([], [], "the satellite is not reachable"),
])
def test_the_api_refuses_a_satellite_that_would_not_hear(tmp_path, hearing, silent, detail):
    satellite = _Satellite(tmp_path)
    client, _ = _api(satellite.proxy, hearing=hearing, silent=silent)
    with client:
        refused = client.post("/api/voice-training",
                              json={"satellite_id": SATELLITE, "speaker": "Anna"})
    assert (refused.status_code, refused.json()["detail"]) == (409, detail)
    assert satellite.asked == []


def test_the_api_tries_all_the_same_when_home_assistant_does_not_say(tmp_path):
    satellite = _Satellite(tmp_path, _said(41))
    client, _ = _api(satellite.proxy, away=True)
    with client:
        assert client.post("/api/voice-training", json={
            "satellite_id": SATELLITE, "speaker": "Anna"}).status_code == 200
        assert _ready(client, satellite.proxy)["state"] == "ready"
