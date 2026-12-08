"""Collected wake words and wake word trainings.

A wake word can be listed only to be collected: Home Assistant then sends
its audio (and that of every other word on the satellite), Murdock accepts
it unchecked and keeps it. A training has a satellite prompt for wake
words and records what comes, labelled, whole, and never transcribed.
"""

from __future__ import annotations

import asyncio
import json
import time
import wave
from functools import partial
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from wyoming.audio import AudioChunk, AudioStart, AudioStop

from murdock.api.routes_wake import router as wake_router
from murdock.config import Settings
from murdock.core.context import AppContext
from murdock.core.db import open_db
from test_wake_proxy import (
    _App,
    _Tools,
    _chunk,
    _drive,
    _proxy,
    _run_start,
    _settle,
    _silence,
    _types,
)
from wyoming_murdock.handler import MurdockHandler
from wyoming_murdock.wake_proxy import RunRecord, SpeakerView, WakeTurn
from wyoming_murdock.wake_training import (
    TrainingStore,
    default_seconds,
    label_for,
    prompt_for,
)

SATELLITE = "assist_satellite.wohnzimmer"


def _arcadia(proxy, **extra):
    return proxy.set_cascade("arcadia", {"phrase": "Arcadia", "collect": True,
                                         "stages": [], **extra})


def _said(n: int = 30, pause_ms: int = 2500) -> list[bytes]:
    """``n`` × 100 ms of sound, then a pause long enough to end even a
    training run (2 s of silence)."""
    return [_chunk(i) for i in range(n)] + [_silence()] * (pause_ms // 100)


# --- collecting ----------------------------------------------------------------


def test_a_collected_wake_word_is_listed_though_nothing_checks_it(tmp_path):
    proxy = _proxy(tmp_path)
    _arcadia(proxy)
    with TestClient(proxy.build_app()) as client:
        words = client.get("/info").json()["wake_words"]
    assert {"id": "arcadia", "phrase": "Arcadia"} in words
    [arcadia] = [w for w in proxy.cascade_status()["words"] if w["id"] == "arcadia"]
    assert arcadia["listed"] is True and arcadia["checked"] is False
    assert arcadia["collect"] is True


def test_a_disabled_or_uncollected_word_without_stages_is_not_listed(tmp_path):
    proxy = _proxy(tmp_path)
    _arcadia(proxy, enabled=False)
    assert "arcadia" not in [w["id"] for w in proxy.listed_wake_words()]
    proxy.set_cascade("arcadia", {"phrase": "Arcadia", "stages": []})
    assert "arcadia" not in [w["id"] for w in proxy.listed_wake_words()]


def test_a_collected_wake_word_is_accepted_unchecked_kept_and_teaches_nothing(tmp_path):
    jonas = SpeakerView(speaker="Jonas", speaker_id=3, distance=0.1, threshold=0.5,
                        is_match=True)
    tools = _Tools(command=jonas)
    en = _App()
    proxy = _proxy(tmp_path, en=en, tools=tools)
    _arcadia(proxy)
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Arcadia")
        _settle(client, proxy)
    assert _types(events) == ["wake-word-end", "stt-vad-start", "stt-vad-end"]
    assert events[0]["wake_word_output"]["wake_word_audio_ms"] == 1500
    [row] = proxy.records
    assert (row["mode"], row["authority"], row["verdict"]) == ("collect", "collect", "accepted")
    assert row["reason"] == "collected, not checked"
    # Kept to listen to and label, but no voiceprint learns from a word
    # nothing has checked: it could be any word, or none.
    assert row["clip"] and (tmp_path / "wake_runs" / row["clip"]).exists()
    assert row["learnt"] is None and tools.commands == []
    assert en.judged == []


def test_a_collected_word_with_a_usable_stage_is_checked(tmp_path):
    proxy = _proxy(tmp_path, de=_App("rejected", knows=("arcadia",)), tools=_Tools())
    _arcadia(proxy, stages=[{"kind": "remote", "source": "de", "role": "required"}])
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Arcadia")
        _settle(client, proxy)
    assert events[0]["type"] == "wake-word-rejected"
    assert proxy.records[0]["mode"] == "cascade"


# --- what a training is -----------------------------------------------------------


def test_the_prompt_and_how_long_a_training_lasts():
    assert prompt_for("wake", "Satori", 3) == (
        "Training für Satori. Sag jetzt 3 mal Satori, mit kurzen Pausen dazwischen.")
    assert "Satori" in prompt_for("similar", "Satori", 5, "en")
    assert prompt_for("background", None, 5, "xx") == prompt_for("background", None, 5, "de")
    assert default_seconds("wake", 5) == 40.0
    assert default_seconds("background", 5) == 45.0
    assert default_seconds("wake", 500) == 300.0


def test_a_detected_wake_word_is_meant_only_when_it_is_the_one_trained():
    assert label_for("wake", "Satori", "satori") == "wake"
    assert label_for("wake", "Okay Nabu", "okay_nabu") == "wake"
    assert label_for("wake", "Satori", "Okay Nabu") == "false"
    assert label_for("similar", "Satori", "Satori") == "false"
    assert label_for("background", None, "Satori") == "false"


def test_the_store_keeps_one_training_per_satellite_and_ends_them_on_restart(tmp_path):
    store = TrainingStore(tmp_path)
    session = store.start(SATELLITE, kind="wake", word="Satori", count=3, seconds=30,
                          message="x")
    assert store.active_for(SATELLITE) is session
    with pytest.raises(RuntimeError):
        store.start(SATELLITE, kind="background", word=None, count=1, seconds=30, message="x")
    with pytest.raises(ValueError):
        store.start("assist_satellite.kueche", kind="wake", word=None, count=3, seconds=30,
                    message="x")
    with pytest.raises(ValueError):
        store.start("assist_satellite.kueche", kind="song", word="x", count=3, seconds=30,
                    message="x")
    # Bounds: at least 15 s, at most 20 repetitions.
    other = store.start("assist_satellite.kueche", kind="wake", word="Satori", count=99,
                        seconds=1, message="x")
    assert other.count == 20 and other.until - other.started == pytest.approx(15.0)
    again = TrainingStore(tmp_path)
    assert [s.state for s in again.sessions] == ["done", "done"]
    assert again.active_for(SATELLITE) is None


def test_the_stores_audio_stays_in_its_folder(tmp_path):
    store = TrainingStore(tmp_path)
    session = store.start(SATELLITE, kind="background", word=None, count=1, seconds=30,
                          message="x")
    name = store.store_audio(session.id, "open", b"\x01\x00" * 1600)
    assert store.audio_path(session.id, name) == tmp_path / session.id / name
    assert store.audio_path(session.id, "../sessions.json") is None
    assert store.audio_path("..", "sessions.json") is None
    assert store.audio_path(session.id, name.replace(".wav", ".txt")) is None
    store.stop()
    assert store.delete(session.id) and not (tmp_path / session.id).exists()
    assert store.get(session.id) is None


# --- a training, end to end ---------------------------------------------------------


def _training_proxy(tmp_path, *, fail: Exception | None = None, **kwargs):
    calls = []

    async def start_conversation(satellite_id, message):
        calls.append((satellite_id, message))
        if fail is not None:
            raise fail

    proxy = _proxy(tmp_path, **kwargs)
    proxy._start_conversation = start_conversation
    return proxy, calls


def _start(client, proxy, **kwargs):
    kwargs.setdefault("kind", "wake")
    kwargs.setdefault("word", "Satori")
    kwargs.setdefault("count", 3)
    return client.portal.call(partial(proxy.start_training, SATELLITE, **kwargs))


def _drive_open(client, audio):
    """The run the prompt opens: Home Assistant names the satellite's wake
    word, but there is no wake word audio."""
    events = []
    with client.websocket_connect("/run") as ws:
        ws.send_text(json.dumps(_run_start(None, "Satori")))
        for chunk in audio:
            ws.send_bytes(chunk)
        ws.send_text(json.dumps({"type": "audio-end"}))
        events.append(json.loads(ws.receive_text()))
        while events[-1]["type"] != "stt-vad-end":
            events.append(json.loads(ws.receive_text()))
    return events


def test_without_home_assistant_there_is_no_training(tmp_path):
    proxy = _proxy(tmp_path)
    assert proxy.can_train is False
    with pytest.raises(RuntimeError):
        asyncio.run(proxy.start_training(SATELLITE, kind="wake", word="Satori"))


def test_a_training_prompts_the_satellite_and_records_its_runs(tmp_path):
    proxy, calls = _training_proxy(tmp_path, tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        started = _start(client, proxy)
        _settle(client, proxy)
        assert calls == [(SATELLITE, prompt_for("wake", "Satori", 3))]
        assert started["state"] == "starting" and started["active"] is True
        # The prompt's run: a pause between two repetitions (1.2 s) does
        # not end it, as it would end a command.
        spoken = [_chunk(i) for i in range(10)] + [_silence()] * 12 + \
            [_chunk(i) for i in range(10)]
        opened = _drive_open(client, spoken + [_silence()] * 25)
        # Then the satellite hears its wake word, and another one.
        meant = _drive(client, phrase="Satori", audio=_said())
        other = _drive(client, phrase="Okay Nabu", audio=_said())
        _settle(client, proxy)

    assert _types(opened) == ["stt-vad-start", "stt-vad-end"]
    assert 5000 <= opened[-1]["timestamp"] <= 5600
    assert meant[-1]["type"] == other[-1]["type"] == "stt-vad-end"
    session = proxy.training.get(started["id"])
    assert session.state == "listening"
    rows = {(r["training_role"], r["wake_word"]): r for r in proxy.records}
    assert all(r["training"] == session.id for r in proxy.records)
    open_row = rows[("open", "Satori")]
    assert open_row["label"] is None and open_row["mode"] == "none"
    assert len(open_row["segments"]) == 2 and open_row["segments"][1][0] >= 2000
    assert rows[("detected", "Satori")]["label"] == "wake"
    assert rows[("detected", "Okay Nabu")]["label"] == "false"
    # Checked as always: the training records what the cascade made of it.
    assert rows[("detected", "Okay Nabu")]["verdict"] == "accepted"
    # Every run whole, in the session's folder, and noted in sessions.json.
    assert len(session.runs) == 3
    for run in session.runs:
        assert proxy.training.audio_path(session.id, run["audio"]) is not None
    with wave.open(str(proxy.training.audio_path(session.id, open_row["training_audio"]))) as w:
        assert w.getnframes() >= 5.0 * 16000
    saved = json.loads((tmp_path / "wake_runs" / "training" / "sessions.json").read_text("utf-8"))
    assert len(saved["sessions"][0]["runs"]) == 3
    # Trimming never cuts a training's recording.
    assert all(r["trim_speaker"] is None for r in proxy.records)


def test_a_stopped_training_no_longer_takes_runs(tmp_path):
    proxy, _ = _training_proxy(tmp_path)
    with TestClient(proxy.build_app()) as client:
        started = _start(client, proxy)
        _settle(client, proxy)
        [stopped] = proxy.stop_training(SATELLITE)
        _drive(client, phrase="Okay Nabu")
        _settle(client, proxy)
    assert stopped["id"] == started["id"] and stopped["state"] == "stopped"
    assert proxy.records[0]["training"] is None
    assert proxy.status(recent=0)["training"] == []


def test_another_satellite_is_not_in_training(tmp_path):
    proxy, _ = _training_proxy(tmp_path)
    with TestClient(proxy.build_app()) as client:
        client.portal.call(partial(proxy.start_training, "assist_satellite.kueche",
                                   kind="background"))
        _settle(client, proxy)
        _drive(client, phrase="Okay Nabu")
        _settle(client, proxy)
    assert proxy.records[0]["training"] is None


def test_a_prompt_home_assistant_refuses_ends_the_training(tmp_path):
    proxy, _ = _training_proxy(tmp_path, fail=RuntimeError("entity not found"))
    with TestClient(proxy.build_app()) as client:
        started = _start(client, proxy)
        _settle(client, proxy)
        _drive(client, phrase="Okay Nabu")
        _settle(client, proxy)
    session = proxy.training.get(started["id"])
    assert (session.state, session.error) == ("error", "entity not found")
    assert proxy.records[0]["training"] is None


def test_a_prompt_that_only_timed_out_after_runs_came_keeps_the_training(tmp_path):
    proxy, _ = _training_proxy(tmp_path)
    gate = {}

    async def slow(satellite_id, message):
        gate["event"] = asyncio.Event()
        await gate["event"].wait()
        raise TimeoutError("read timeout")

    proxy._start_conversation = slow
    with TestClient(proxy.build_app()) as client:
        started = _start(client, proxy)
        _drive(client, phrase="Satori", audio=_said())
        client.portal.call(lambda: _release(gate))
        _settle(client, proxy)
    session = proxy.training.get(started["id"])
    assert session.state == "listening" and session.error == "read timeout"
    assert session.active


async def _release(gate):
    while "event" not in gate:
        await asyncio.sleep(0.01)
    gate["event"].set()


# --- speech-to-text says nothing --------------------------------------------------------


def test_a_training_run_is_never_transcribed(tmp_path):
    recorded = []
    ctx = AppContext(
        settings=Settings(), db=open_db(tmp_path / "m.db"), embedder=None,
        vad=None, speakers=SimpleNamespace(list_speakers=lambda: []),
        unknown=None, ha=None,
        mqtt=SimpleNamespace(get_active_satellite=lambda: None,
                             get_active_satellite_area=lambda: None),
        recognition=SimpleNamespace(record=lambda **kw: recorded.append(kw) or 7),
    )
    ctx.stt_services.create("Main", "voxtral", {"api_key": "k"})
    run = RunRecord(training="20261208-120000", training_role="open")
    turn = WakeTurn(satellite_id=SATELLITE, wake_word="Satori", verdict="accepted",
                    started_at="2026-12-08T12:00:00", wake_word_audio_ms=None,
                    boundary_ms=None, wake_audio=b"", link="time", run=run)
    ctx.wake_proxy = SimpleNamespace(claim_turn=lambda **kw: turn)
    handler = MurdockHandler(SimpleNamespace(upstream_uri="tcp://unused:1"), ctx,
                             SimpleNamespace(), SimpleNamespace())
    sent = []

    async def write_event(event):
        sent.append(event)

    handler.write_event = write_event

    async def scenario():
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        for i in range(60):
            await handler.handle_event(AudioChunk(
                rate=16000, width=2, channels=1, audio=bytes([i + 1, 9]) * 1600).event())
        await handler.handle_event(AudioStop().event())

    asyncio.run(scenario())
    transcripts = [e for e in sent if e.type == "transcript"]
    assert [e.data["text"] for e in transcripts] == [""]
    [row] = recorded
    assert row["outcome"] == "training" and row["transcript"] == ""
    assert handler._upstream_client is None and not handler._early_probed


# --- the API --------------------------------------------------------------------------


def _api(proxy):
    app = FastAPI()
    app.state.context = SimpleNamespace(wake_proxy=proxy)
    app.include_router(wake_router)
    return TestClient(app)


def test_the_api_collects_a_wake_word(tmp_path):
    proxy = _proxy(tmp_path)
    with _api(proxy) as client:
        saved = client.put("/api/wake/cascade/arcadia",
                           json={"phrase": "Arcadia", "collect": True, "stages": []})
        assert saved.status_code == 200 and saved.json()["collect"] is True
        [word] = [w for w in client.get("/api/wake/cascade").json()["words"]
                  if w["id"] == "arcadia"]
    assert word["listed"] is True and word["checked"] is False


def test_the_api_starts_lists_stops_and_deletes_trainings(tmp_path):
    proxy, calls = _training_proxy(tmp_path)
    proxy.records.append({"satellite_id": SATELLITE})
    with _api(proxy) as client:
        started = client.post("/api/wake/training", json={
            "satellite_id": SATELLITE, "kind": "wake", "word": "Satori", "count": 2,
            "message": "Sag zweimal Satori."})
        assert started.status_code == 200
        session_id = started.json()["id"]
        assert client.post("/api/wake/training", json={
            "satellite_id": SATELLITE, "kind": "background"}).status_code == 409
        assert client.post("/api/wake/training", json={
            "satellite_id": "assist_satellite.kueche", "kind": "wake"}).status_code == 400
        status = client.get("/api/wake/training").json()
        assert status["available"] is True and status["satellites"] == [SATELLITE]
        assert status["sessions"][0]["id"] == session_id
        assert client.delete(f"/api/wake/training/{session_id}").status_code == 409

        name = proxy.training.store_audio(session_id, "open", b"\x01\x00" * 1600)
        audio = client.get(f"/api/wake/training/{session_id}/audio/{name}")
        assert audio.status_code == 200 and audio.headers["content-type"] == "audio/wav"
        assert client.get(f"/api/wake/training/{session_id}/audio/x.wav").status_code == 404

        stopped = client.delete("/api/wake/training", params={"satellite_id": SATELLITE})
        assert [s["id"] for s in stopped.json()["stopped"]] == [session_id]
        assert client.delete(f"/api/wake/training/{session_id}").status_code == 200
        assert client.get("/api/wake/training").json()["sessions"] == []
    deadline = time.time() + 2
    while not calls and time.time() < deadline:
        time.sleep(0.01)
    assert calls == [(SATELLITE, "Sag zweimal Satori.")]


def test_the_api_says_when_there_can_be_no_training(tmp_path):
    with _api(_proxy(tmp_path)) as client:
        assert client.get("/api/wake/training").json()["available"] is False
        refused = client.post("/api/wake/training",
                              json={"satellite_id": SATELLITE, "kind": "background"})
    assert refused.status_code == 409
