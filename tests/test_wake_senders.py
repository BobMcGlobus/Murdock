"""Wake words a satellite hands over itself, beside its run.

Home Assistant gets no wake word audio from a Kiosk Satellite tablet, so its
false alarms went unchecked and nothing of them was kept to train on.
"""

from __future__ import annotations

import asyncio
import json
import re
import socket
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from wyoming.audio import AudioChunk, AudioStart, AudioStop

from murdock.api.routes_wake import router as wake_router
from murdock.config import Settings
from murdock.core.context import AppContext
from murdock.core.db import open_db
from murdock.core.wake_review import WENT_AHEAD, doubt, to_judge
from wyoming_murdock.handler import MurdockHandler
from wyoming_murdock.wake_cascade import (
    ModelScore,
    OpenWakeWordModel,
    OwwFrontend,
    VsWakeWordModel,
    _fired_before_end,
)
from wyoming_murdock.wake_proxy import RunRecord, WakeProxy, WakeTurn, run_wake_proxy
from wyoming_murdock.wake_senders import (
    MAX_AUDIO_MS,
    MIN_WAKE_MS,
    WakeSenders,
    build_sender_app,
    run_wake_senders,
)

from test_wake_cascade import (
    _MANIFEST,
    A,
    I,
    O,
    R,
    S,
    T,
    _audio,
    _Classifier,
    _Emb,
    _logits,
    _Mel,
    _VsSession,
)
from test_wake_proxy import _BYTES_PER_MS, _Model, _Tools, _add_model, _silence, _spoken

TABLET = "assist_satellite.kueche"


class _Finder(_Model):
    """Goes off at a loud stretch and says where, as the real models do."""

    def score(self, samples, threshold=None, frames=None):
        self.windows.append(samples)
        blocks = np.abs(samples[: len(samples) // 1280 * 1280].astype(np.int32)).reshape(-1, 1280)
        values = np.where(blocks.mean(axis=1) > 6000, self.value, 0.0)
        thr = threshold if threshold is not None else 8.0
        return ModelScore(accepted=bool(values.max() >= thr), score=float(values.max()),
                          peak=float(values.max()), threshold=thr,
                          detail={"before_end_ms": _fired_before_end(values, thr)})


def _sound(level: int, ms: int) -> bytes:
    return np.full(ms * 16, level, dtype="<i2").tobytes()


def _proxy(tmp_path, model=None, *, tools=None, refuse=False):
    proxy = WakeProxy(data_dir=tmp_path, tools=tools)
    if model is not None:
        _add_model(proxy, model=model)
        proxy.set_cascade("Satori", {"phrase": "Satori", "stages": [
            {"kind": "model", "model": "satori-vsww-1", "role": "required"}]})
    proxy.senders.add(TABLET)
    proxy.senders.set_refuse(TABLET, refuse)
    return proxy


def _hear(proxy, audio=None, wake_ms=4000, phrase="Satori", before=None, after=None):
    """Hand a wake word over, a run of the same satellite started ``before``
    or ``after`` it. Returns the stored row."""
    async def scenario():
        if before is not None:
            proxy._remember(before)
        proxy.hear(TABLET, phrase, audio if audio is not None else _sound(3000, 4300), wake_ms)
        if after is not None:
            after.started = time.monotonic()
            proxy._remember(after)
        await proxy.wait_idle()

    asyncio.run(scenario())
    return proxy.history()[-1]


# --- keys and the port ---------------------------------------------------------


def test_a_key_names_its_satellite_and_only_its_hash_is_kept(tmp_path):
    path = tmp_path / "senders.json"
    senders = WakeSenders(path)
    key = senders.add(TABLET)
    assert key not in path.read_text(encoding="utf-8")
    again = WakeSenders(path)
    assert again.whose(key) == TABLET and again.whose("guess") is None and again.whose("") is None
    # A new key replaces the old one, and what was set stays.
    again.set_refuse(TABLET, True)
    new = again.add(TABLET)
    assert again.whose(key) is None and again.whose(new) == TABLET and again.refuses(TABLET)
    assert again.remove(TABLET) and again.whose(new) is None and not again.refuses(TABLET)
    assert not again.remove(TABLET) and not again.set_refuse(TABLET, True)


def test_a_damaged_file_lets_nobody_in(tmp_path):
    path = tmp_path / "senders.json"
    path.write_text("[1, 2", encoding="utf-8")
    assert WakeSenders(path).listing() == []


def test_only_a_known_key_gets_anything_from_the_port(tmp_path):
    proxy = _proxy(tmp_path)
    key = proxy.senders.add(TABLET)
    heard = []
    proxy.hear = lambda *args: heard.append(args)
    audio = _sound(3000, 1000)
    with TestClient(build_sender_app(proxy)) as client:
        good = {"Authorization": f"Bearer {key}"}
        url = "/wake-word?phrase=Hey%20J%C3%BCrgen&wake_ms=700"
        for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": key}):
            assert client.get("/wake-word", headers=headers).status_code == 401
            assert client.post(url, headers=headers, content=audio).status_code == 401
        assert heard == []
        assert client.get("/wake-word", headers=good).json() == {"satellite_id": TABLET}
        assert client.post(url, headers=good, content=audio + b"\x01").status_code == 202
        assert heard == [(TABLET, "Hey Jürgen", audio, 700)]
        # What cannot be a wake word is turned away.
        assert client.post(url, headers=good, content=audio[:100]).status_code == 400
        assert client.post("/wake-word?phrase=x&wake_ms=10", headers=good,
                           content=audio).status_code == 422
        too_much = b"\x00" * (MAX_AUDIO_MS * _BYTES_PER_MS + 2)
        assert client.post(url, headers=good, content=too_much).status_code == 413
        assert client.get("/info").status_code == 404
        assert len(heard) == 1


@pytest.mark.parametrize("serve", [run_wake_senders, run_wake_proxy])
def test_a_port_in_use_leaves_the_rest_of_murdock_running(tmp_path, serve):
    """uvicorn exits the process then; both ports are extras."""
    async def scenario(port):
        task = asyncio.create_task(serve(_proxy(tmp_path), "127.0.0.1", port))
        await asyncio.wait_for(task, 10)
        return "still here"

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        assert asyncio.run(scenario(taken.getsockname()[1])) == "still here"


# --- finding the wake word ------------------------------------------------------


def test_a_model_says_when_it_went_off():
    values = np.zeros(40)
    values[10:18] = 9.0
    assert _fired_before_end(values, 8.0) == 29 * 80
    values[14] = 7.0                 # a dip is still the same wake word
    assert _fired_before_end(values, 8.0) == 29 * 80
    values[30:33] = 9.0              # said twice: the last time counts
    assert _fired_before_end(values, 8.0) == 9 * 80
    assert _fired_before_end(values, 10.0) is None
    assert _fired_before_end(np.full(5, -np.inf), 8.0) is None


def test_both_kinds_of_model_say_so():
    vsww = VsWakeWordModel(_MANIFEST, _VsSession(_logits([S, A, T, O, R, I], conf=9.0)))
    assert vsww.score(_audio()).detail == {"windows": 19, "before_end_ms": 18 * 80}
    oww = OpenWakeWordModel(_Classifier([0.2, 0.97, 0.4] + [0.1] * 20), OwwFrontend(_Mel(), _Emb()))
    assert oww.score(_audio(), threshold=0.95).detail == {"windows": 11, "before_end_ms": 9 * 80}


def test_a_late_report_is_put_where_the_model_went_off(tmp_path):
    """The tablet said so 1.5 s after the wake word: the screen was off."""
    model = _Finder()
    proxy = _proxy(tmp_path, model)
    audio = _sound(300, 2000) + _sound(9000, 480) + _sound(300, 1820)
    row = _hear(proxy, audio, wake_ms=4000)
    # The model got to see all of it, not just what is usual before a report.
    assert len(model.windows[0]) == len(audio) // 2
    assert row["verdict"] == "accepted" and row["sent"] and not row["would_refuse"]
    assert 1900 <= row["wake_word_audio_ms"] <= 2000
    with wave.open(str(proxy.runs_dir / row["clip"])) as w:
        stored = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    loud = np.flatnonzero(np.abs(stored) > 6000) / 16
    # The mark is at the wake word, with the sound before it in the clip.
    assert loud[0] - 160 <= row["wake_word_audio_ms"] <= loud[-1]
    assert loud[0] > 1500


def test_a_wake_word_no_model_hears_is_kept_whole(tmp_path):
    proxy = _proxy(tmp_path, _Finder())
    row = _hear(proxy, _sound(3000, 4300), wake_ms=4000)
    assert row["wake_word_audio_ms"] == 4000
    with wave.open(str(proxy.runs_dir / row["clip"])) as w:
        assert w.getnframes() == 4300 * 16


# --- the verdict, and what follows ----------------------------------------------


def _run_of(satellite_id=TABLET, **fields):
    return RunRecord(satellite_id=satellite_id, **fields)


def _turn(run):
    return WakeTurn(satellite_id=run.satellite_id, wake_word=None, verdict=None,
                    started_at=run.started_at, wake_word_audio_ms=None, boundary_ms=None,
                    wake_audio=b"", link="time", run=run)


def test_a_refusal_is_only_noted_until_it_is_switched_on(tmp_path):
    proxy = _proxy(tmp_path, _Finder())
    run = _run_of()
    row = _hear(proxy, before=run)
    assert row["verdict"] == "accepted" and row["would_refuse"]
    assert row["stages"][0]["verdict"] == "rejected" and row["reason"]
    assert run.heard is not None and not _turn(run).refused
    # A person should hear it: most likely a false alarm that was answered.
    assert doubt(row) == WENT_AHEAD


def test_a_refused_wake_word_drops_the_command_of_its_run(tmp_path):
    proxy = _proxy(tmp_path, _Finder(), refuse=True)
    run = _run_of()
    row = _hear(proxy, before=run)
    assert row["verdict"] == "rejected" and not row["would_refuse"]
    assert _turn(run).refused


def test_a_real_wake_word_goes_through(tmp_path):
    proxy = _proxy(tmp_path, _Finder(), refuse=True)
    run = _run_of()
    row = _hear(proxy, _sound(300, 3000) + _sound(9000, 480) + _sound(300, 820), before=run)
    assert row["verdict"] == "accepted" and not _turn(run).refused


def test_a_command_is_never_held_up_for_a_verdict():
    run = _run_of()
    assert not _turn(run).refused                       # nothing was sent
    run.heard = RunRecord(satellite_id=TABLET, sent=True)
    assert not _turn(run).refused                       # still being checked


def test_the_run_may_come_after_its_wake_word(tmp_path):
    proxy = _proxy(tmp_path, _Finder(), refuse=True)
    run = _run_of()
    _hear(proxy, after=run)
    assert _turn(run).refused


def test_a_wake_word_belongs_to_its_own_satellite_and_moment(tmp_path):
    proxy = _proxy(tmp_path, _Finder(), refuse=True)
    other = _run_of("assist_satellite.bad")
    old = _run_of(started=time.monotonic() - 10)
    with_its_own = _run_of(wake_word_phrase="Satori", wake_word_audio_ms=1500)
    for run in (other, old, with_its_own):
        proxy._recent.clear()
        proxy._ahead.clear()
        _hear(proxy, before=run)
        assert run.heard is None
    # One that waited too long for its run is not given to the next.
    proxy._ahead[TABLET] = RunRecord(satellite_id=TABLET, started=time.monotonic() - 10)
    late = _run_of()
    proxy._remember(late)
    assert late.heard is None


def test_silence_and_unknown_words_are_no_reason_to_refuse(tmp_path):
    proxy = _proxy(tmp_path, _Finder(), refuse=True)
    row = _hear(proxy, _silence(4300))
    assert row["verdict"] == "accepted" and row["mode"] == "unverified"
    row = _hear(proxy, phrase="Computer")
    assert row["verdict"] == "accepted" and row["mode"] == "collect" and row["clip"]


def test_it_teaches_no_voiceprint(tmp_path):
    """Whose wake word it was shows in the command, which is not in it."""
    tools = _Tools()
    proxy = _proxy(tmp_path, _Finder(), tools=tools)
    row = _hear(proxy, _sound(300, 3000) + _sound(9000, 480) + _sound(300, 820))
    assert tools.wake_clips and not tools.commands and row["learnt"] is None


# --- through Home Assistant's run ---------------------------------------------------


def test_the_review_shows_what_was_said_after_it(tmp_path):
    """Beside a real run, which Home Assistant opens without a wake word."""
    proxy = _proxy(tmp_path, _Finder())
    with TestClient(proxy.build_app()) as client:
        with client.websocket_connect("/run") as ws:
            ws.send_text(json.dumps({"type": "run-start", "satellite_id": TABLET,
                                     "silence_seconds": 0.7}))
            for chunk in _spoken(5):
                ws.send_bytes(chunk)
            deadline = time.monotonic() + 5
            while not proxy._recent and time.monotonic() < deadline:
                time.sleep(0.01)
            client.portal.call(proxy.hear, TABLET, "Satori", _sound(3000, 4300), 4000)
            while not proxy.history() and time.monotonic() < deadline:
                time.sleep(0.01)
            ws.send_text(json.dumps({"type": "audio-end"}))
        client.portal.call(proxy.wait_idle)
    sent, run = proxy.history()
    assert sent["sent"] and run["heard_clip"] == sent["clip"] and run["clip"] is None

    at = time.time()
    [asked] = to_judge(proxy.history(), {sent["clip"]}, 5, lambda since: [
        {"satellite_id": TABLET, "created_at": at + 2, "transcript": "Licht an"}])
    assert asked["doubt"] == WENT_AHEAD and asked["accepted"]
    assert asked["command"]["transcript"] == "Licht an"


def test_a_label_keeps_it_for_training(tmp_path):
    proxy = _proxy(tmp_path, _Finder())
    row = _hear(proxy)
    proxy._relabel("false", lambda r: r.get("clip") == row["clip"])
    assert proxy.dataset.summary()["words"] == [{"wake_word": "satori", "wake": 0, "false": 1}]


# --- the web API ------------------------------------------------------------------


def test_the_page_gives_out_keys_and_takes_them_back(tmp_path):
    proxy = _proxy(tmp_path, _Finder())
    proxy.senders.remove(TABLET)
    _hear(proxy)
    # One whose wake words come through Home Assistant needs no key.
    proxy._append_jsonl({"at": "2026-12-26T05:00:00", "satellite_id": "assist_satellite.bad",
                         "wake_word": "Satori", "wake_word_audio_ms": 1500})
    app = FastAPI()
    app.include_router(wake_router)
    app.state.context = SimpleNamespace(
        wake_proxy=proxy, settings=SimpleNamespace(wake_sender_port=10901))
    with TestClient(app) as client:
        before = client.get("/api/wake/senders").json()
        assert before == {"senders": [], "satellites": [TABLET], "port": 10901}
        assert client.post("/api/wake/senders", json={"satellite_id": "x"}).status_code == 422
        key = client.post("/api/wake/senders", json={"satellite_id": TABLET}).json()["key"]
        assert proxy.senders.whose(key) == TABLET
        after = client.get("/api/wake/senders").json()
        assert after["satellites"] == [] and "key" not in after["senders"][0]
        assert after["senders"][0]["last_word"] == "Satori"
        assert abs(after["senders"][0]["last_at"] - time.time()) < 60
        url = f"/api/wake/senders/{TABLET}"
        assert client.patch(url, json={"refuse": True}).json()["refuse"]
        assert proxy.senders.refuses(TABLET)
        assert client.delete(url).status_code == 200
        assert client.delete(url).status_code == 404
        assert client.patch(url, json={"refuse": True}).status_code == 404
        assert proxy.senders.whose(key) is None


# --- the command ------------------------------------------------------------------


@pytest.mark.parametrize("verdict, outcome", [("rejected", "false-wake"), (None, None)])
def test_a_refused_wake_words_command_is_never_transcribed(tmp_path, verdict, outcome):
    recorded, sent = [], []
    ctx = AppContext(
        settings=Settings(), db=open_db(tmp_path / "m.db"), embedder=None,
        vad=None, speakers=SimpleNamespace(list_speakers=lambda: []),
        unknown=None, ha=None,
        mqtt=SimpleNamespace(get_active_satellite=lambda: None,
                             get_active_satellite_area=lambda: None),
        recognition=SimpleNamespace(record=lambda **kw: recorded.append(kw) or 7),
    )
    ctx.stt_services.create("Main", "voxtral", {"api_key": "k"})
    run = _run_of(heard=RunRecord(satellite_id=TABLET, sent=True, final_verdict=verdict))
    ctx.wake_proxy = SimpleNamespace(claim_turn=lambda **kw: _turn(run))
    handler = MurdockHandler(SimpleNamespace(upstream_uri="tcp://unused:1"), ctx,
                             SimpleNamespace(), SimpleNamespace())
    asked = []

    async def write_event(event):
        sent.append(event)

    async def transcribe(*args, **kwargs):
        asked.append(args)
        raise RuntimeError("speech-to-text was asked")

    handler.write_event = write_event
    handler._nothing_said = transcribe     # the next step for a command

    async def scenario():
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        for i in range(20):
            await handler.handle_event(AudioChunk(
                rate=16000, width=2, channels=1, audio=bytes([i + 1, 9]) * 1600).event())
        try:
            await handler.handle_event(AudioStop().event())
        except RuntimeError:
            pass

    asyncio.run(scenario())
    if outcome is None:
        assert asked and not any(r["outcome"] == "false-wake" for r in recorded)
        return
    assert not asked and [r["outcome"] for r in recorded] == [outcome]
    assert [e.data["text"] for e in sent if e.type == "transcript"] == [""]


# --- the plugin on the tablet -----------------------------------------------------


def test_the_plugin_and_murdock_agree():
    """It is built and installed on its own, so nothing else would tell."""
    root = Path(__file__).parents[1] / "kiosk_plugin"
    source = root / "src/io/github/bobmcglobus/murdock"
    plugin = (source / "WakeWordPlugin.java").read_text(encoding="utf-8")
    client = (source / "MurdockClient.java").read_text(encoding="utf-8")

    def number(name, text):
        return int(re.search(rf"int {name} = (\d+);", text).group(1))

    assert number("PORT", client) == Settings(_env_file=None).wake_sender_port
    assert '"/wake-word"' in client and "&wake_ms=" in client
    assert number("MIN_WAKE_MS", plugin) == MIN_WAKE_MS
    before, after = number("BEFORE_MS", plugin), number("AFTER_MS", plugin)
    assert before + after <= MAX_AUDIO_MS
    route = next(r for r in build_sender_app(SimpleNamespace()).routes
                 if getattr(r, "methods", None) == {"POST"})
    [phrase] = [p for p in route.dependant.query_params if p.name == "phrase"]
    assert any(getattr(m, "max_length", None) == number("MAX_PHRASE", plugin)
               for m in phrase.field_info.metadata)

    manifest = json.loads((root / "kiosk-satellite-plugin.json").read_text(encoding="utf-8"))
    assert manifest["capabilities"] == ["microphone", "host.read"]
    assert (source / (manifest["entryClass"].rsplit(".", 1)[1] + ".java")).exists()
    assert [(s["key"], s["type"], s["default"]) for s in manifest["settings"]] == [
        ("address", "string", ""), ("key", "secret", "")]
    for s in manifest["settings"]:
        assert f'settings.get("{s["key"]}")' in plugin
