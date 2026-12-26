"""The wake word proxy: cascades, the endpointer, labels and replay."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from murdock.api.routes_wake import router as wake_router
from wyoming_murdock import wake_proxy as mod
from wyoming_murdock.wake_cascade import ModelScore
from wyoming_murdock.wake_proxy import (
    DE,
    EN,
    SpeakerTools,
    SpeakerView,
    Upstream,
    WakePrints,
    WakeProxy,
    _normalize,
)

_BYTES_PER_MS = 32
JONAS, SARAH = 3, 4
EN_URL, DE_URL = "http://en:10900", "http://de:10900"


class _App:
    """A scripted Voice Support app, asked as a verifier: what it knows,
    its verdicts in order (one per run it judges), and how many
    connections it refuses before taking one."""

    def __init__(self, *verdicts, knows=("okay_nabu",), refuse=0):
        self.verdicts = [v if isinstance(v, tuple) else (v, None) for v in verdicts]
        self.knows = set(knows)
        self.refuse = refuse
        self.connections: list[_FakeApp] = []

    def next_verdict(self):
        return self.verdicts.pop(0) if self.verdicts else ("accepted", None)

    @property
    def judged(self) -> list["_FakeApp"]:
        return [c for c in self.connections if c.judging]


class _FakeApp(Upstream):
    """One connection to a scripted app, behaving like the real one: a run
    with a wake word it knows is judged once the wake word audio is here
    (a refusal ends it). Its endpointing is not Murdock's concern: it says
    nothing more."""

    def __init__(self, app: _App):
        self.app = app
        self.received_text: list[dict] = []
        self.received_audio = bytearray()
        self.closed = False
        self.judging = False
        self._out: asyncio.Queue = asyncio.Queue()
        self._wake_ms = 0
        self._answered = False
        self._verdict = None

    async def send(self, message):
        if isinstance(message, str):
            event = json.loads(message)
            self.received_text.append(event)
            if event["type"] == "run-start":
                phrase = event.get("wake_word_phrase")
                self._wake_ms = event.get("wake_word_audio_ms") or 0
                self.judging = bool(phrase) and _normalize(phrase) in self.app.knows
                if self.judging:
                    self._verdict = self.app.next_verdict()
            elif event["type"] == "audio-end":
                await self._out.put(None)
            return
        self.received_audio += message
        if not self._answered and len(self.received_audio) >= self._wake_ms * _BYTES_PER_MS:
            self._answered = True
            if self.judging and self._verdict[0] == "rejected":
                await self._out.put(json.dumps({
                    "type": "wake-word-rejected",
                    "wake_word_output": {"wake_word_phrase": "okay nabu",
                                         "reason": self._verdict[1]},
                }))
                await self._out.put(None)
                return
            if self.judging:
                await self._out.put(json.dumps({
                    "type": "wake-word-end",
                    "wake_word_output": {"wake_word_phrase": "okay nabu",
                                         "wake_word_audio_ms": self._wake_ms + 40},
                }))

    async def __aiter__(self):
        while True:
            message = await self._out.get()
            if message is None:
                return
            yield message

    async def close(self):
        self.closed = True


class _Tools(SpeakerTools):
    def __init__(self, wake_vec=(1.0, 0.0, 0.0), command: SpeakerView | None = None):
        self.wake_vec = np.asarray(wake_vec, dtype=np.float32)
        self.command = command or SpeakerView(error="nobody enrolled")
        self.wake_clips: list[bytes] = []
        self.commands: list[bytes] = []

    async def embed_wake(self, clip):
        self.wake_clips.append(clip)
        return self.wake_vec

    async def verify_command(self, audio):
        self.commands.append(audio)
        return self.command

    def speakers(self):
        return {JONAS: "Jonas", SARAH: "Sarah"}


class _Model:
    """A stand-in for a loaded wake word model."""

    def __init__(self, accepted=True, score=9.0, delay=0.0):
        self.accepted, self.value, self.delay = accepted, score, delay
        self.windows: list[np.ndarray] = []

    def score(self, samples, threshold=None, frames=None):
        if self.delay:
            time.sleep(self.delay)
        self.windows.append(samples)
        thr = threshold if threshold is not None else 8.0
        return ModelScore(accepted=self.accepted if threshold is None else self.value >= thr,
                          score=self.value, peak=self.value, threshold=thr, frames=2)


def _detector():
    """A stand-in for Silero: a loud chunk is speech."""
    def detect(chunk: bytes):
        samples = np.frombuffer(chunk, dtype="<i2").astype(np.int32)
        return 1.0 if np.abs(samples).mean() > 500 else 0.0
    return detect, 1024


def _proxy(tmp_path, en: _App | None = None, de: _App | None = None, tools=None, *,
           authority=None, endpoint=True):
    """A proxy with scripted verifiers (an English one always), both
    reachable, endpointing with a loudness detector."""
    en = en or _App()
    apps = {"ws://en:10900/run": en}
    if de is not None:
        apps["ws://de:10900/run"] = de

    async def connect(url):
        app = apps.get(url)
        if app is None or app.refuse:
            if app is not None:
                app.refuse -= 1
            raise OSError("refused")
        conn = _FakeApp(app)
        app.connections.append(conn)
        return conn

    async def info(url):
        return {"name": "Voice Support", "version": "0.2.1", "api_version": 1,
                "wake_words": [{"id": w, "phrase": w.replace("_", " ")} for w in en.knows]}

    proxy = WakeProxy(EN_URL, secondary_url=DE_URL if de is not None else None,
                      data_dir=tmp_path, tools=tools, connect=connect, fetch_info=info,
                      detector_factory=_detector if endpoint else None)
    proxy.verifies[EN] = set(en.knows)
    proxy._reachable_at[EN] = time.time()
    if de is not None:
        proxy.verifies[DE] = set(de.knows)
        proxy._reachable_at[DE] = time.time()
    if authority:
        proxy.prints.update_settings(authority=authority)
    return proxy


def _add_model(proxy, model_id="satori-vsww-1", model=None, word="satori"):
    model = model or _Model()
    proxy.models.meta[model_id] = {"id": model_id, "kind": "vsww", "wake_word": word,
                                   "name": model_id}
    proxy.models.loaded[model_id] = model
    return model


def _run_start(wake_ms: int | None = 1500, phrase="Okay Nabu") -> dict:
    start = {"type": "run-start", "satellite_id": "assist_satellite.wohnzimmer",
             "silence_seconds": 0.7}
    if phrase:
        start.update(wake_word_phrase=phrase, wake_word_audio_ms=wake_ms)
    return start


def _chunk(value: int, ms: int = 100) -> bytes:
    # Loud enough not to count as a satellite sending silence.
    return bytes([value & 0xFF, 0x10]) * (ms * 16)


def _silence(ms: int = 100) -> bytes:
    return b"\x00\x00" * (ms * 16)


def _audio(n: int = 30) -> bytes:
    return b"".join(_chunk(i) for i in range(n))


def _spoken(n: int = 30) -> list[bytes]:
    """The wake word and a command, ``n`` × 100 ms of sound, then 1.2 s of
    silence: enough for the command to end (the 0.7 s Home Assistant asks
    for, +0.3 s)."""
    return [_chunk(i) for i in range(n)] + [_silence()] * 12


def _drive(client, *, wake_ms=1500, chunks=30, phrase="Okay Nabu", audio=None,
           until_end=True):
    """Act as Home Assistant: start, stream, read the answers to the end."""
    events = []
    with client.websocket_connect("/run") as ws:
        ws.send_text(json.dumps(_run_start(wake_ms, phrase)))
        for chunk in (audio if audio is not None else _spoken(chunks)):
            ws.send_bytes(chunk)
        events.append(json.loads(ws.receive_text()))
        if events[-1]["type"] != "wake-word-rejected":
            ws.send_text(json.dumps({"type": "audio-end"}))
            while until_end and events[-1]["type"] != "stt-vad-end":
                events.append(json.loads(ws.receive_text()))
    return events


def _settle(client, proxy):
    client.portal.call(proxy.wait_idle)


def _types(events):
    return [e["type"] for e in events]


# --- /info -------------------------------------------------------------------


def test_info_lists_the_wake_words_murdock_checks(tmp_path):
    proxy = _proxy(tmp_path)
    with TestClient(proxy.build_app()) as client:
        info = client.get("/info").json()
    assert info["api_version"] == 1 and info["name"] == "Murdock"
    assert info["wake_words"] == [{"id": "okay_nabu", "phrase": "okay nabu"}]


def test_a_wake_word_with_a_model_is_listed_and_one_without_a_usable_stage_is_not(tmp_path):
    proxy = _proxy(tmp_path)
    _add_model(proxy)
    proxy.set_cascade("Satori", {"phrase": "Satori", "stages": [
        {"kind": "model", "model": "satori-vsww-1", "role": "required"}]})
    proxy.models.meta["luna-oww-1"] = {"id": "luna-oww-1", "kind": "oww"}
    proxy.set_cascade("hey_luna", {"stages": [
        {"kind": "model", "model": "luna-oww-1", "role": "required"},
        {"kind": "voice", "role": "required"}]})
    with TestClient(proxy.build_app()) as client:
        words = client.get("/info").json()["wake_words"]
    assert {"id": "satori", "phrase": "Satori"} in words
    assert not any(w["id"] == "hey_luna" for w in words)   # model not loaded


def test_info_needs_no_other_app(tmp_path):
    """Murdock is the app: /info answers with nothing else running."""
    proxy = WakeProxy(data_dir=tmp_path)
    with TestClient(proxy.build_app()) as client:
        info = client.get("/info").json()
    assert info["name"] == "Murdock" and info["api_version"] == 1
    assert info["max_run_ms"] == 30_000 and info["wake_words"] == []


def test_a_verifier_counts_only_while_it_answers(tmp_path, monkeypatch):
    state = {"up": True}

    async def info(url):
        if not state["up"]:
            raise OSError("refused")
        return {"name": "Voice Support", "version": "0.2.1", "api_version": 1,
                "wake_words": [{"id": "okay_nabu"}]}

    proxy = WakeProxy(EN_URL, data_dir=tmp_path, fetch_info=info)
    assert proxy.listed_wake_words() == []           # not asked yet
    asyncio.run(proxy.refresh_remote_info())
    assert proxy.reachable(EN)
    assert proxy.listed_wake_words() == [{"id": "okay_nabu", "phrase": "okay nabu"}]
    # A restart while it is up: the stored answer stands until the first refresh.
    again = WakeProxy(EN_URL, data_dir=tmp_path, fetch_info=info)
    assert again.reachable(EN) and again.listed_wake_words()
    # Gone: left out at once, and no longer listed.
    state["up"] = False
    asyncio.run(again.refresh_remote_info())
    assert not again.reachable(EN) and again.listed_wake_words() == []
    assert again.config_for("okay_nabu") is None
    # A stored answer too old does not count after a restart either.
    monkeypatch.setattr(mod, "_REMOTE_STALE_SECONDS", 0)
    assert not WakeProxy(EN_URL, data_dir=tmp_path, fetch_info=info).reachable(EN)


def test_the_stored_info_of_older_versions_is_read(tmp_path):
    runs = tmp_path / "wake_runs"
    runs.mkdir()
    (runs / "info.json").write_text(json.dumps({
        "info": {"wake_words": [{"id": "okay_nabu"}]}, "at": time.time()}))
    proxy = WakeProxy(EN_URL, data_dir=tmp_path)
    assert proxy.reachable(EN) and proxy.verifies[EN] == {"okay_nabu"}


# --- Murdock's endpointer and one verifier -------------------------------------------


def test_an_accepted_wake_word_reaches_home_assistant_with_the_commands_end(tmp_path):
    en = _App("accepted")
    tools = _Tools()
    proxy = _proxy(tmp_path, en=en, tools=tools)
    with TestClient(proxy.build_app()) as client:
        events = _drive(client)
        _settle(client, proxy)
    assert _types(events) == ["wake-word-end", "stt-vad-start", "stt-vad-end"]
    # The verifier's boundary is the one Home Assistant gets.
    assert events[0]["wake_word_output"]["wake_word_audio_ms"] == 1540
    # Murdock endpoints from the satellite's split (1500 ms): speech after
    # 0.2 s settling and 0.2 s of speech, the end after 1.0 s of silence
    # following the sound that stopped at 3000 ms. 32 ms chunks.
    assert events[1] == {"type": "stt-vad-start", "timestamp": 1916}
    assert events[2] == {"type": "stt-vad-end", "timestamp": 4028}
    # The wake word is judged on a connection of its own, with the phrase,
    # and the verifier is asked nothing else.
    [judge] = en.judged
    assert judge.received_text[0] == _run_start()
    assert len(en.connections) == 1
    [clip] = tools.wake_clips
    assert len(clip) == 1500 * _BYTES_PER_MS
    [row] = proxy.records
    assert row["verdict"] == "accepted" and row["en"] == "accepted" and row["de"] is None
    assert row["mode"] == "cascade" and row["authority"] == "remote:en"
    assert row["vad_end_ms"] == 4028 and row["endpoint"] == "silence"
    assert row["boundary_ms"] == 1540
    assert [s["id"] for s in row["stages"]] == ["remote:en", "voice"]


def test_without_a_detector_home_assistant_endpoints_itself(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools(), endpoint=False)
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, until_end=False)
        _settle(client, proxy)
    assert _types(events) == ["wake-word-end"]
    [row] = proxy.records
    assert row["endpoint"] == "no detector" and row["vad_end_ms"] is None


def test_no_endpointing_when_home_assistant_asks_for_none(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        with client.websocket_connect("/run") as ws:
            ws.send_text(json.dumps({**_run_start(), "silence_seconds": None}))
            for chunk in _spoken():
                ws.send_bytes(chunk)
            assert json.loads(ws.receive_text())["type"] == "wake-word-end"
            ws.send_text(json.dumps({"type": "audio-end"}))
        _settle(client, proxy)
    assert proxy.records[0]["endpoint"] == "not asked"


def test_a_run_longer_than_it_holds_ends_there(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "_MAX_RUN_MS", 2000)
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, audio=[_chunk(i) for i in range(30)])
        _settle(client, proxy)
    assert events[-1] == {"type": "stt-vad-end", "timestamp": 2000}
    assert proxy.records[0]["endpoint"] == "max_run_ms"


def test_without_any_other_app_a_model_checks_and_murdock_endpoints(tmp_path):
    proxy = WakeProxy(data_dir=tmp_path, tools=_Tools(), detector_factory=_detector)
    _add_model(proxy)
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "required"})
    with TestClient(proxy.build_app()) as client:
        assert client.get("/info").json()["wake_words"] == [{"id": "satori", "phrase": "Satori"}]
        events = _drive(client, phrase="Satori")
        _settle(client, proxy)
    assert _types(events) == ["wake-word-end", "stt-vad-start", "stt-vad-end"]
    assert proxy.records[0]["authority"] == "model:satori-vsww-1"


def test_an_unreachable_verifier_is_not_asked(tmp_path):
    en = _App("rejected")
    proxy = _proxy(tmp_path, en=en, tools=_Tools())
    proxy._reachable_at.clear()
    with TestClient(proxy.build_app()) as client:
        assert client.get("/info").json()["wake_words"] == []
        events = _drive(client)
        _settle(client, proxy)
    # Not listed, so not checked: only endpointed, and the app never asked.
    assert _types(events) == ["stt-vad-start", "stt-vad-end"]
    assert en.connections == [] and proxy.records[0]["mode"] == "none"


def test_a_run_without_a_wake_word_is_only_endpointed(tmp_path):
    tools = _Tools()
    en = _App()
    proxy = _proxy(tmp_path, en=en, tools=tools)
    with TestClient(proxy.build_app()) as client:
        with client.websocket_connect("/run") as ws:
            ws.send_text(json.dumps(_run_start(phrase=None)))
            for chunk in _spoken(5):
                ws.send_bytes(chunk)
            ws.send_text(json.dumps({"type": "audio-end"}))
            events = [json.loads(ws.receive_text())]
            while events[-1]["type"] != "stt-vad-end":
                events.append(json.loads(ws.receive_text()))
        _settle(client, proxy)
    assert _types(events) == ["stt-vad-start", "stt-vad-end"]
    assert en.judged == [] and tools.wake_clips == []
    assert proxy.records[0]["clip"] is None and proxy.records[0]["mode"] == "none"


# --- two verifiers -----------------------------------------------------------------


def test_with_english_authority_german_is_only_heard_in_the_log(tmp_path):
    en = _App("accepted")
    de = _App(("rejected", "confusable: 'na du'"))
    proxy = _proxy(tmp_path, en=en, de=de, tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        events = _drive(client)
        _settle(client, proxy)
    assert _types(events) == ["wake-word-end", "stt-vad-start", "stt-vad-end"]
    [judge] = de.judged
    assert judge.received_text[0] == _run_start()
    assert bytes(judge.received_audio).startswith(_audio()[:1500 * _BYTES_PER_MS])
    [row] = proxy.records
    assert (row["en"], row["de"], row["de_reason"]) == ("accepted", "rejected",
                                                        "confusable: 'na du'")
    assert row["verdict"] == "accepted" and row["authority"] == "remote:en"


def test_with_german_authority_home_assistant_hears_the_german_verdict(tmp_path):
    """English refuses the German "Nabu" as "namu"; German accepts it."""
    en = _App(("rejected", "confusable: 'namu'"))
    de = _App("accepted")
    proxy = _proxy(tmp_path, en=en, de=de, tools=_Tools(), authority=DE)
    with TestClient(proxy.build_app()) as client:
        events = _drive(client)
        _settle(client, proxy)
    assert events[0]["type"] == "wake-word-end"
    # The run went on to the end even though English judged it lost.
    assert events[-1] == {"type": "stt-vad-end", "timestamp": 4028}
    [row] = proxy.records
    assert row["authority"] == "remote:de" and row["verdict"] == "accepted"
    assert row["en"] == "rejected" and row["vad_end_ms"] == 4028


def test_german_authority_refuses_what_german_refuses(tmp_path):
    en = _App("accepted")
    de = _App(("rejected", "confusable: 'na du'"))
    proxy = _proxy(tmp_path, en=en, de=de, tools=_Tools(), authority=DE)
    with TestClient(proxy.build_app()) as client:
        events = _drive(client)
        _settle(client, proxy)
    assert events == [{"type": "wake-word-rejected",
                       "wake_word_output": {"wake_word_phrase": "Okay Nabu",
                                            "reason": "confusable: 'na du'"}}]
    [row] = proxy.records
    assert row["verdict"] == "rejected" and row["reason"] == "confusable: 'na du'"


def test_a_long_command_outlives_the_other_verifiers_refusal(tmp_path):
    en = _App("accepted")
    de = _App(("rejected", "last"))
    proxy = _proxy(tmp_path, en=en, de=de, tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, chunks=90)
        _settle(client, proxy)
    # Sound until 9000 ms, then a second of silence.
    assert events[-1]["type"] == "stt-vad-end" and 10_000 <= events[-1]["timestamp"] < 10_100
    assert proxy.records[0]["endpoint"] == "silence"


def test_a_wake_word_german_does_not_verify_goes_by_english(tmp_path):
    de = _App(("rejected", "x"), knows=())
    proxy = _proxy(tmp_path, en=_App("accepted"), de=de, tools=_Tools(), authority=DE)
    with TestClient(proxy.build_app()) as client:
        events = _drive(client)
        _settle(client, proxy)
    assert events[0]["type"] == "wake-word-end"
    assert proxy.records[0]["authority"] == "remote:en"
    assert de.connections == []


def test_without_the_german_verifier_english_stands_in(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), de=_App(refuse=99), tools=_Tools(),
                   authority=DE)
    with TestClient(proxy.build_app()) as client:
        events = _drive(client)
        _settle(client, proxy)
    assert events[0]["type"] == "wake-word-end"
    [row] = proxy.records
    assert row["authority"] == "remote:en" and row["de"] is None
    assert row["stages"][0] == {"id": "remote:de", "kind": "remote", "role": "required",
                                "verdict": "error", "reason": "unreachable",
                                "ms": row["stages"][0]["ms"]}


# --- cascades with models ---------------------------------------------------------------


def _satori(proxy, *stages):
    return proxy.set_cascade("satori", {"phrase": "Satori", "stages": list(stages)})


def test_a_model_refuses_and_the_command_never_starts(tmp_path):
    en = _App()
    proxy = _proxy(tmp_path, en=en, tools=_Tools())
    model = _add_model(proxy, model=_Model(accepted=False, score=3.2))
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "required"})
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Satori")
        _settle(client, proxy)
    assert events == [{"type": "wake-word-rejected", "wake_word_output": {
        "wake_word_phrase": "Satori", "reason": "model:satori-vsww-1: 3.2"}}]
    # It heard the wake word and 300 ms past the detection.
    [window] = model.windows
    assert len(window) == (1500 + 300) * 16
    [row] = proxy.records
    assert row["verdict"] == "rejected" and row["authority"] == "model:satori-vsww-1"
    assert row["stages"][0]["score"] == 3.2 and row["stages"][0]["verdict"] == "rejected"
    # Nobody verified Satori elsewhere, nobody was asked.
    assert en.judged == []


def test_a_model_accepts_and_the_endpointers_events_follow(tmp_path):
    proxy = _proxy(tmp_path, tools=_Tools())
    _add_model(proxy)
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "required"},
            {"kind": "voice", "role": "advisory"})
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Satori")
        _settle(client, proxy)
    assert _types(events) == ["wake-word-end", "stt-vad-start", "stt-vad-end"]
    assert events[0]["wake_word_output"]["wake_word_audio_ms"] == 1500
    [row] = proxy.records
    assert row["verdict"] == "accepted"
    assert [(s["id"], s["verdict"]) for s in row["stages"]] == [
        ("model:satori-vsww-1", "accepted"), ("voice", "skipped")]


def test_an_advisory_model_only_watches(tmp_path):
    """A new model can be tried on every real wake word before it decides."""
    proxy = _proxy(tmp_path, tools=_Tools())
    _add_model(proxy, model=_Model(accepted=False, score=1.0))
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "advisory"})
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Satori")
        _settle(client, proxy)
    assert events[0]["type"] == "wake-word-end"
    [row] = proxy.records
    assert row["verdict"] == "accepted" and row["authority"] == "unverified"
    assert row["stages"][0]["verdict"] == "rejected"


def test_a_model_and_a_verifier_both_required(tmp_path):
    de = _App("accepted", knows=("satori",))
    proxy = _proxy(tmp_path, de=de, tools=_Tools())
    _add_model(proxy, model=_Model(accepted=False, score=5.0))
    _satori(proxy, {"kind": "remote", "source": "de", "role": "required"},
            {"kind": "model", "model": "satori-vsww-1", "role": "required"})
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Satori")
        _settle(client, proxy)
    assert events[0]["type"] == "wake-word-rejected"
    [row] = proxy.records
    assert row["de"] == "accepted" and row["authority"] == "model:satori-vsww-1"


def test_a_stage_too_slow_for_home_assistant_does_not_refuse(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "_VERDICT_DEADLINE_SECONDS", 0.2)
    proxy = _proxy(tmp_path, tools=_Tools())
    _add_model(proxy, model=_Model(accepted=False, score=1.0, delay=0.6))
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "required"})
    with TestClient(proxy.build_app()) as client:
        with client.websocket_connect("/run") as ws:
            ws.send_text(json.dumps(_run_start(phrase="Satori")))
            for i in range(30):
                ws.send_bytes(_chunk(i))
            first = json.loads(ws.receive_text())
            # Home Assistant stays a moment (the test client would cancel
            # the run the instant it leaves; a real server lets it finish).
            time.sleep(0.8)
        _settle(client, proxy)
    assert first["type"] == "wake-word-end"
    [row] = proxy.records
    assert row["authority"] == "unverified"
    # The late answer is still in the log.
    assert row["stages"][0]["verdict"] == "rejected"
    assert row["stages"][0]["detail"]["late"] is True


def test_a_listed_wake_word_without_usable_wake_audio_is_accepted_at_once(tmp_path):
    proxy = _proxy(tmp_path, tools=_Tools())
    model = _add_model(proxy, model=_Model(accepted=False))
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "required"})
    with TestClient(proxy.build_app()) as client:
        short = _drive(client, phrase="Satori", wake_ms=200)
        silent = _drive(client, phrase="Satori", audio=[_silence()] * 30, until_end=False)
        _settle(client, proxy)
    assert short[0]["type"] == silent[0]["type"] == "wake-word-end"
    assert [(r["mode"], r["reason"]) for r in proxy.records] == [
        ("unverified", "no wake word audio"), ("unverified", "silent wake word audio")]
    assert model.windows == []


def test_a_broken_model_never_refuses(tmp_path):
    proxy = _proxy(tmp_path, tools=_Tools())
    _add_model(proxy)
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "required"})
    proxy.models.errors["satori-vsww-1"] = "file damaged"
    # Not loaded: Satori is no longer listed, Home Assistant waits for nothing.
    assert proxy.listed_wake_words() == [{"id": "okay_nabu", "phrase": "okay nabu"}]
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Satori")
        _settle(client, proxy)
    assert _types(events) == ["stt-vad-start", "stt-vad-end"]
    assert proxy.records[0]["mode"] == "none"


# --- labels, comparison and replay --------------------------------------------------


def test_a_label_window_marks_the_runs_and_the_comparison_counts_them(tmp_path):
    proxy = _proxy(tmp_path, en=_App(("rejected", "confusable: 'namu'"), "accepted"),
                   de=_App("accepted", ("rejected", "confusable")), tools=_Tools())
    proxy.open_label_window("wake", 60)
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        proxy.open_label_window("false", 60)
        _drive(client)
        _settle(client, proxy)
    assert [r["label"] for r in proxy.records] == ["wake", "false"]
    comparison = proxy.comparison()
    assert comparison["wake"] == {"runs": 1, "en_accepted": 0, "de_accepted": 1,
                                  "en_judged": 1, "de_judged": 1}
    assert comparison["false"]["en_accepted"] == 1 and comparison["false"]["de_accepted"] == 0


def test_past_runs_can_be_labelled_by_time(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    at = proxy.records[0]["at"]
    assert proxy.label_range("wake", at, at) == 1
    assert proxy.history()[0]["label"] == "wake" and proxy.records[0]["label"] == "wake"
    with pytest.raises(ValueError):
        proxy.label_range("maybe", at, at)


def test_stored_clips_replay_through_a_verifier(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted", ("rejected", "r")),
                   de=_App("accepted", "accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _drive(client)
        _settle(client, proxy)
        proxy.label_range("wake", "0", "9")
        # Replay against a verifier that now refuses the first and takes the second.
        replay = _App(("rejected", "confusable"), "accepted")

        async def connect(url):
            conn = _FakeApp(replay)
            replay.connections.append(conn)
            return conn

        proxy._connect = connect
        result = client.portal.call(lambda: proxy.replay("de", label="wake"))
    assert result["summary"] == {"wake": {"runs": 2, "accepted": 1, "rejected": 1,
                                          "no_verdict": 0}}
    assert [r["recorded"] for r in result["results"]] == ["accepted", "accepted"]


def test_a_model_is_evaluated_on_the_stored_wake_words(tmp_path):
    """Before a model decides anything: what would it have made of the
    labelled clips, and which threshold keeps every real wake word?"""
    proxy = _proxy(tmp_path, en=_App("accepted", "accepted", "accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        for _ in range(3):
            _drive(client)
        _settle(client, proxy)
    clips = [r["clip"] for r in proxy.history()]
    proxy._relabel("wake", lambda r: r["clip"] in clips[:2])
    proxy._relabel("false", lambda r: r["clip"] == clips[2])
    scores = iter([9.5, 8.6, 4.0])

    class _Scripted(_Model):
        def score(self, samples, threshold=None, frames=None):
            self.value = next(scores)
            return super().score(samples, threshold, frames)

    _add_model(proxy, model=_Scripted())
    result = asyncio.run(proxy.evaluate(
        [{"kind": "model", "model": "satori-vsww-1", "threshold": 8.0}]))
    assert [r["verdict"] for r in result["results"]] == ["accepted", "accepted", "rejected"]
    assert result["summary"] == {"wake": {"runs": 2, "accepted": 2, "rejected": 0},
                                 "false": {"runs": 1, "accepted": 0, "rejected": 1}}
    thresholds = result["thresholds"]["model:satori-vsww-1"]
    assert thresholds["keeps_every_wake"] == 8.6
    assert thresholds["false_caught_there"] == 1 == thresholds["false_labelled"]


# --- "that was a false alarm" -----------------------------------------------------------


def _learning_tools():
    return _Tools(command=SpeakerView(speaker="Jonas", speaker_id=JONAS, distance=0.12,
                                      threshold=0.35, is_match=True))


def test_a_false_alarm_reported_afterwards_labels_the_last_run_and_unlearns_it(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_learning_tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    assert proxy.records[0]["learnt"] == "Jonas (auto, 1)"
    labelled = proxy.label_last("false", "finished")
    assert labelled["label"] == "false" and labelled["in_progress"] is False
    assert proxy.history()[0]["label"] == "false" and proxy.records[0]["label"] == "false"
    # What the false alarm taught the voiceprint is gone again.
    assert proxy.prints.speakers[str(JONAS)]["samples"] == []


def test_a_false_alarm_said_into_the_run_itself_labels_that_run(tmp_path):
    """"Fehlalarm" is the command of the false run: the label reaches it
    while it is still in progress, and it teaches no voiceprint."""
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_learning_tools())
    with TestClient(proxy.build_app()) as client:
        with client.websocket_connect("/run") as ws:
            ws.send_text(json.dumps(_run_start()))
            for chunk in _spoken():
                ws.send_bytes(chunk)
            assert json.loads(ws.receive_text())["type"] == "wake-word-end"
            labelled = client.portal.call(lambda: proxy.label_last("false"))
            assert labelled["in_progress"] is True
            ws.send_text(json.dumps({"type": "audio-end"}))
            while json.loads(ws.receive_text())["type"] != "stt-vad-end":
                pass
        _settle(client, proxy)
    [row] = proxy.records
    assert row["label"] == "false" and row["learnt"] is None


def test_a_missed_wake_word_labels_the_last_refusal(tmp_path):
    """Refused, then said again and accepted to report it: the refusal is
    the one that was meant."""
    proxy = _proxy(tmp_path, en=_App(("rejected", "confusable"), "accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
        _drive(client)
        _settle(client, proxy)
    labelled = proxy.label_last("wake", "rejected")
    assert labelled["verdict"] == "rejected"
    assert [r["label"] for r in proxy.history()] == ["wake", None]


def test_nothing_recent_is_nothing_to_label(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    assert proxy.label_last("false", "finished", max_age=-1) is None
    assert proxy.label_last("false", "rejected") is None
    with pytest.raises(ValueError):
        proxy.label_last("false", "sometime")


@pytest.mark.parametrize("payload, label, target", [
    (b"false", "false", "latest"),
    (b"missed", "wake", "rejected"),
    (b'{"label": "false", "target": "finished"}', "false", "finished"),
    (b'{"label": "wake"}', "wake", "rejected"),
])
def test_mqtt_label_requests_are_understood(payload, label, target):
    from wyoming_murdock.wake_proxy import _handle_label_message

    calls = []

    class _Proxy:
        def label_last(self, label, target):
            calls.append((label, target))
            return {"at": "x", "label": label}

    assert _handle_label_message(_Proxy(), payload)["ok"] is True
    assert calls == [(label, target)]


def test_a_bad_mqtt_label_request_says_why():
    from wyoming_murdock.wake_proxy import _handle_label_message

    class _Proxy:
        def label_last(self, label, target):
            if label not in ("wake", "false"):
                raise ValueError("label must be one of wake, false")
            return None

    assert _handle_label_message(_Proxy(), b"{nope")["error"] == "payload is not JSON"
    assert "label must be" in _handle_label_message(_Proxy(), b"maybe")["error"]
    assert _handle_label_message(_Proxy(), b"false")["error"] == "no recent wake word"


def test_the_report_counts_false_alarms_and_misses_per_day(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted", ("rejected", "c"), "accepted"),
                   tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        for _ in range(3):
            _drive(client)
        _settle(client, proxy)
    proxy.label_last("wake", "rejected")
    proxy.label_last("false", "finished")
    report = proxy.report(days=1)
    assert report["totals"]["runs"] == 3
    assert report["totals"]["accepted"] == 2 and report["totals"]["rejected"] == 1
    assert report["totals"]["false_alarms_through"] == 1
    assert report["totals"]["missed"] == 1


# --- voiceprints ------------------------------------------------------------------------


def test_an_accepted_wake_word_teaches_the_commands_speaker(tmp_path):
    tools = _learning_tools()
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=tools)
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    [command] = tools.commands
    # From the verified end of the wake word to the end of the command.
    assert len(command) == (4028 - 1540) * _BYTES_PER_MS
    assert proxy.records[0]["learnt"] == "Jonas (auto, 1)"


def test_a_false_alarm_teaches_nothing_even_if_accepted(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_learning_tools())
    proxy.open_label_window("false", 60)
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    assert proxy.records[0]["learnt"] is None and proxy.prints.speakers == {}


def test_an_enrolment_window_takes_even_refused_wake_words(tmp_path):
    proxy = _proxy(tmp_path, en=_App(("rejected", "confusable: 'namu'")), tools=_Tools())
    proxy.prints.open_window(SARAH, "Sarah", 60)
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    [row] = proxy.records
    assert row["learnt"] == "Sarah (enrolment, 1)" and row["label"] == "wake"


def test_a_voice_stage_can_be_required(tmp_path):
    """Only enrolled voices wake it — a stage, not a default."""
    proxy = _proxy(tmp_path, tools=_Tools(wake_vec=(0.0, 1.0, 0.0)))
    for _ in range(5):
        proxy.prints.add(JONAS, "Jonas", np.array([1.0, 0.0, 0.0]), source="enroll")
    _add_model(proxy)
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "required"},
            {"kind": "voice", "role": "required"})
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Satori")
        _settle(client, proxy)
    assert events[0]["type"] == "wake-word-rejected"
    assert proxy.records[0]["authority"] == "voice"


def test_voiceprints_need_a_margin_to_the_next_person(tmp_path):
    prints = WakePrints(tmp_path / "prints.json")
    for _ in range(5):
        prints.add(JONAS, "Jonas", np.array([1.0, 0.0]), source="enroll")
        prints.add(SARAH, "Sarah", np.array([0.995, 0.0998]), source="enroll")
    view = prints.match(np.array([1.0, 0.03]))
    assert view.nearest == "Jonas" and not view.is_match
    prints.update_settings(min_margin=0.0)
    assert prints.match(np.array([1.0, 0.03])).is_match
    again = WakePrints(tmp_path / "prints.json")
    assert again.settings["min_margin"] == 0.0


def test_an_unknown_authority_is_refused(tmp_path):
    with pytest.raises(ValueError):
        WakePrints(None).update_settings(authority="fr")


# --- the speech-to-text side ------------------------------------------------------------


def _command_head(boundary_ms=1540):
    """The first bytes speech-to-text gets: the run's audio after the wake word."""
    audio = b"".join(_spoken())
    start = boundary_ms * _BYTES_PER_MS
    return audio[start:start + 640]


def test_the_stt_session_finds_its_run_by_its_first_bytes(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        with client.websocket_connect("/run") as ws:
            ws.send_text(json.dumps(_run_start()))
            for chunk in _spoken():
                ws.send_bytes(chunk)
            assert json.loads(ws.receive_text())["type"] == "wake-word-end"
            # Speech-to-text starts on the command, once speech has begun.
            assert json.loads(ws.receive_text())["type"] == "stt-vad-start"
            turn = client.portal.call(lambda: proxy.claim_turn(head=_command_head()))
            again = client.portal.call(lambda: proxy.claim_turn(head=_command_head()))
            ws.send_text(json.dumps({"type": "audio-end"}))
            while json.loads(ws.receive_text())["type"] != "stt-vad-end":
                pass
        _settle(client, proxy)
    assert turn.link == "audio" and turn.satellite_id == "assist_satellite.wohnzimmer"
    assert turn.wake_word == "Okay Nabu" and turn.verdict == "accepted"
    assert turn.wake_audio == _audio()[:1500 * _BYTES_PER_MS]
    assert again is None                     # claimed once
    [row] = proxy.records
    assert row["stt_link"] == "audio" and row["stt_after_ms"] >= 0


def test_without_matching_bytes_only_a_single_candidate_is_taken(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted", "accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
        # One run, ended: the only one there is.
        assert client.portal.call(lambda: proxy.claim_turn()).link == "time"
        _drive(client)
        _drive(client)
        _settle(client, proxy)
    # Two unclaimed runs and bytes that are in neither: no guess.
    assert proxy.claim_turn(head=b"\x01\x02" * 320) is None
    # The bytes name one (both runs had the same audio here: still two).
    assert proxy.claim_turn(head=_command_head()) is None


def test_a_refused_run_is_not_offered_to_speech_to_text(tmp_path):
    proxy = _proxy(tmp_path, en=_App(("rejected", "confusable")), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    assert proxy.claim_turn() is None


def test_old_runs_are_not_offered(tmp_path, monkeypatch):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    # Below zero: on Windows the monotonic clock ticks every ~16 ms, so a
    # run that started in the same tick would still be 0.0 s old.
    monkeypatch.setattr(mod, "_TURN_SECONDS", -1.0)
    assert proxy.claim_turn() is None


# --- web API ---------------------------------------------------------------------------


def _api(proxy):
    app = FastAPI()
    app.state.context = SimpleNamespace(wake_proxy=proxy)
    app.include_router(wake_router)
    return TestClient(app)


def test_the_api_switches_the_authority_only_to_a_configured_verifier(tmp_path):
    with _api(_proxy(tmp_path)) as client:
        assert client.patch("/api/wake/settings", json={"authority": "de"}).status_code == 400
    with _api(_proxy(tmp_path, de=_App())) as client:
        assert client.patch("/api/wake/settings",
                            json={"authority": "de"}).json()["authority"] == "de"


def test_the_api_opens_windows_and_labels_by_time(tmp_path):
    proxy = _proxy(tmp_path, tools=_Tools())
    with _api(proxy) as client:
        assert client.post("/api/wake/label", json={"label": "false", "seconds": 60}
                           ).json()["label"] == "false"
        assert client.get("/api/wake/status").json()["labelling"]["label"] == "false"
        assert client.delete("/api/wake/label").json() == {"labelling": None}
        assert client.post("/api/wake/enroll", json={"speaker": "sarah"}
                           ).json()["speaker"] == "Sarah"
        assert client.post("/api/wake/label-range",
                           json={"label": "wake", "start": "0", "end": "9"}
                           ).json() == {"labelled": 0, "label": "wake"}


def test_the_api_labels_the_last_run_and_reports(tmp_path):
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    with _api(proxy) as client:
        assert client.post("/api/wake/label-last", json={"label": "wake"}).status_code == 404
        assert client.post("/api/wake/label-last", json={"label": "false"}
                           ).json()["label"] == "false"
        assert client.get("/api/wake/report").json()["totals"]["false_alarms_through"] == 1


def test_a_change_to_the_checks_can_be_tested_before_it_is_saved(tmp_path):
    """The page tests the checks as it shows them, also those of a wake
    word that has none saved yet."""
    proxy = _proxy(tmp_path, en=_App("accepted"), tools=_Tools())
    with TestClient(proxy.build_app()) as client:
        _drive(client)
        _settle(client, proxy)
    _add_model(proxy, model=_Model(score=9.0), word="okay_nabu")
    word = proxy.history()[0]["wake_word"]
    check = {"kind": "model", "model": "satori-vsww-1", "role": "required"}
    with _api(proxy) as client:
        assert client.put(f"/api/wake/cascade/{word}",
                          json={"stages": [{**check, "threshold": 8.5}]}).status_code == 200

        def accepted(**tried):
            result = client.post("/api/wake/evaluate",
                                 json={"wake_word": word, "cascade": True, **tried})
            return result.json()["summary"]["unlabelled"]["accepted"]

        assert accepted() == 1
        assert accepted(stages=[{**check, "threshold": 9.5}]) == 0
        assert accepted(stages=[{**check, "threshold": 9.5, "role": "advisory"}]) == 1
        saved = {w["id"]: w for w in client.get("/api/wake/cascade").json()["words"]}
        assert saved["okay_nabu"]["stages"][0]["threshold"] == 8.5
        unknown = {"wake_word": "computer", "cascade": True}
        assert client.post("/api/wake/evaluate", json=unknown).status_code == 404
        assert client.post("/api/wake/evaluate", json={**unknown, "stages": [check]}
                           ).json()["summary"] == {}


def test_the_api_configures_cascades_and_guards_models_in_use(tmp_path):
    proxy = _proxy(tmp_path, de=_App(), tools=_Tools())
    _add_model(proxy)
    with _api(proxy) as client:
        bad = client.put("/api/wake/cascade/satori", json={"stages": [
            {"kind": "model", "model": "nope"}]})
        assert bad.status_code == 400
        saved = client.put("/api/wake/cascade/Satori", json={"phrase": "Satori", "stages": [
            {"kind": "model", "model": "satori-vsww-1", "role": "required", "threshold": 8.5},
            {"kind": "remote", "source": "de", "role": "advisory"}]}).json()
        assert saved["id"] == "satori" and saved["stages"][0]["threshold"] == 8.5
        status = client.get("/api/wake/cascade").json()
        words = {w["id"]: w for w in status["words"]}
        assert words["satori"]["listed"] and words["satori"]["source"] == "configured"
        assert words["okay_nabu"]["source"] == "auto"
        assert client.delete("/api/wake/models/satori-vsww-1").status_code == 409
        assert client.delete("/api/wake/cascade/satori").json() == {"reset": "satori"}
        assert client.delete("/api/wake/models/satori-vsww-1").json() == {
            "removed": "satori-vsww-1"}


def test_the_api_takes_model_uploads(tmp_path, monkeypatch):
    proxy = _proxy(tmp_path)
    received = {}

    async def add(files, *, name=None, wake_word=None):
        received.update(files=files, name=name, wake_word=wake_word)
        if wake_word == "bad":
            raise ValueError("microWakeWord models (.tflite) cannot be checked here yet")
        return {"id": "satori-oww-1"}

    monkeypatch.setattr(proxy.models, "add", add)
    with _api(proxy) as client:
        ok = client.post("/api/wake/models", data={"wake_word": "satori"},
                         files=[("files", ("satori.onnx", b"onnx-bytes"))])
        assert ok.json() == {"id": "satori-oww-1"}
        assert received["files"] == [("satori.onnx", b"onnx-bytes")]
        bad = client.post("/api/wake/models", data={"wake_word": "bad"},
                          files=[("files", ("satori.tflite", b"x"))])
        assert bad.status_code == 400 and "microWakeWord" in bad.json()["detail"]


def test_the_api_is_absent_without_the_proxy():
    app = FastAPI()
    app.state.context = SimpleNamespace()
    app.include_router(wake_router)
    with TestClient(app) as client:
        assert client.get("/api/wake/status").status_code == 404


def test_the_run_log_is_read_again_only_when_it_changed_and_stays_bounded(tmp_path, monkeypatch):
    import wyoming_murdock.wake_proxy as wp

    monkeypatch.setattr(wp, "_KEEP_HISTORY", 5)
    proxy = wp.WakeProxy(data_dir=tmp_path)
    for i in range(8):
        proxy._append_jsonl({"at": f"2026-12-06T10:00:0{i}", "wake_word": "satori",
                             "verdict": "accepted"})
    rows = proxy.history()
    assert [r["at"][-1] for r in rows] == ["3", "4", "5", "6", "7"]
    # Old rows get the first verifier's verdict filled in, as before.
    assert rows[0]["en"] == "accepted"
    # Callers get copies: changing one does not change the next reading.
    rows[0]["label"] = "false"
    assert proxy.history()[0].get("label") is None
    assert len((tmp_path / "wake_runs" / "runs.jsonl").read_text().splitlines()) <= 6
