"""Silence after the last word, and the wake word rule "one is enough".

Kroko decodes in blocks of 1.41 s and drops an unfilled last one: on
2026-12-25, 13 of 22 recordings came out whole without the silence, 19 with.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from wyoming.asr import Transcript, TranscriptStop

import murdock.core.stt_backend as backend_mod
from murdock.core.db import open_db
from murdock.core.stt_services import KIND_OPENAI, KIND_WYOMING, SttServiceStore
from wyoming_murdock.handler import MurdockHandler
from wyoming_murdock.wake_cascade import (
    ACCEPTED, ERROR, REJECTED, RULE_ANY, TIMEOUT, CascadeConfig, StageResult,
    clean_word_config, decide, decide_early,
)
from wyoming_murdock.wake_proxy import WakeProxy


def _store(tmp_path):
    return SttServiceStore(open_db(tmp_path / "m.db"))


def test_the_silence_is_a_number_in_range_and_can_be_cleared(tmp_path):
    store = _store(tmp_path)
    kroko = store.create("Kroko", KIND_WYOMING, {"uri": "h:1", "tail_silence_sec": "1.5"})
    assert kroko.tail_silence_sec == 1.5
    assert store.update(kroko.id, config={"tail_silence_sec": 9}).tail_silence_sec == 3.0
    # A form that does not know the field leaves it alone.
    assert store.update(kroko.id, config={"uri": "h:2"}).tail_silence_sec == 3.0
    assert store.update(kroko.id, config={"tail_silence_sec": ""}).tail_silence_sec == 0.0
    cloud = store.create("Cloud", KIND_OPENAI, {"model": "m", "tail_silence_sec": 1.5})
    assert cloud.tail_silence_sec == 0.0


class _Client:
    def __init__(self):
        self.written = []
        self._events = [Transcript(text="Licht an").event(), TranscriptStop().event()]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def write_event(self, event):
        self.written.append(event)

    async def read_event(self):
        return self._events.pop(0) if self._events else None


@pytest.mark.parametrize("seconds, extra", [(0.0, 0), (1.5, 48000)])
def test_the_silence_follows_the_audio_and_precedes_the_stop(monkeypatch, seconds, extra):
    client = _Client()
    import wyoming.client

    monkeypatch.setattr(wyoming.client, "AsyncClient",
                        SimpleNamespace(from_uri=lambda uri: client))
    backend = backend_mod.WyomingBackend("tcp://x:1", tail_silence=seconds)
    speech = b"\x01\x02" * 5000
    assert asyncio.run(backend.transcribe(speech)) == "Licht an"
    assert client.written[-1].type == "audio-stop"
    sent = b"".join(e.payload for e in client.written if e.type == "audio-chunk")
    assert sent == speech + bytes(extra)


def test_the_live_stream_gets_the_same_silence():
    sent = []

    async def write(audio):
        sent.append(audio)

    fake = SimpleNamespace(_tail_silence_sec=1.5, _audio_rate=16000, _audio_width=2,
                           _audio_channels=1, _write_upstream=write)
    asyncio.run(MurdockHandler._send_tail_silence(fake))
    assert b"".join(sent) == bytes(48000)
    sent.clear()
    fake._tail_silence_sec = 0.0
    asyncio.run(MurdockHandler._send_tail_silence(fake))
    assert sent == []


# --- one model is enough -------------------------------------------------------


def _r(sid, verdict, role="required"):
    return StageResult(id=sid, kind="model", role=role, verdict=verdict)


def test_one_acceptance_is_enough_under_any():
    verdict, by = decide([_r("a", REJECTED), _r("b", ACCEPTED)], RULE_ANY)
    assert verdict == ACCEPTED and by.id == "b"
    assert decide([_r("a", REJECTED), _r("b", ACCEPTED)])[0] == REJECTED
    assert decide([_r("a", REJECTED), _r("b", REJECTED)], RULE_ANY)[0] == REJECTED
    # A stage that could not judge is left out; an advisory one says nothing.
    assert decide([_r("a", REJECTED), _r("b", TIMEOUT)], RULE_ANY)[0] == REJECTED
    assert decide([_r("a", REJECTED), _r("x", ACCEPTED, "advisory")], RULE_ANY)[0] == REJECTED


def test_under_any_an_acceptance_goes_out_at_once_and_a_refusal_waits():
    stages = [{"id": "a", "role": "required"}, {"id": "b", "role": "required"}]
    assert decide_early(stages, {"a": _r("a", ACCEPTED)}, RULE_ANY)[0] == ACCEPTED
    assert decide_early(stages, {"a": _r("a", REJECTED)}, RULE_ANY) is None
    done = {"a": _r("a", REJECTED), "b": _r("b", ERROR)}
    assert decide_early(stages, done, RULE_ANY)[0] == REJECTED


def test_the_rule_is_kept_when_a_page_does_not_send_it():
    proxy = SimpleNamespace(models=SimpleNamespace(meta={}), cascade=CascadeConfig(None))
    assert WakeProxy.set_cascade(proxy, "satori", {"stages": []})["rule"] == "all"
    assert WakeProxy.set_cascade(proxy, "satori", {"rule": "any"})["rule"] == "any"
    assert WakeProxy.set_cascade(proxy, "satori", {"stages": []})["rule"] == "any"
    with pytest.raises(ValueError):
        clean_word_config("satori", {"rule": "most"}, sources=())
