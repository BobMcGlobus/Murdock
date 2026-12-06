"""The speech-to-text handler learns its satellite from the wake run.

Home Assistant does not tell the Wyoming handler which satellite a command
came from. Where Murdock is the Voice Support app, the run the command was
streamed through names it, and holds the wake word audio as well.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from wyoming.audio import AudioChunk, AudioStart

from murdock.config import Settings
from murdock.core.context import AppContext
from murdock.core.db import open_db
from wyoming_murdock.handler import MurdockHandler
from wyoming_murdock.wake_proxy import WakeTurn

_TURN = WakeTurn(
    satellite_id="assist_satellite.wohnzimmer", wake_word="Okay Nabu", verdict="accepted",
    started_at="2026-12-03T20:00:00", wake_word_audio_ms=1500, boundary_ms=1540,
    wake_audio=b"\x01\x00" * 24000, link="audio",
)


class _Proxy:
    def __init__(self, turn):
        self.turn = turn
        self.calls = []

    def claim_turn(self, **kwargs):
        self.calls.append(kwargs)
        return self.turn


def _ctx(tmp_path, *, active=None, area=None, proxy=None):
    ctx = AppContext(
        settings=Settings(), db=open_db(tmp_path / "m.db"), embedder=None,
        vad=None, speakers=SimpleNamespace(list_speakers=lambda: []),
        unknown=None, ha=None,
        mqtt=SimpleNamespace(get_active_satellite=lambda: active,
                             get_active_satellite_area=lambda: area),
        recognition=None,
    )
    ctx.stt_services.create("Main", "voxtral", {"api_key": "k"})
    if proxy is not None:
        ctx.wake_proxy = proxy
    return ctx


def _stream(ctx, chunks=3):
    handler = MurdockHandler(SimpleNamespace(upstream_uri="tcp://unused:1"), ctx,
                             SimpleNamespace(), SimpleNamespace())

    async def scenario():
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        for i in range(chunks):
            await handler.handle_event(AudioChunk(
                rate=16000, width=2, channels=1, audio=bytes([i + 1, 0]) * 320).event())

    asyncio.run(scenario())
    handler._resolve_satellite_id()
    return handler


def test_the_wake_run_names_the_satellite_before_mqtt(tmp_path):
    proxy = _Proxy(_TURN)
    handler = _stream(_ctx(tmp_path, active="assist_satellite.kueche", area="Küche",
                           proxy=proxy))
    # Asked once, at the first chunk, with that chunk's bytes.
    [call] = proxy.calls
    assert call["head"] == bytes([1, 0]) * 320 and call["satellite_id"] is None
    assert handler._satellite_id == "assist_satellite.wohnzimmer"
    assert handler._wake_turn.wake_audio == _TURN.wake_audio
    # MQTT spoke of another satellite: its room is not this command's.
    assert handler._satellite_area is None


def test_mqtt_still_answers_when_no_run_is_found(tmp_path):
    handler = _stream(_ctx(tmp_path, active="assist_satellite.kueche", area="Küche",
                           proxy=_Proxy(None)))
    assert handler._wake_turn is None
    assert handler._satellite_id == "assist_satellite.kueche"
    assert handler._satellite_area == "Küche"


def test_without_the_voice_support_side_nothing_changes(tmp_path):
    handler = _stream(_ctx(tmp_path, active="assist_satellite.kueche", area="Küche"))
    assert handler._satellite_id == "assist_satellite.kueche"
    assert handler._satellite_area == "Küche"


def test_the_trim_offset_follows_where_speech_to_text_audio_starts():
    from dataclasses import replace

    # Found by its first bytes: exactly there.
    assert replace(_TURN, stt_start_ms=1600).voice_offset_seconds == 0.1
    # Linked by time: Home Assistant streams the command from the boundary
    # it was told, which a Voice Support app may have moved.
    assert replace(_TURN, link="time").voice_offset_seconds == 0.04
    assert replace(_TURN, link="time", boundary_ms=None).voice_offset_seconds == 0.0
    assert replace(_TURN, wake_word_audio_ms=None).voice_offset_seconds == 0.0
