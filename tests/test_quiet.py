"""Satellites kept from listening while wake words are played back.

A wake word played on a phone sets off every satellite in earshot. Murdock
can switch their microphones off for that, and must never leave one off.
"""

from __future__ import annotations

import asyncio
import functools
import json
from types import SimpleNamespace

import httpx
import pytest

import murdock.core.quiet as quiet_module
from murdock.core.ha_integration import HomeAssistantClient
from murdock.core.quiet import QuietSatellites, mute_switches
from test_wake_review import _api


def _on_a_loop(test):
    """pytest runs no coroutines by itself."""
    @functools.wraps(test)
    def run(*args, **kwargs):
        asyncio.run(test(*args, **kwargs))
    return run


class _Home:
    """Home Assistant with two satellites that listen, one muted by hand,
    one without a switch and one that is not there."""

    def __init__(self):
        self.switches = {"switch.kitchen_mute": "off", "switch.tablet_vs_mute": "off",
                         "switch.bath_mute": "on", "switch.away_mute": "unavailable"}
        self.deaf = set()       # switches that do not react
        self.answers = True
        self.calls = []

    async def satellite_switches(self):
        if not self.answers:
            return None
        def sat(name, *switches, state="idle"):
            return {"id": f"assist_satellite.{name}", "state": state,
                    "switches": {s: self.switches[s] for s in switches}}
        return [sat("kitchen", "switch.kitchen_mute"), sat("tablet", "switch.tablet_vs_mute"),
                sat("bath", "switch.bath_mute"), sat("speaker"),
                sat("away", "switch.away_mute", state="unavailable")]

    async def call_service(self, domain, service, data, timeout=30.0):
        if not self.answers:
            raise RuntimeError("no answer")
        self.calls.append((service, sorted(data["entity_id"])))
        for entity in set(data["entity_id"]) - self.deaf:
            if self.switches[entity] != "unavailable":
                self.switches[entity] = "on" if service == "turn_on" else "off"


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(quiet_module, "_SETTLE_SECONDS", 0.0)
    monkeypatch.setattr(quiet_module, "_RETRY_SECONDS", 0.02)


def _quiet(home, idle=60.0):
    kept = []
    def save(entities):
        kept[:] = entities
    q = QuietSatellites(home, load=lambda: list(kept), save=save, idle_seconds=idle)
    q.kept = kept
    return q


@pytest.mark.parametrize("entity, mutes", [
    ("switch.kitchen_mute", True),
    ("switch.tablet_vs_mute", True),
    ("switch.satellite1_mute_microphones", True),
    ("switch.media_room_mute", True),
    ("switch.tablet_vs_mute_timers", False),
    ("switch.tablet_speaker_mute", False),
    ("switch.kitchen_wake_sound", False),
])
def test_the_microphone_switch_is_found_by_its_name(entity, mutes):
    assert bool(mute_switches({entity: "off"})) is mutes


@_on_a_loop
async def test_only_what_was_switched_off_here_is_switched_on_again():
    home = _Home()
    quiet = _quiet(home)
    assert (await quiet.status())["on"] is False
    now = await quiet.start()
    assert now["on"] is True
    assert now["silent"] == [f"assist_satellite.{n}" for n in ("kitchen", "tablet", "bath")]
    assert now["hearing"] == ["assist_satellite.speaker"]
    now = await quiet.stop()
    assert now["on"] is False and quiet.kept == []
    assert home.calls == [("turn_on", ["switch.kitchen_mute", "switch.tablet_vs_mute"]),
                          ("turn_off", ["switch.kitchen_mute", "switch.tablet_vs_mute"])]
    assert home.switches["switch.bath_mute"] == "on"
    quiet.close()


@_on_a_loop
async def test_a_satellite_that_does_not_react_is_not_called_silent():
    home = _Home()
    home.deaf.add("switch.tablet_vs_mute")
    quiet = _quiet(home)
    now = await quiet.start()
    assert "assist_satellite.tablet" in now["hearing"]
    quiet.close()


@_on_a_loop
async def test_pressed_twice_the_first_ones_are_not_forgotten():
    home = _Home()
    quiet = _quiet(home)
    await quiet.start()
    await quiet.start()
    assert quiet.kept == ["switch.kitchen_mute", "switch.tablet_vs_mute"]
    quiet.close()


@_on_a_loop
async def test_with_everything_muted_already_there_is_nothing_to_undo():
    home = _Home()
    home.switches.update({"switch.kitchen_mute": "on", "switch.tablet_vs_mute": "on"})
    quiet = _quiet(home)
    assert (await quiet.start())["on"] is False and home.calls == []


@_on_a_loop
async def test_they_listen_again_when_the_page_was_simply_closed():
    home = _Home()
    quiet = _quiet(home, idle=0.6)              # a busy computer needs the room
    await quiet.start()
    await asyncio.sleep(0.35)
    quiet.touch()                               # still at it
    await asyncio.sleep(0.35)
    assert home.switches["switch.kitchen_mute"] == "on"
    await asyncio.sleep(0.6)
    assert home.switches["switch.kitchen_mute"] == "off" and quiet.kept == []


@_on_a_loop
async def test_home_assistant_away_at_that_moment_is_asked_again():
    home = _Home()
    quiet = _quiet(home, idle=0.02)
    await quiet.start()
    home.answers = False
    await asyncio.sleep(0.06)
    assert quiet.kept
    home.answers = True
    await asyncio.sleep(0.08)
    assert home.switches["switch.kitchen_mute"] == "off" and quiet.kept == []


@_on_a_loop
async def test_a_satellite_out_of_reach_is_switched_on_once_it_is_back():
    home = _Home()
    quiet = _quiet(home)
    await quiet.start()
    home.switches["switch.tablet_vs_mute"] = "unavailable"
    assert (await quiet.stop())["on"] is True
    assert quiet.kept == ["switch.tablet_vs_mute"]
    home.switches["switch.tablet_vs_mute"] = "on"
    await asyncio.sleep(0.08)
    assert home.switches["switch.tablet_vs_mute"] == "off" and quiet.kept == []


@_on_a_loop
async def test_what_was_off_before_a_restart_is_switched_on_after_it():
    home = _Home()
    home.switches["switch.kitchen_mute"] = "on"
    quiet = _quiet(home, idle=0.02)
    quiet.kept.append("switch.kitchen_mute")
    quiet.touch()                               # what the web app does at startup
    await asyncio.sleep(0.06)
    assert home.switches["switch.kitchen_mute"] == "off"


def test_the_api_names_the_satellites_and_says_when_nobody_answers():
    home = _Home()
    context = dict(quiet=_quiet(home), satellite_label=lambda s: s.partition(".")[2].title())
    with _api(**context) as client:
        assert client.get("/api/wake/quiet").json() == {
            "on": False, "silent": ["Bath"], "hearing": ["Kitchen", "Tablet", "Speaker"],
            "minutes": 1}
        assert client.put("/api/wake/quiet", json={"on": True}).json()["on"] is True
        assert client.put("/api/wake/quiet", json={"on": False}).json()["on"] is False
        home.answers = False
        assert client.get("/api/wake/quiet").status_code == 503


@_on_a_loop
async def test_home_assistant_is_asked_for_every_satellites_switches():
    client = HomeAssistantClient(base_url="http://ha", token="t")
    found = [{"id": "assist_satellite.x", "state": "idle", "switches": {"switch.x_mute": "off"}}]
    def answer(request):
        assert "assist_satellite" in json.loads(request.content)["template"]
        return httpx.Response(200, json=found)
    client._client = httpx.AsyncClient(base_url="http://ha", transport=httpx.MockTransport(answer))
    assert await client.satellite_switches() == found
    await client.close()
    assert await HomeAssistantClient(base_url=None, token=None).satellite_switches() is None


def test_the_app_remembers_across_a_restart(tmp_path):
    from murdock.core.context import AppContext
    from murdock.core.db import open_db
    parts = dict.fromkeys(("settings", "embedder", "vad", "speakers", "unknown", "mqtt",
                           "recognition"), SimpleNamespace())
    first = AppContext(db=open_db(tmp_path / "m.db"), ha=_Home(), **parts)
    first.quiet._save(["switch.kitchen_mute"])
    second = AppContext(db=open_db(tmp_path / "m.db"), ha=_Home(), **parts)
    assert second.quiet._load() == ["switch.kitchen_mute"]
