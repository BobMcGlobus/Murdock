"""Satellites are shown by their room.

Home Assistant knows the rooms, so it is asked for them. A name somebody
sent along over MQTT wins, and the room from there helps where Home
Assistant cannot be asked. Without either the page shows the entity id.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from murdock.api.app import create_app
from murdock.api.auth import ApiAuth
from murdock.config import Settings
from murdock.core.context import AppContext
from murdock.core.db import open_db
from murdock.core.ha_integration import HomeAssistantClient
from murdock.core.mqtt_integration import MQTTClient

KITCHEN = {"id": "assist_satellite.kueche", "room": "Küche", "device": "Voice PE"}
LEFT = {"id": "assist_satellite.wz_1", "room": "Wohnzimmer", "device": "Links"}
RIGHT = {"id": "assist_satellite.wz_2", "room": "Wohnzimmer", "device": "Rechts"}
HOMELESS = {"id": "assist_satellite.tablet", "room": None, "device": "Tablet"}


def _ha(answer) -> HomeAssistantClient:
    """A client whose Home Assistant answers every request with ``answer``."""
    ha = HomeAssistantClient("http://ha.test", "token")

    def respond(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("POST", "/api/template")
        assert "states.assist_satellite" in json.loads(request.content)["template"]
        if isinstance(answer, Exception):
            raise answer
        return answer

    ha._client = httpx.AsyncClient(base_url=ha.base_url, transport=httpx.MockTransport(respond))
    return ha


def _knows(*satellites) -> HomeAssistantClient:
    return _ha(httpx.Response(200, text=json.dumps(satellites, ensure_ascii=False)))


def _ctx(tmp_path, ha=None) -> AppContext:
    return AppContext(
        settings=Settings(data_dir=tmp_path), db=open_db(tmp_path / "m.db"), embedder=None, vad=None,
        speakers=SimpleNamespace(list_speakers=lambda: []), unknown=None, ha=ha, mqtt=None, recognition=None,
    )


def test_a_satellite_is_called_like_its_room():
    labels = asyncio.run(_knows(KITCHEN, LEFT, RIGHT, HOMELESS).satellite_labels())
    assert labels == {
        "assist_satellite.kueche": "Küche",
        # Two in one room are told apart by their device.
        "assist_satellite.wz_1": "Wohnzimmer (Links)",
        "assist_satellite.wz_2": "Wohnzimmer (Rechts)",
        "assist_satellite.tablet": "Tablet",
    }


@pytest.mark.parametrize("answer", [
    httpx.Response(401, text="401: Unauthorized"),
    httpx.Response(200, text="<html>starting</html>"),
    httpx.ConnectError("refused"),
])
def test_no_answer_is_not_an_empty_house(answer):
    assert asyncio.run(_ha(answer).satellite_labels()) is None


def test_nobody_is_asked_without_access():
    assert asyncio.run(HomeAssistantClient(None, None).satellite_labels()) is None


def test_rooms_are_kept_while_home_assistant_is_away(tmp_path):
    ctx = _ctx(tmp_path, _knows(KITCHEN))
    assert asyncio.run(ctx.refresh_satellite_rooms()) is True
    ctx.ha = _ha(httpx.ConnectError("restarting"))
    assert asyncio.run(ctx.refresh_satellite_rooms()) is False
    assert ctx.satellite_label("assist_satellite.kueche") == "Küche"


def test_a_name_somebody_sent_wins_over_the_room(tmp_path):
    ctx = _ctx(tmp_path, _knows(KITCHEN))
    ctx.remember_satellite_name("assist_satellite.kueche", "Kochinsel")
    asyncio.run(ctx.refresh_satellite_rooms())
    assert ctx.satellite_label("assist_satellite.kueche") == "Kochinsel"


def _announce(mqtt: MQTTClient, **payload) -> None:
    mqtt._handle_active_satellite(SimpleNamespace(topic="murdock/active_satellite", payload=json.dumps(payload)))


def test_the_room_sent_over_mqtt_is_enough(tmp_path):
    ctx = _ctx(tmp_path, _knows(LEFT, RIGHT))
    mqtt = MQTTClient(host="broker")
    mqtt.on_satellite_name = ctx.remember_satellite_name
    mqtt.on_satellite_room = ctx.remember_satellite_room

    _announce(mqtt, id="assist_satellite.wz_1", area="Wohnzimmer")
    assert ctx.satellite_label("assist_satellite.wz_1") == "Wohnzimmer"

    # What tells two satellites in one room apart is not lost again.
    asyncio.run(ctx.refresh_satellite_rooms())
    ctx.remember_satellite_room("assist_satellite.wz_1", "Wohnzimmer")
    assert ctx.satellite_label("assist_satellite.wz_1") == "Wohnzimmer (Links)"

    _announce(mqtt, id="assist_satellite.wz_1", area="Flur")
    assert ctx.satellite_label("assist_satellite.wz_1") == "Flur"


def test_the_page_gets_the_names(tmp_path):
    """Asked for at the start, without anybody having spoken."""
    ctx = _ctx(tmp_path, _knows(KITCHEN))
    auth = ApiAuth(tmp_path, env_token="t", under_supervisor=False)
    with TestClient(create_app(ctx, auth=auth)) as client:
        names = client.get("/api/satellites/names", headers={"Authorization": f"Bearer {auth.token}"})
    assert names.json() == {"assist_satellite.kueche": "Küche"}
