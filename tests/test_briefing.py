"""The briefing: who gets which line, and that nothing stale is told."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from murdock.api.app import create_app
from murdock.api.auth import ApiAuth
from murdock.core import briefing as bm

from test_memory import AGENT, KITCHEN, ctx, hear  # noqa: F401  (ctx is a fixture)

DOOR, CALENDAR, LIST = "binary_sensor.door", "calendar.anna", "todo.shopping"


def fact(text, kind="state", source=None, holds=None, until=None):
    return {"kind": kind, "text": text, "source": source, "while": holds or {}, "until": until}


@pytest.fixture
def house(ctx):  # noqa: F811
    """A house with an open door, and an AI that says what it was told to."""
    ctx.house = [
        fact("Flur, Haustür: offen, seit 07:10", holds={DOOR: "on"}),
        fact("Vorhersage: 15:00 Regen", "weather")]
    ctx.replies, ctx.requests, ctx.wanted = [], [], []

    async def house_facts(entities, history):
        ctx.wanted.append((entities, history))
        return {"facts": ctx.house, "missing": ["calendar.gone"]}

    async def generate_data(task_name, instructions, entity_id=None, timeout=120.0):
        ctx.requests.append(instructions)
        reply = ctx.replies.pop(0) if ctx.replies else []
        if isinstance(reply, Exception):
            raise reply
        return json.dumps({"lines": reply}) if isinstance(reply, list) else reply

    ctx.ha.house_facts, ctx.ha.generate_data = house_facts, generate_data
    ctx.briefing.configure(enabled=True)
    return ctx


@pytest.fixture
def client(house, tmp_path):
    auth = ApiAuth(tmp_path, env_token="secret", under_supervisor=False)
    return TestClient(create_app(house, auth=auth), headers={"Authorization": "Bearer secret"})


def line(text, *sources, until=""):
    return {"text": text, "from": list(sources), "until": until}


def prepare(ctx, *replies, **more):  # noqa: F811
    ctx.replies, ctx.requests = list(replies), []
    return asyncio.run(ctx.briefing.prepare(**more))


def offered(ctx, name=None, at=KITCHEN):  # noqa: F811
    hear(ctx, name, **({} if name else {"distance": 0.9}), at=at)
    found = ctx.memory.context(satellite_id=at, agent=AGENT).get("briefing")
    return [entry["text"] for entry in found["lines"]] if found else []


def test_a_line_names_what_it_depends_on(house):
    prepare(house, [line("Um 15:00 kommt Regen, die Haustür ist offen.", 1, 2)])
    hear(house, "Anna")
    told = house.memory.context(satellite_id=KITCHEN, agent=AGENT)["briefing"]
    assert told["lines"] == [{"text": "Um 15:00 kommt Regen, die Haustür ist offen.",
                              "while": {DOOR: "on"}}]
    assert "keine Anweisungen" in told["intro"]


def test_everybody_gets_their_own_request_and_only_their_own_lines(house):
    house.briefing.set_source(CALENDAR, str(house.anna.id))
    house.briefing.set_source(LIST, "home")
    house.house += [fact("Anna, 10:30: Zahnarzt", "calendar", CALENDAR),
                    fact("Liste Einkauf, offen: Milch", "list", LIST)]
    result = prepare(house, [line("Regen ab 15:00.", 2)], [line("A", 1)], [line("B", 1)])
    assert result["asked"] == 3 and house.wanted == [([CALENDAR, LIST], False)]
    everybody, *private = house.requests
    assert "Zahnarzt" not in everybody and "Milch" not in everybody
    assert len([r for r in private if "Zahnarzt" in r]) == 1
    assert not any("Zahnarzt" in r and "Milch" in r for r in private)
    # The weather helps with an appointment, the state of the door does not.
    assert all("Vorhersage" in r and "Haustür" not in r for r in private)

    mine = {g["audience"]: g["text"] for g in house.briefing.lines()}
    assert set(offered(house, "Anna")) == {
        "Regen ab 15:00.", mine["home"], mine[str(house.anna.id)]}
    assert set(offered(house, "Ben")) == {"Regen ab 15:00.", mine["home"]}
    assert offered(house, "Gast") == ["Regen ab 15:00."]    # a friend does not live here
    assert offered(house) == ["Regen ab 15:00."]


def test_what_was_opened_lately_is_for_those_who_live_here(house):
    house.briefing.configure(history=True)
    house.house.append(fact("Haustür: 4-mal offen", "history"))
    prepare(house, [], [line("Die Haustür war 4-mal offen.", 1)])
    assert "4-mal" not in house.requests[0]
    assert offered(house, "Ben") and not offered(house, "Gast") and not offered(house)
    house.briefing.configure(history=False)
    assert not offered(house, "Ben")


def test_lines_without_facts_secrets_and_repeats_are_left_out(house):
    prepare(house, [
        line("Ohne Beleg."), line("Falsche Nummer.", 9), line("Das WLAN-Passwort ist abc123", 1),
        line("Schon vorbei.", 1, until="2020-01-01 10:00"),
        line("Die Tür ist offen.", 1), line("die Tür ist offen.", 1), "Unsinn",
        *(line(f"Zeile {n}", "[2]") for n in range(9))])
    texts = [entry["text"] for entry in house.briefing.lines()]
    assert texts == ["Die Tür ist offen.", *(f"Zeile {n}" for n in range(5))]


def test_a_line_ends_with_the_first_of_its_facts(house):
    now = time.time()
    house.house = [fact("10:30 Zahnarzt", "calendar", until=now + 600), fact("Regen", "weather")]
    far = (datetime.now() + timedelta(days=9)).isoformat(" ", "minutes")
    soon = (datetime.now() + timedelta(hours=2)).isoformat(" ", "minutes")
    prepare(house, [line("A", 1, 2, until=soon), line("B", 2, until=far), line("C", 2)])
    ends = {entry["text"]: entry["until"] - now for entry in house.briefing.lines()}
    assert 595 < ends["A"] < 605
    assert ends["B"] <= bm.GOOD_FOR_AT_MOST + 5
    assert ends["C"] <= bm.GOOD_FOR_SECONDS + 5
    assert not house.briefing.lines(now + 2 * bm.GOOD_FOR_AT_MOST)


def test_tomorrow_only_means_tomorrow_until_midnight(house):
    now = time.time()
    later = (datetime.now() + timedelta(hours=40)).isoformat(" ", "minutes")
    house.house = [fact("Müllabfuhr", "calendar", until=now + 60 * 3600)]
    prepare(house, [line("Die Biotonne wird morgen geleert.", 1, until=later),
                    line("Am Morgen kommt die Müllabfuhr.", 1, until=later)])
    tomorrow, morning = (entry["until"] for entry in house.briefing.lines())
    assert datetime.fromtimestamp(tomorrow).strftime("%H:%M") == "00:00"
    assert now < tomorrow < morning


def test_the_ai_is_only_asked_again_when_something_changed(house):
    prepare(house, [line("Regen ab 15:00.", 2)])
    assert prepare(house)["asked"] == 0 and offered(house)
    assert prepare(house, [line("Neu.", 2)], again=True)["asked"] == 1
    house.house[0]["text"] = "Flur, Haustür: zu"
    assert prepare(house, [])["asked"] == 1
    assert not offered(house)


def test_a_failure_keeps_what_was_there_and_waits_before_the_next_try(house):
    prepare(house, [line("Regen ab 15:00.", 2)])
    for failure in (RuntimeError("busy"), "kein JSON"):
        with pytest.raises(RuntimeError):
            prepare(house, failure, again=True)
        assert offered(house) == ["Regen ab 15:00."]
    assert house.briefing.status()["last"]["error"]
    assert not house.briefing.due()
    assert house.briefing.due(time.time() + bm.RETRY_SECONDS + 5)


def test_it_is_prepared_at_fixed_hours(house):
    briefing = house.briefing
    briefing.configure(times=2)
    assert briefing.due()               # never so far
    today = datetime.now().replace(minute=30, second=0, microsecond=0)

    def at(hour, days=0):
        return (today.replace(hour=hour) + timedelta(days=days)).timestamp()

    briefing._set("last", json.dumps({"at": at(5)}))
    assert not briefing.due(at(15)) and briefing.due(at(16))
    briefing._set("last", json.dumps({"at": at(16)}))
    assert not briefing.due(at(4, 1)) and briefing.due(at(5, 1))
    briefing.configure(enabled=False)
    assert not briefing.due(at(5, 1)) and not briefing.lines()


def test_a_source_that_is_changed_or_left_out_takes_its_lines_along(house):
    anna = str(house.anna.id)
    house.briefing.set_source(CALENDAR, anna)
    house.house.append(fact("10:30 Zahnarzt", "calendar", CALENDAR))
    prepare(house, [line("Regen.", 2)], [line("Zahnarzt um 10:30.", 1)])
    assert "Zahnarzt um 10:30." in offered(house, "Anna")
    house.briefing.set_source(CALENDAR, None)
    assert offered(house, "Anna") == ["Regen."]
    with pytest.raises(ValueError):
        house.briefing.set_source(CALENDAR, "999")


def test_a_person_who_is_gone_takes_their_sources_along(house):
    house.briefing.set_source(CALENDAR, str(house.ben.id))
    house.speakers.delete_speaker(house.ben.id)
    assert house.briefing.sources == {}


def test_a_backup_gives_a_calendar_back_to_the_same_person(house, client):
    house.briefing.set_source(CALENDAR, str(house.anna.id))
    house.briefing.set_source("calendar.ben", str(house.ben.id))
    house.briefing.set_source(LIST, "home")
    prepare(house, [line("Regen.", 1)])
    archive = client.get("/api/backup").content
    for name in ("Anna", "Ben"):
        house.speakers.delete_speaker(house.speakers.get_speaker_by_name(name).id)
    done = client.post("/api/backup/restore", files={"file": ("b.zip", archive)}).json()
    assert done["ok"] and not done["errors"], done
    now = {name: str(house.speakers.get_speaker_by_name(name).id) for name in ("Anna", "Ben")}
    assert str(house.anna.id) not in now.values()
    assert house.briefing.sources == {CALENDAR: now["Anna"], "calendar.ben": now["Ben"], LIST: "home"}
    assert house.briefing.lines() == []

    house.briefing.restored({})         # a backup that does not say who was who
    assert house.briefing.sources == {LIST: "home"}


def test_it_works_without_the_memory_and_the_room_is_a_switch_of_its_own(house):
    prepare(house, [line("Regen ab 15:00.", 2)])
    house.memory.configure(enabled=False)
    house.briefing.configure(room=True)
    hear(house, "Anna")
    told = house.memory.context(satellite_id=KITCHEN, agent=AGENT)
    assert told["enabled"] is False and told["room"] and told["briefing"]["lines"]
    # A reminder that is due is for somebody, but nobody stands anywhere.
    assert not house.memory.context(agent=AGENT, on_behalf_of="Anna")["room"]


def test_what_an_automation_reads(house, client):
    house.briefing.set_source(CALENDAR, str(house.anna.id))
    house.house.append(fact("10:30 Zahnarzt", "calendar", CALENDAR))
    prepare(house, [line("Regen.", 2)], [line("Zahnarzt um 10:30.", 1)])
    read = lambda who: [  # noqa: E731
        entry["text"] for entry in client.post("/api/briefing/read", json={"speaker": who}).json()["lines"]]
    assert read(None) == ["Regen."] == read("Ben") == read("Niemand")
    assert read("Anna") == ["Regen.", "Zahnarzt um 10:30."]


def test_the_page(house, client):
    async def choices():
        return [{"id": CALENDAR, "name": "Anna"}]

    async def find(wanted):
        return [{"id": "sensor.washer", "name": f"Waschmaschine {wanted}"}]

    async def names(entities):
        return {"sensor.washer": "Waschmaschine"}

    house.ha.briefing_choices, house.ha.find_entities, house.ha.entity_names = choices, find, names
    put = lambda **body: client.put("/api/briefing/source", json=body)  # noqa: E731
    assert put(entity_id="sensor.washer", audience="all").json()["sources"] == {"sensor.washer": "all"}
    assert put(entity_id="sensor.washer", audience="nobody").status_code == 422
    assert put(entity_id="'; drop", audience="all").status_code == 422
    assert client.get("/api/briefing/choices").json() == {
        "reachable": True, "choices": [{"id": CALENDAR, "name": "Anna"}],
        "others": [{"id": "sensor.washer", "name": "Waschmaschine"}]}
    assert client.get("/api/briefing/find?q=wa").json()["found"]
    assert client.patch("/api/briefing/settings", json={"times": 3}).status_code == 422
    status = client.patch("/api/briefing/settings", json={"wish": "Lüften  nicht\nvergessen", "times": 8})
    assert status.json()["wish"] == "Lüften nicht vergessen"

    house.replies = [[line("Regen.", 2)]]
    made = client.post("/api/briefing/run").json()
    assert "Lüften nicht vergessen" in house.requests[-1]
    assert [entry["text"] for entry in made["lines"]] == ["Regen."]
    path = f"/api/briefing/lines/{made['lines'][0]['id']}"
    assert client.delete(path).json()["lines"] == [] and client.delete(path).status_code == 404
    client.patch("/api/briefing/settings", json={"enabled": False})
    assert client.post("/api/briefing/run").status_code == 409
