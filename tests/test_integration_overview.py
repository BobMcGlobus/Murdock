"""The house in words: what an agent reads, and what the briefing is made from.

Loaded by path, like the other integration tests: no Home Assistant here.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from datetime import datetime, timedelta, timezone

_PATH = (pathlib.Path(__file__).resolve().parent.parent
         / "custom_components" / "murdock" / "overview.py")
_SPEC = importlib.util.spec_from_file_location("murdock_overview", _PATH)
ov = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ov
_SPEC.loader.exec_module(ov)

NOW = datetime(2027, 3, 4, 14, 30, tzinfo=timezone.utc)     # a Thursday


def thing(entity_id, state, words=None, name=None, area=None, **more):
    return ov.Thing(entity_id, name or entity_id.partition(".")[2], area, state,
                    words or state, **more)


SOFA = thing("light.sofa", "on", "An", "Wohnzimmer Sofa", "Wohnzimmer")
CEILING = thing("light.ceiling", "off", "Aus", "Decke", "Wohnzimmer")
ALL = thing("light.all", "on", "An", "Alle Lampen", "Wohnzimmer", group=True)
DOOR = thing("binary_sensor.door", "on", "Geöffnet", "Haustür", "Flur", device_class="door",
             changed=NOW - timedelta(hours=2))
CO2 = thing("sensor.co2", "900", "900 ppm", "CO2", "Wohnzimmer", device_class="carbon_dioxide")


def test_the_room_comes_first_and_the_rest_in_short():
    text = ov.overview([SOFA, CEILING, ALL, DOOR, CO2], "Wohnzimmer", NOW)
    room, _, rest = text.partition("Sonst im Haus: ")
    assert "um 14:30 Uhr" in room and "- Licht an: Sofa (1 aus)" in room
    assert "- CO2 900 ppm" in room and "Haustür" not in room
    assert rest.startswith("Haustür geöffnet.")


def test_without_a_room_or_anything_to_say():
    assert "Im Haus: Licht an in Wohnzimmer" in ov.overview([SOFA], None, NOW)
    assert ov.overview([], "Wohnzimmer", NOW) == ""
    assert ov.overview([thing("light.x", "unavailable", area="Bad")], "Bad", NOW) == ""


def test_a_full_house_stays_short():
    many = [thing(f"{domain}.{n}", state, "x" * 30, f"Ding Nummer {n}", f"Raum {n % 9}", device_class=kind)
            for n in range(400) for domain, state, kind in (
                ("light", "on", None), ("binary_sensor", "on", "window"), ("cover", "open", None))]
    assert len(ov.overview(many, "Raum 1", NOW)) < ov.MAX_ROOM + ov.MAX_ELSEWHERE + 400
    assert sum(len(f.text) for f in ov.that_fit(ov.state_facts(many, NOW))) <= ov.MAX_FACTS


def test_facts_name_what_they_hang_on():
    facts = {f.text: f for f in ov.state_facts([SOFA, CEILING, ALL, DOOR], NOW)}
    door = facts["Flur, Haustür: Geöffnet, seit 12:30"]
    assert door.holds == {"binary_sensor.door": "on"}
    assert facts["Wohnzimmer, Licht an: Sofa"].holds == {"light.sofa": "on"}
    assert len(facts) == 2      # lamps that are off say nothing


def test_what_somebody_chose_goes_in_first():
    chosen = ov.Fact("calendar", "x" * 50, source="calendar.a")
    facts = [ov.Fact("state", "y" * 50), chosen]
    assert ov.that_fit(facts, room=60) == [chosen]


def test_appointments():
    events = [
        {"start": "2027-03-04T16:00:00+00:00", "end": "2027-03-04T17:00:00+00:00",
         "summary": "Arzt\nBitte nüchtern", "location": "Ring 4"},
        {"start": "2027-03-05", "end": "2027-03-06", "summary": "Müll"},
        {"start": "morgens", "summary": "kaputt"}, {"start": "2027-03-04"}]
    first, second = ov.calendar_facts("calendar.a", "Anna", events, NOW)
    assert first.text == "Anna, 16:00 bis 17:00: Arzt Bitte nüchtern, Ort: Ring 4"
    assert first.until == datetime(2027, 3, 4, 17, tzinfo=timezone.utc).timestamp()
    assert second.text == "Anna, morgen, ganztägig: Müll" and second.source == "calendar.a"


def test_a_list_changes_with_its_items():
    items = [{"summary": "Milch"}, {"summary": "Brot", "status": "completed"},
             {"summary": "Steuer", "due": "2027-03-10"}]
    fact = ov.list_fact("todo.x", "Heute", items, NOW, "2")
    assert fact.text == "Liste Heute, offen: Milch, Steuer (bis 10.03.)"
    assert fact.holds == {"todo.x": "2"}
    assert ov.list_fact("todo.x", "Heute", items[1:2], NOW, "0") is None


def test_the_weather_in_steps():
    hourly = [{"datetime": (NOW + timedelta(hours=h)).isoformat(), "condition": "rainy" if h > 2 else "sunny",
               "temperature": 8.24, "precipitation_probability": 70 if h > 2 else 0} for h in range(-4, 40)]
    daily = [{"datetime": "2027-03-04", "condition": "rainy", "temperature": 9, "templow": 2}]
    now, ahead, days = ov.weather_facts("Zuhause", "Sonnig", hourly, daily, NOW, {"rainy": "Regen", "sunny": "Sonne"}.get)
    assert ahead.text.count(";") == 7 and "19:30 8,2 °C Regen 70 %" in ahead.text
    assert days.text == "Tage: heute 2 bis 9 °C Regen"
    assert not any(f.holds for f in (now, ahead, days))


def test_looking_back():
    at = lambda h: NOW - timedelta(hours=h)     # noqa: E731
    fact = ov.history_fact(DOOR, [(at(12), "on"), (at(11), "off"), (at(5), "on"), (at(4.5), "off"),
                                  (at(3), "on"), (at(2.9), "unavailable"), (at(2), "off")], NOW)
    # Open when the time looked at began: nobody opened it then.
    assert "2-mal offen, zuletzt 11:30" in fact.text
    assert ov.history_fact(DOOR, [(at(12), "off")], NOW) is None


def test_a_line_is_told_as_long_as_it_is_true():
    lines = [{"text": "Tür offen", "while": {"binary_sensor.door": "on"}},
             {"text": "Stickig", "while": {"sensor.co2": "1400"}},
             {"text": "Milch fehlt", "while": {"todo.x": "1"}}, {"text": "Regen"}]
    told = lambda **now: ov.briefing_lines(     # noqa: E731
        lines, {"binary_sensor.door": "on", "sensor.co2": "1400", "todo.x": "1", **now}.get)
    assert told() == ["Tür offen", "Stickig", "Milch fehlt", "Regen"]
    assert told(**{"sensor.co2": "1330"})[1] == "Stickig"     # a reading may move a little
    assert told(**{"sensor.co2": "700", "binary_sensor.door": "off", "todo.x": "2"}) == ["Regen"]
    assert told(**{"binary_sensor.door": None, "sensor.co2": "unavailable"}) == ["Milch fehlt", "Regen"]
