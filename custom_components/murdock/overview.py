"""The house in words: what an assistant reads before it answers.

Two readers. An agent's prompt gets a few lines about the room somebody is
talking in, and the most telling things from the other rooms. Murdock's own
AI gets a longer list of facts to prepare a briefing from.

Everything here works on :class:`Thing`, which ``house.py`` fills from Home
Assistant. No Home Assistant imports: this is tested without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence

#: Domains worth a word. Scenes, buttons and helpers say nothing about now.
DOMAINS = (
    "alarm_control_panel", "binary_sensor", "climate", "cover", "fan", "humidifier",
    "lawn_mower", "light", "lock", "media_player", "sensor", "switch", "vacuum",
    "valve", "water_heater",
)
OPENINGS = ("door", "garage_door", "opening", "window")
#: Sensors that say "on" when something needs attention.
ALARMS = ("battery", "carbon_monoxide", "cold", "gas", "heat", "moisture", "problem",
          "safety", "smoke", "tamper")
#: What somebody asks about in a room.
AIR = ("temperature", "humidity", "carbon_dioxide", "pm25", "pm10", "aqi",
       "volatile_organic_compounds")
_NOTHING = ("unavailable", "unknown", "")
_RUNS = ("fan", "humidifier", "switch")
_AT_REST = {"vacuum": ("docked", "idle"), "lawn_mower": ("docked",)}

#: The longest overview in a prompt, in characters. About four to a token.
MAX_ROOM = 650
MAX_ELSEWHERE = 350
#: And the longest list of facts for the AI.
MAX_FACTS = 7000

_WEEKDAYS = ("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")


@dataclass(frozen=True)
class Thing:
    """An entity as people talk about it."""

    entity_id: str
    name: str
    area: Optional[str]
    state: str                          # as Home Assistant stores it
    words: str                          # as somebody would say it
    device_class: Optional[str] = None
    group: bool = False                 # stands for other lights
    changed: Optional[datetime] = None  # local time

    @property
    def domain(self) -> str:
        return self.entity_id.partition(".")[0]

    @property
    def known(self) -> bool:
        return self.state not in _NOTHING


@dataclass
class Fact:
    """Something the AI may use, and how long it stays true."""

    kind: str                                   # state, weather, calendar, list, person, history
    text: str
    source: Optional[str] = None                # the entity somebody chose for the briefing
    holds: dict[str, str] = field(default_factory=dict)  # true while these stay as they are
    until: Optional[float] = None

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "text": self.text, "source": self.source,
                "while": self.holds, "until": self.until}


# --- Words ---------------------------------------------------------------------


def number(value: float) -> str:
    """A reading the way it is said aloud."""
    digits = 0 if abs(value) >= 100 or float(value).is_integer() else 1
    return f"{value:.{digits}f}".replace(".", ",")


def moment(when: datetime, now: datetime) -> str:
    """A point in time, as short as it can be without doubt."""
    days = (when.date() - now.date()).days
    clock = f"{when:%H:%M}"
    if days == 0:
        return clock
    if days in (-1, 1):
        return f"{'gestern' if days < 0 else 'morgen'} {clock}"
    return f"{_WEEKDAYS[when.weekday()]} {when:%d.%m.} {clock}"


def since(when: Optional[datetime], now: datetime) -> str:
    if when is None:
        return ""
    days = (now.date() - when.date()).days
    return f", seit {days} Tagen" if days > 2 else f", seit {moment(when, now)}"


def _called(thing: Thing, area: Optional[str]) -> str:
    """Its name without the room, which the reader knows already."""
    if area and thing.name.casefold().startswith(area.casefold() + " "):
        return thing.name[len(area):].strip()
    return thing.name


def _listed(names: Iterable[str], most: int) -> str:
    names = list(dict.fromkeys(names))
    more = len(names) - most
    return ", ".join(names[:most]) + (f" und {more} weitere" if more > 0 else "")


def _lights(things: Iterable[Thing]) -> list[Thing]:
    """Single lamps; groups only where there is nothing else."""
    lights = [t for t in things if t.domain == "light"]
    return [t for t in lights if not t.group] or lights


def _is_opening(thing: Thing) -> bool:
    return thing.domain == "binary_sensor" and thing.device_class in OPENINGS


def _runs(thing: Thing) -> bool:
    if thing.domain in _RUNS:
        return thing.state == "on"
    return thing.domain in _AT_REST and thing.state not in _AT_REST[thing.domain]


def _within(lines: Iterable[str], room: int) -> list[str]:
    chosen = []
    for line in lines:
        room -= len(line) + 1
        if room < 0:
            break
        chosen.append(line)
    return chosen


# --- The room, for a prompt --------------------------------------------------------


def _room(here: Sequence[Thing], area: str) -> Iterable[str]:
    lights = _lights(here)
    if lights:
        on = [_called(t, area) for t in lights if t.state == "on"]
        off = len(lights) - len(on)
        yield (f"- Licht an: {_listed(on, 8)}" + (f" ({off} aus)" if off else "")
               if on else "- Licht: aus")
    for thing in here:
        if thing.domain in ("alarm_control_panel", "climate", "cover", "lock", "valve",
                            "water_heater") or _is_opening(thing):
            yield f"- {_called(thing, area)}: {thing.words}"
    for thing in here:
        if (thing.domain == "media_player" and thing.state == "playing") or (
                thing.domain == "binary_sensor" and thing.device_class in ALARMS
                and thing.state == "on") or (thing.domain in _AT_REST and _runs(thing)):
            yield f"- {_called(thing, area)}: {thing.words}"
    if air := [f"{_called(t, area)} {t.words}" for t in here
               if t.domain == "sensor" and t.device_class in AIR]:
        yield f"- {_listed(air, 6)}"
    if on := [_called(t, area) for t in here if t.domain in _RUNS and _runs(t)]:
        yield f"- Eingeschaltet: {_listed(on, 6)}"


def _elsewhere(there: Sequence[Thing]) -> Iterable[str]:
    def places(things: Iterable[Thing]) -> list[str]:
        return [t.area or t.name for t in things]

    if lit := places(t for t in there if t.domain == "light" and t.state == "on"):
        yield f"Licht an in {_listed(lit, 8)}"
    ways = [t for t in there if _is_opening(t) or t.domain == "lock"]
    if ajar := [t for t in ways if t.state in ("on", "open", "opening", "unlocked", "jammed")]:
        yield _listed((f"{t.name} {t.words.lower()}" for t in ajar), 6)
    if shut := [t for t in ways if t not in ajar]:
        yield _listed((f"{t.name} {t.words.lower()}" for t in shut), 4)
    if busy := [t for t in there if t.domain in _AT_REST and _runs(t)]:
        yield _listed((f"{t.name}: {t.words}" for t in busy), 2)
    if alarms := [t for t in there if t.domain == "binary_sensor"
                  and t.device_class in ALARMS and t.state == "on"]:
        yield _listed((f"{t.name}: {t.words}" for t in alarms), 3)


def overview(things: Iterable[Thing], area: Optional[str], now: datetime) -> str:
    """The lines for a prompt; empty when there is nothing to say."""
    things = [t for t in things if t.known]
    here = [t for t in things if area and t.area == area]
    there = [t for t in things if not area or t.area != area]
    parts = []
    if room := _within(_room(here, area or ""), MAX_ROOM):
        parts += [f"Raum {area}:", *room]
    if rest := _within(_elsewhere(there), MAX_ELSEWHERE):
        parts.append(f"{'Sonst im Haus' if room else 'Im Haus'}: {'; '.join(rest)}.")
    if not parts:
        return ""
    return "\n".join([
        f"Zustand um {now:%H:%M} Uhr, gerade nachgesehen:", *parts,
        "Fragen dazu beantworte direkt daraus, ohne GetLiveContext. Sieh nur nach, was hier "
        "fehlt oder sich seitdem geändert haben kann. Zähl nichts ungefragt auf."])


# --- Facts, for the briefing ----------------------------------------------------------


def state_facts(things: Iterable[Thing], now: datetime) -> list[Fact]:
    """What is worth knowing about the house right now."""
    things = [t for t in things if t.known]
    facts = []

    def single(thing: Thing, with_time: bool = True) -> Fact:
        place = f"{thing.area}, " if thing.area and thing.area != thing.name else ""
        return Fact(
            "state", f"{place}{_called(thing, thing.area)}: {thing.words}"
            f"{since(thing.changed, now) if with_time else ''}",
            holds={thing.entity_id: thing.state})

    for thing in things:
        if thing.domain == "binary_sensor" and thing.device_class in ALARMS:
            if thing.state == "on":
                facts.append(single(thing))
        elif thing.domain in ("alarm_control_panel", "lock", "valve") or _is_opening(thing):
            facts.append(single(thing))
    lit: dict[str, list[Thing]] = {}
    for thing in _lights(things):
        if thing.state == "on":
            lit.setdefault(thing.area or thing.name, []).append(thing)
    for place, lamps in lit.items():
        oldest = min((t.changed for t in lamps if t.changed), default=None)
        facts.append(Fact(
            "state", f"{place}, Licht an: {_listed((_called(t, place) for t in lamps), 5)}"
            f"{since(oldest, now)}", holds={t.entity_id: t.state for t in lamps}))
    for thing in things:
        if thing.domain in ("climate", "cover", "water_heater") or _runs(thing):
            facts.append(single(thing))
    facts += [single(t, with_time=False) for t in things if t.domain == "sensor"]
    return facts


def chosen_fact(thing: Thing, now: datetime) -> Fact:
    """A single entity somebody picked for the briefing."""
    sensor = thing.domain == "sensor"
    return Fact(
        "person" if thing.domain == "person" else "state",
        f"{thing.name}: {thing.words}{'' if sensor else since(thing.changed, now)}",
        source=thing.entity_id, holds={thing.entity_id: thing.state})


def _when(value: Any, zone: Any) -> tuple[Optional[datetime], bool]:
    """A calendar's date or time in local time, and whether it is a whole day."""
    text = str(value or "")
    try:
        if len(text) == 10:
            day = date.fromisoformat(text)
            return datetime(day.year, day.month, day.day, tzinfo=zone), True
        at = datetime.fromisoformat(text)
    except ValueError:
        return None, False
    return (at.astimezone(zone) if at.tzinfo else at.replace(tzinfo=zone)), False


def _short(text: Any, limit: int) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[:limit - 1].rstrip() + "…"


def calendar_facts(
    source: str, name: str, events: Iterable[Mapping[str, Any]], now: datetime, most: int = 12,
) -> list[Fact]:
    facts = []
    for event in list(events)[:most]:
        start, whole_day = _when(event.get("start"), now.tzinfo)
        end, _ = _when(event.get("end"), now.tzinfo)
        if start is None or not event.get("summary"):
            continue
        if whole_day:
            days = (start.date() - now.date()).days
            when = ("heute" if days <= 0 else "morgen" if days == 1
                    else f"{_WEEKDAYS[start.weekday()]} {start:%d.%m.}") + ", ganztägig"
        else:
            when = moment(start, now) + (
                f" bis {end:%H:%M}" if end and end.date() == start.date() else "")
        place = f", Ort: {_short(event['location'], 60)}" if event.get("location") else ""
        facts.append(Fact("calendar", f"{name}, {when}: {_short(event['summary'], 100)}{place}",
                          source=source, until=end.timestamp() if end else None))
    return facts


def list_fact(
    source: str, name: str, items: Iterable[Mapping[str, Any]], now: datetime,
    state: Optional[str] = None, most: int = 10,
) -> Optional[Fact]:
    """What is still open on a list. Its ``state`` is the number of open
    items, which tells when something was added or done."""
    words = []
    for item in items:
        if item.get("status", "needs_action") != "needs_action" or not item.get("summary"):
            continue
        due, whole_day = _when(item.get("due"), now.tzinfo)
        by = (f" (bis {due:%d.%m.}{'' if whole_day else f' {due:%H:%M}'})") if due else ""
        words.append(_short(item["summary"], 80) + by)
    if not words:
        return None
    return Fact("list", f"Liste {name}, offen: {_listed(words, most)}", source=source,
                holds={source: state} if state else {})


def weather_facts(
    name: str, current: str, hourly: Iterable[Mapping[str, Any]],
    daily: Iterable[Mapping[str, Any]], now: datetime,
    condition: Any = lambda word: word,
) -> list[Fact]:
    """The weather now, the next hours in steps of three, and two days."""
    facts = [Fact("weather", f"Wetter jetzt ({name}): {current}",
                  until=(now + timedelta(hours=3)).timestamp())]

    def rain(entry: Mapping[str, Any]) -> str:
        chance, amount = entry.get("precipitation_probability"), entry.get("precipitation")
        words = f" {number(chance)} %" if chance else ""
        return words + (f" {number(amount)} mm" if amount else "")

    def wind(entry: Mapping[str, Any]) -> str:
        speed = entry.get("wind_gust_speed") or entry.get("wind_speed")
        return f", Wind {number(speed)}" if speed and speed >= 40 else ""

    steps, last = [], None
    for entry in hourly:
        at, _ = _when(entry.get("datetime"), now.tzinfo)
        if at is None or at < now - timedelta(hours=1) or at > now + timedelta(hours=21):
            continue
        if last is not None and at - last < timedelta(hours=3):
            continue
        last = at
        warm = entry.get("temperature")
        steps.append(f"{moment(at, now)} {number(warm) + ' °C ' if warm is not None else ''}"
                     f"{condition(entry.get('condition'))}{rain(entry)}{wind(entry)}")
    if steps:
        facts.append(Fact("weather", "Vorhersage: " + "; ".join(steps),
                          until=(last + timedelta(hours=3)).timestamp()))
    days = []
    for entry in list(daily)[:3]:
        at, _ = _when(entry.get("datetime"), now.tzinfo)
        if at is None or at.date() < now.date():
            continue
        ahead = (at.date() - now.date()).days
        low, high = entry.get("templow"), entry.get("temperature")
        warm = " bis ".join(number(v) for v in (low, high) if v is not None)
        days.append(f"{('heute', 'morgen')[ahead] if ahead < 2 else _WEEKDAYS[at.weekday()]} "
                    f"{warm + ' °C ' if warm else ''}{condition(entry.get('condition'))}"
                    f"{rain(entry)}")
    if days:
        facts.append(Fact("weather", "Tage: " + "; ".join(days)))
    return facts


def history_fact(
    thing: Thing, changes: Sequence[tuple[datetime, str]], now: datetime,
) -> Optional[Fact]:
    """How often something was opened, unlocked or started lately.
    ``changes`` are the states with the time each began, oldest first."""
    if thing.domain in _AT_REST:
        active, verb = (lambda s: s not in _AT_REST[thing.domain] and s not in _NOTHING), "unterwegs"
    elif thing.domain == "lock":
        active, verb = (lambda s: s == "unlocked"), "aufgeschlossen"
    else:
        active, verb = (lambda s: s in ("on", "open", "opening")), "offen"
    spans: list[list[Optional[datetime]]] = []
    was = False
    for index, (at, state) in enumerate(changes):
        is_on = active(state)
        if is_on and not was:
            # Already so when the time looked at began: not one more time.
            if index:
                spans.append([at, None])
        elif was and not is_on and spans and spans[-1][1] is None:
            spans[-1][1] = at
        was = is_on
    if not spans:
        return None
    begun, ended = spans[-1]
    last = f"zuletzt {moment(begun, now)}" + (
        f" bis {ended:%H:%M}" if ended and (ended - begun) >= timedelta(minutes=1) else "")
    place = f"{thing.area}, " if thing.area and thing.area != thing.name else ""
    return Fact("history", f"{place}{_called(thing, thing.area)}: in den letzten Stunden "
                           f"{len(spans)}-mal {verb}, {last}")


def that_fit(facts: Iterable[Fact], room: int = MAX_FACTS) -> list[Fact]:
    """The facts that go into one answer. Chosen ones come first: somebody
    wanted them, while the rest is only what happens to be there."""
    chosen = []
    for fact in sorted(facts, key=lambda f: f.source is None):
        room -= len(fact.text) + 8
        if room < 0:
            break
        chosen.append(fact)
    return chosen


# --- Is it still true? --------------------------------------------------------------------


def still_holds(entity_id: str, then: str, state: Optional[str]) -> bool:
    """Whether a line written while something was ``then`` still fits. A
    reading may move a little, everything else has to be the same."""
    if state is None or state in _NOTHING:
        return False
    if not entity_id.startswith("sensor."):
        return state == then
    try:
        before, after = float(then), float(state)
    except ValueError:
        return state == then
    return abs(after - before) <= max(1.0, abs(before) * 0.1)


def briefing_lines(
    lines: Iterable[Mapping[str, Any]], state_of: Any,
) -> list[str]:
    """The prepared lines that are still true. ``state_of`` gives an
    entity's state now, or None."""
    return [line["text"] for line in lines if all(
        still_holds(entity_id, then, state_of(entity_id))
        for entity_id, then in (line.get("while") or {}).items())]
