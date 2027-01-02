"""What Home Assistant knows about the house, for the assistants.

Only what is exposed to voice assistants is ever used by itself: that is
where the owner has already decided what an assistant may know. Calendars,
lists, people and further sensors are added one by one in Murdock.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Iterable

from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.core import callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)
from homeassistant.helpers.translation import async_translate_state
from homeassistant.util import dt as dt_util

from . import overview

if TYPE_CHECKING:
    from homeassistant.core import Context, HomeAssistant, State

_LOGGER = logging.getLogger(__name__)

_CONVERSATION = "conversation"
#: How far the briefing looks ahead and back.
_AHEAD = timedelta(hours=36)
_BACK = timedelta(hours=12)
#: When Home Assistant starts, every state is new. Since when a door is open
#: is not known then.
_LOADED = dt_util.utcnow()
_SETTLING = timedelta(minutes=5)


def _reading(state: State, translated: str) -> str:
    """A sensor's value with its unit."""
    unit = state.attributes.get("unit_of_measurement")
    if state.attributes.get("device_class") == "timestamp":
        when = dt_util.parse_datetime(state.state)
        return (overview.moment(dt_util.as_local(when), dt_util.now()) + " Uhr"
                if when else translated)
    try:
        value = overview.number(float(state.state))
    except ValueError:
        return translated[:120]
    return f"{value} {unit}" if unit else value


def _in_words(hass: HomeAssistant, state: State, entry: Any) -> str:
    """A state as somebody would say it, in Home Assistant's language."""
    attributes, domain = state.attributes, state.domain
    device_class = attributes.get("device_class")

    def translate(value: str) -> str:
        return async_translate_state(
            hass, value, domain, entry.platform if entry else None,
            entry.translation_key if entry else None, device_class)

    words = translate(state.state)
    if domain == "sensor":
        return _reading(state, words)
    if domain == "person":
        # Zones carry their own name, "home" and "not_home" are translated.
        return words
    if domain == "cover":
        position = attributes.get("current_position")
        return f"{position} % offen" if position and position < 100 else words
    if domain in ("climate", "water_heater"):
        unit = hass.config.units.temperature_unit
        now, target = attributes.get("current_temperature"), attributes.get("temperature")
        if now is not None:
            words += f", {overview.number(float(now))} {unit}"
        if target is not None and state.state != "off":
            words += f", Ziel {overview.number(float(target))} {unit}"
        return words
    if domain == "media_player":
        plays = [str(attributes[key]) for key in ("media_title", "media_artist", "app_name")
                 if attributes.get(key)][:2]
        # In quotation marks: a title is somebody else's text.
        return f"{words}, „{' – '.join(plays)[:100]}“" if plays else words
    return words


@callback
def _thing(hass: HomeAssistant, state: State) -> overview.Thing:
    entry = er.async_get(hass).async_get(state.entity_id)
    area_id = entry.area_id if entry else None
    if entry and area_id is None and entry.device_id:
        device = dr.async_get(hass).async_get(entry.device_id)
        area_id = device.area_id if device else None
    area = ar.async_get(hass).async_get_area(area_id) if area_id else None
    attributes = state.attributes
    return overview.Thing(
        entity_id=state.entity_id, name=state.name, area=area.name if area else None,
        # A title may bring its own line breaks.
        state=state.state, words=" ".join(_in_words(hass, state, entry).split()),
        device_class=attributes.get("device_class"),
        group=bool(attributes.get("entity_id") or attributes.get("is_hue_group")),
        changed=(dt_util.as_local(state.last_changed)
                 if state.last_changed > _LOADED + _SETTLING else None))


@callback
def exposed_things(hass: HomeAssistant) -> list[overview.Thing]:
    """Everything a voice assistant may know of, by name."""
    found = []
    for state in hass.states.async_all(overview.DOMAINS):
        if state.state in ("unavailable", "unknown"):
            continue
        try:
            if async_should_expose(hass, _CONVERSATION, state.entity_id):
                found.append(_thing(hass, state))
        except Exception:  # one odd entity must not cost the whole overview
            _LOGGER.debug("Left out %s", state.entity_id, exc_info=True)
    return sorted(found, key=lambda t: t.name.casefold())


@callback
def room_overview(hass: HomeAssistant, device_id: str | None) -> str:
    """What is going on around a device, for an agent's prompt."""
    return _overview(hass, device_id, exposed_things(hass))


@callback
def room_scene(hass: HomeAssistant, device_id: str | None) -> str:
    """The same without the time and the readings, which always move: when
    this differs, the prompt of a running conversation is out of date."""
    text = _overview(hass, device_id, [t for t in exposed_things(hass) if t.domain != "sensor"])
    return text.partition("\n")[2]


def _overview(hass: HomeAssistant, device_id: str | None, things: list[overview.Thing]) -> str:
    device = dr.async_get(hass).async_get(device_id) if device_id else None
    area = (ar.async_get(hass).async_get_area(device.area_id)
            if device and device.area_id else None)
    return overview.overview(things, area.name if area else None, dt_util.now())


@callback
def lines_that_hold(hass: HomeAssistant, briefing: dict[str, Any] | None) -> list[str]:
    """The briefing Murdock prepared, without what is no longer true."""

    def state_of(entity_id: str) -> str | None:
        state = hass.states.get(entity_id)
        return state.state if state else None

    return overview.briefing_lines((briefing or {}).get("lines") or [], state_of)


@callback
def prepared_lines(hass: HomeAssistant, briefing: dict[str, Any] | None) -> str:
    """The same for an agent's prompt."""
    lines = lines_that_hold(hass, briefing)
    if not lines:
        return ""
    return "\n".join([briefing.get("intro") or "Briefing:", *(f"- {line}" for line in lines)])


# --- Facts for the briefing -------------------------------------------------------


async def _ask(
    hass: HomeAssistant, context: Context, domain: str, service: str, entity_id: str,
    **data: Any,
) -> dict[str, Any]:
    """An action's answer about one entity."""
    answer = await hass.services.async_call(
        domain, service, {"entity_id": entity_id, **data},
        blocking=True, context=context, return_response=True)
    return (answer or {}).get(entity_id) or {}


async def _weather(
    hass: HomeAssistant, context: Context, state: State, chosen: bool,
) -> list[overview.Fact]:
    def condition(word: Any) -> str:
        return async_translate_state(hass, str(word or ""), "weather", None, None, None)

    forecasts = {}
    for kind in ("hourly", "daily"):
        try:
            forecasts[kind] = (await _ask(
                hass, context, "weather", "get_forecasts", state.entity_id, type=kind,
            )).get("forecast") or []
        except Exception:  # many services only offer one of the two
            forecasts[kind] = []
    warm = state.attributes.get("temperature")
    current = condition(state.state) + (
        f", {overview.number(float(warm))} {state.attributes.get('temperature_unit', '°C')}"
        if warm is not None else "")
    facts = overview.weather_facts(
        state.name, current, forecasts["hourly"], forecasts["daily"], dt_util.now(), condition)
    for fact in facts:
        fact.source = state.entity_id if chosen else None
    return facts


async def _chosen(
    hass: HomeAssistant, context: Context, entity_id: str,
) -> list[overview.Fact]:
    """The facts behind one entity somebody added to the briefing."""
    state = hass.states.get(entity_id)
    if state is None or state.state in ("unavailable",):
        return []
    now = dt_util.now()
    if state.domain == "calendar":
        found = await _ask(hass, context, "calendar", "get_events", entity_id,
                           start_date_time=now.isoformat(),
                           end_date_time=(now + _AHEAD).isoformat())
        return overview.calendar_facts(entity_id, state.name, found.get("events") or [], now)
    if state.domain == "todo":
        found = await _ask(hass, context, "todo", "get_items", entity_id,
                           status=["needs_action"])
        fact = overview.list_fact(
            entity_id, state.name, found.get("items") or [], now, state.state)
        return [fact] if fact else []
    if state.domain == "weather":
        return await _weather(hass, context, state, True)
    thing = _thing(hass, state)
    return [overview.chosen_fact(thing, now)] if thing.known else []


async def _history(
    hass: HomeAssistant, things: Iterable[overview.Thing],
) -> list[overview.Fact]:
    """What was opened, unlocked or started in the last hours."""
    watched = {t.entity_id: t for t in things
               if t.domain in ("lock", "vacuum", "lawn_mower")
               or (t.domain == "binary_sensor" and t.device_class in overview.OPENINGS)}
    if not watched or "recorder" not in hass.config.components:
        return []
    from homeassistant.components.recorder import get_instance, history

    now = dt_util.now()

    def load() -> dict[str, list[Any]]:
        return history.get_significant_states(
            hass, dt_util.as_utc(now - _BACK), None, list(watched),
            significant_changes_only=False, no_attributes=True)

    states = await get_instance(hass).async_add_executor_job(load)
    facts = [
        overview.history_fact(
            watched[entity_id],
            [(dt_util.as_local(s.last_changed), s.state) for s in changes], now)
        for entity_id, changes in states.items() if entity_id in watched]
    return [fact for fact in facts if fact]


async def async_facts(
    hass: HomeAssistant, context: Context, chosen: Iterable[str], with_history: bool,
) -> dict[str, Any]:
    """Everything a briefing can be made of, and what was asked for but
    could not be read."""
    now, chosen = dt_util.now(), list(dict.fromkeys(chosen))
    things = [t for t in exposed_things(hass) if t.entity_id not in chosen]
    facts, missing = overview.state_facts(things, now), []
    for entity_id in chosen:
        try:
            if hass.states.get(entity_id) is None:
                missing.append(entity_id)
            facts += await _chosen(hass, context, entity_id)
        except Exception as exc:  # one broken calendar must not cost the briefing
            _LOGGER.debug("No facts from %s: %r", entity_id, exc)
            missing.append(entity_id)
    if not any(entity_id.startswith("weather.") for entity_id in chosen):
        weather = next((s for s in hass.states.async_all("weather") if async_should_expose(
            hass, _CONVERSATION, s.entity_id) and s.state not in ("unavailable", "unknown")), None)
        if weather is not None:
            facts += await _weather(hass, context, weather, False)
    if with_history:
        try:
            facts += await _history(hass, things)
        except (HomeAssistantError, ValueError, KeyError) as exc:
            _LOGGER.debug("No history for the briefing: %r", exc)
    return {
        "at": now.timestamp(), "missing": missing,
        "facts": [fact.as_dict() for fact in overview.that_fit(facts)],
    }
