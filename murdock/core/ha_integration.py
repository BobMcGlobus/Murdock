"""Home Assistant REST + Event integration.

Keeps the handler loosely coupled to HA by sending fire-and-forget
requests in a background task. If HA is unreachable, failures are logged
but do not affect the Wyoming pipeline.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from typing import Optional

import httpx

from murdock.core.event_payload import build_recognition_payload

_LOGGER = logging.getLogger("murdock.ha")

# Every voice satellite and the room it stands in. A template, because no
# other REST call of Home Assistant knows the rooms.
_SATELLITES = """\
{%- set ns = namespace(found=[]) -%}
{%- for s in states.assist_satellite -%}
{%- set ns.found = ns.found + [{"id": s.entity_id, "room": area_name(s.entity_id), "device":
    device_attr(s.entity_id, "name_by_user") or device_attr(s.entity_id, "name") or s.name}] -%}
{%- endfor -%}
{{ ns.found | to_json }}"""

# Every voice satellite and its device's switches, to find the one that turns
# off the microphone. A phone (VoIP) does not listen until somebody calls.
_SATELLITE_SWITCHES = """\
{%- set ns = namespace(found=[]) -%}
{%- for s in states.assist_satellite if s.entity_id not in integration_entities("voip") -%}
{%- set sw = namespace(all={}) -%}
{%- for e in device_entities(device_id(s.entity_id) or "") if e.startswith("switch.") -%}
{%- set sw.all = dict(sw.all, **{e: states(e)}) -%}
{%- endfor -%}
{%- set ns.found = ns.found + [{"id": s.entity_id, "state": s.state, "switches": sw.all}] -%}
{%- endfor -%}
{{ ns.found | to_json }}"""


# The AI tasks, and the accounts people sign in with.
_MEMORY_CHOICES = """
{% set ns = namespace(tasks=[], users=[]) %}
{% for s in states.ai_task %}
{% set ns.tasks = ns.tasks + [{'id': s.entity_id, 'name': s.name}] %}
{% endfor %}
{% for p in states.person if p.attributes.get('user_id') %}
{% set ns.users = ns.users + [{'id': p.attributes.user_id, 'name': p.name}] %}
{% endfor %}
{{ {'tasks': ns.tasks, 'users': ns.users} | to_json }}
"""

# What can be added to the briefing as a whole.
_BRIEFING_CHOICES = """
{%- set ns = namespace(found=[]) -%}
{%- for s in states if s.domain in ("calendar", "todo", "person", "weather") -%}
{%- set ns.found = ns.found + [{"id": s.entity_id, "name": s.name}] -%}
{%- endfor -%}
{{ ns.found | to_json }}"""

# Sensors and the like, by a part of their name.
_FIND_ENTITIES = """
{%- set ns = namespace(found=[]) -%}
{%- for s in states if ns.found | length < 20 and (wanted in s.name | lower or wanted in s.entity_id)
    and s.domain in ("sensor", "binary_sensor", "switch", "input_boolean", "input_select",
    "input_number", "input_text", "input_datetime", "counter", "timer", "cover", "lock",
    "climate", "vacuum", "lawn_mower", "fan", "valve", "water_heater", "sun", "select") -%}
{%- set ns.found = ns.found + [{"id": s.entity_id, "name": s.name}] -%}
{%- endfor -%}
{{ ns.found | to_json }}"""

# The names of entities that were chosen earlier.
_NAMES = """
{%- set ns = namespace(found={}) -%}
{%- for e in wanted if states[e] -%}
{%- set ns.found = dict(ns.found, **{e: states[e].name}) -%}
{%- endfor -%}
{{ ns.found | to_json }}"""


class HomeAssistantClient:
    """Minimal HA client for setting input_text values and firing events."""

    def __init__(
        self,
        base_url: Optional[str],
        token: Optional[str],
        input_text_entity: str = "input_text.current_speaker",
        tv_entity: Optional[str] = None,
        confidence_entity: Optional[str] = None,
        distance_entity: Optional[str] = None,
        nearest_entity: Optional[str] = None,
        role_entity: Optional[str] = None,
        timeout: float = 3.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.token = token
        self.input_text_entity = input_text_entity
        self.tv_entity = tv_entity
        self.confidence_entity = confidence_entity
        self.distance_entity = distance_entity
        self.nearest_entity = nearest_entity
        self.role_entity = role_entity
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.token)

    async def reconfigure(
        self,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
        input_text_entity: Optional[str] = None,
        tv_entity: Optional[str] = None,
        confidence_entity: Optional[str] = None,
        distance_entity: Optional[str] = None,
        nearest_entity: Optional[str] = None,
        role_entity: Optional[str] = None,
    ) -> None:
        """Update connection parameters live and drop the cached client."""
        if base_url is not None:
            self.base_url = base_url.rstrip("/") if base_url else None
        if token is not None:
            self.token = token or None
        if input_text_entity is not None:
            self.input_text_entity = input_text_entity
        if tv_entity is not None:
            self.tv_entity = tv_entity if tv_entity else None
        if confidence_entity is not None:
            self.confidence_entity = confidence_entity or None
        if distance_entity is not None:
            self.distance_entity = distance_entity or None
        if nearest_entity is not None:
            self.nearest_entity = nearest_entity or None
        if role_entity is not None:
            self.role_entity = role_entity or None
        # Drop the cached httpx client so the next call picks up the new
        # base_url / token.
        await self.close()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url or "",
                headers={
                    "Authorization": f"Bearer {self.token or ''}",
                    "Content-Type": "application/json",
                },
                timeout=self.timeout,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def set_current_speaker(self, speaker_name: str) -> None:
        if not self.configured:
            return
        try:
            client = self._get_client()
            response = await client.post(
                "/api/services/input_text/set_value",
                json={"entity_id": self.input_text_entity, "value": speaker_name},
            )
            if response.status_code >= 400:
                _LOGGER.warning(
                    "HA set_value failed (%d): %s",
                    response.status_code, response.text[:200],
                )
        except Exception as exc:
            _LOGGER.warning("Could not set current speaker in HA: %s", exc)

    async def fire_speaker_event(
        self,
        speaker: str,
        confidence: float,
        satellite_id: Optional[str],
        is_known: bool,
        distance: Optional[float] = None,
        threshold: Optional[float] = None,
        nearest_speaker: Optional[str] = None,
        nearest_distance: Optional[float] = None,
        weight: Optional[float] = None,
        margin: Optional[float] = None,
        uncertain: bool = False,
        reason: Optional[str] = None,
        role: Optional[str] = None,
        ambiguities: Optional[list] = None,
        whisper: bool = False,
        whisper_score: Optional[float] = None,
        voice_style: Optional[str] = None,
        speakers: Optional[list] = None,
        trust: Optional[int] = None,
    ) -> None:
        if not self.configured:
            return
        try:
            client = self._get_client()
            payload = build_recognition_payload(
                speaker=speaker,
                is_known=is_known,
                confidence=confidence,
                satellite_id=satellite_id,
                distance=distance,
                threshold=threshold,
                nearest_speaker=nearest_speaker,
                nearest_distance=nearest_distance,
                weight=weight,
                margin=margin,
                uncertain=uncertain,
                reason=reason,
                role=role,
                ambiguities=ambiguities,
                whisper=whisper,
                whisper_score=whisper_score,
            voice_style=voice_style,
                speakers=speakers,
                trust=trust,
            )
            response = await client.post(
                "/api/events/speaker_recognition_detected",
                json=payload,
            )
            if response.status_code >= 400:
                _LOGGER.warning(
                    "HA event fire failed (%d): %s",
                    response.status_code, response.text[:200],
                )
        except Exception as exc:
            _LOGGER.warning("Could not fire speaker event in HA: %s", exc)

    async def _set_input_number(self, entity_id: str, value: float) -> None:
        """Set an input_number helper in HA."""
        if not self.configured or not entity_id:
            return
        try:
            client = self._get_client()
            response = await client.post(
                "/api/services/input_number/set_value",
                json={"entity_id": entity_id, "value": round(value, 4)},
            )
            if response.status_code >= 400:
                _LOGGER.warning(
                    "HA input_number set failed (%d): %s",
                    response.status_code, response.text[:200],
                )
        except Exception as exc:
            _LOGGER.warning("Could not set %s in HA: %s", entity_id, exc)

    async def _set_input_text(self, entity_id: str, value: str) -> None:
        """Set an input_text helper in HA."""
        if not self.configured or not entity_id:
            return
        try:
            client = self._get_client()
            response = await client.post(
                "/api/services/input_text/set_value",
                json={"entity_id": entity_id, "value": value or ""},
            )
            if response.status_code >= 400:
                _LOGGER.warning(
                    "HA input_text set failed (%d): %s",
                    response.status_code, response.text[:200],
                )
        except Exception as exc:
            _LOGGER.warning("Could not set %s in HA: %s", entity_id, exc)

    async def push_recognition(
        self,
        speaker: str,
        confidence: float,
        satellite_id: Optional[str],
        is_known: bool,
        distance: Optional[float] = None,
        threshold: Optional[float] = None,
        nearest_speaker: Optional[str] = None,
        nearest_distance: Optional[float] = None,
        weight: Optional[float] = None,
        margin: Optional[float] = None,
        uncertain: bool = False,
        reason: Optional[str] = None,
        role: Optional[str] = None,
        ambiguities: Optional[list] = None,
        whisper: bool = False,
        whisper_score: Optional[float] = None,
        voice_style: Optional[str] = None,
        speakers: Optional[list] = None,
        trust: Optional[int] = None,
    ) -> None:
        """Push all recognition data to HA in one go.

        Sets input_text/input_number entities and fires the event.
        All calls are fire-and-forget so they don't block the pipeline.
        """
        if not self.configured:
            return
        # Speaker name
        await self.set_current_speaker(speaker)
        # Optional entity pushes
        if self.confidence_entity:
            await self._set_input_number(self.confidence_entity, confidence)
        if self.distance_entity and distance is not None:
            await self._set_input_number(self.distance_entity, distance)
        if self.nearest_entity:
            await self._set_input_text(self.nearest_entity, nearest_speaker or "")
        if self.role_entity:
            await self._set_input_text(self.role_entity, role or "")
        # Event with full payload
        await self.fire_speaker_event(
            speaker=speaker,
            confidence=confidence,
            satellite_id=satellite_id,
            is_known=is_known,
            distance=distance,
            threshold=threshold,
            nearest_speaker=nearest_speaker,
            nearest_distance=nearest_distance,
            weight=weight,
            margin=margin,
            uncertain=uncertain,
            reason=reason,
            role=role,
            ambiguities=ambiguities,
            whisper=whisper,
            whisper_score=whisper_score,
            voice_style=voice_style,
            speakers=speakers,
            trust=trust,
        )

    async def is_tv_playing(self) -> bool:
        """Return True if the configured media player entity is in 'playing' state."""
        if not self.configured or not self.tv_entity:
            return False
        try:
            client = self._get_client()
            response = await client.get(f"/api/states/{self.tv_entity}")
            if response.status_code != 200:
                return False
            data = response.json()
            return data.get("state") == "playing"
        except Exception as exc:
            _LOGGER.debug("Could not read TV state: %s", exc)
            return False

    async def satellite_labels(self) -> Optional[dict]:
        """What to call each voice satellite: its room, with the device added
        where a room has several. None when Home Assistant gives no answer."""
        if not self.configured:
            return None
        try:
            response = await self._get_client().post("/api/template", json={"template": _SATELLITES})
            response.raise_for_status()
            found = response.json()
            per_room = Counter(s["room"] for s in found)
            return {
                s["id"]: s["device"] if not s["room"]
                else s["room"] if per_room[s["room"]] == 1
                else f"{s['room']} ({s['device']})"
                for s in found
            }
        except Exception as exc:
            _LOGGER.debug("Could not ask Home Assistant for its satellites: %s", exc)
            return None

    async def satellite_switches(self) -> Optional[list[dict]]:
        """Every voice satellite: ``id``, ``state`` and the state of each
        switch its device has. None when Home Assistant gives no answer."""
        if not self.configured:
            return None
        try:
            response = await self._get_client().post(
                "/api/template", json={"template": _SATELLITE_SWITCHES})
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            _LOGGER.debug("Could not ask Home Assistant for the satellites' switches: %s", exc)
            return None

    async def call_service(self, domain: str, service: str, data: dict,
                           timeout: float = 30.0) -> None:
        """Call a Home Assistant service and wait for it; raises when Home
        Assistant is not configured or refuses. ``timeout``: some services
        (``assist_satellite.start_conversation``) last as long as what they
        say."""
        if not self.configured:
            raise RuntimeError("Home Assistant is not configured")
        client = self._get_client()
        response = await client.post(f"/api/services/{domain}/{service}", json=data,
                                     timeout=timeout)
        if response.status_code >= 400:
            raise RuntimeError(f"{domain}.{service} failed ({response.status_code}): "
                               f"{response.text[:200]}")

    async def generate_data(
        self, task_name: str, instructions: str, entity_id: Optional[str] = None,
        timeout: float = 120.0,
    ) -> object:
        """Have a Home Assistant AI task answer ``instructions``, the preferred
        one without ``entity_id``. Raises ``RuntimeError`` when that fails."""
        data = {"task_name": task_name, "instructions": instructions}
        if entity_id:
            data["entity_id"] = entity_id
        try:
            return (await self._answer("ai_task", "generate_data", data, timeout))["data"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError("ai_task.generate_data returned nothing") from exc

    async def _answer(self, domain: str, service: str, data: dict, timeout: float) -> object:
        """What a service returns. Raises ``RuntimeError`` without an answer."""
        if not self.configured:
            raise RuntimeError("Home Assistant is not configured")
        try:
            response = await self._get_client().post(
                f"/api/services/{domain}/{service}?return_response", json=data, timeout=timeout)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Home Assistant did not answer: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise RuntimeError(f"{domain}.{service} failed ({response.status_code}): "
                               f"{response.text[:200]}")
        try:
            return response.json()["service_response"]
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{domain}.{service} returned nothing") from exc

    async def house_facts(self, entities: list[str], history: bool) -> dict:
        """What the briefing is made from, collected by the integration."""
        # Home Assistant answers 400 for an action it does not have.
        try:
            answer = await self._answer(
                "murdock", "house_facts", {"entities": entities, "history": history}, 60.0)
        except RuntimeError as exc:
            if "failed (400)" in str(exc):
                raise RuntimeError(
                    "Home Assistant needs version 0.8.0 of the Murdock integration") from exc
            raise
        if not isinstance(answer, dict):
            raise RuntimeError("murdock.house_facts returned nothing")
        return answer

    async def _template(self, template: str, **variables: object) -> Optional[object]:
        """A template's JSON, None when Home Assistant gives no answer."""
        if not self.configured:
            return None
        try:
            response = await self._get_client().post(
                "/api/template", json={"template": template, "variables": variables})
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            _LOGGER.debug("Home Assistant did not answer a template: %s", exc)
            return None

    async def briefing_choices(self) -> Optional[list]:
        return await self._template(_BRIEFING_CHOICES)

    async def find_entities(self, wanted: str) -> Optional[list]:
        return await self._template(_FIND_ENTITIES, wanted=wanted.strip().lower())

    async def entity_names(self, entities: list[str]) -> dict:
        return await self._template(_NAMES, wanted=entities) or {} if entities else {}

    async def memory_choices(self) -> Optional[dict]:
        """The AI tasks that can read conversations, and the people with an
        account. None when Home Assistant gives no answer."""
        return await self._template(_MEMORY_CHOICES)

    def publish_async(self, coro) -> None:
        """Schedule a fire-and-forget coroutine on the running loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            _LOGGER.debug("No event loop; dropping HA call")
            return
        loop.create_task(coro)
