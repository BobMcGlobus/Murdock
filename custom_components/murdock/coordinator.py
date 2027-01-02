"""In-memory speaker state per satellite (plan §7).

Recognition in, in-memory out: the coordinator keeps the latest
:class:`SpeakerState` per satellite and never routes reads through entity
state (the sensors are a dashboard by-product, see sensor.py).

Murdock can deliver a recognition over **either** of two paths, so both
are consumed here:

* the **HA event bus** (``speaker_recognition_detected``), fired by
  Murdock's REST push — needs a long-lived token;
* the **MQTT topic** ``<prefix>/event/recognition``, published by
  Murdock's own MQTT client. This is the recommended, token-free setup,
  and an MQTT message is *not* an HA event — it has to be subscribed
  explicitly or the integration sees nothing at all.

Both carry the identical payload, and duplicates (someone running both)
are dropped by (satellite, timestamp). Retained MQTT messages are ignored.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import Event, HomeAssistant, callback
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.util import dt as dt_util

from .api import MurdockApiClient, MurdockApiError, MurdockAuthError
from .const import (
    CONF_BASE_URL,
    CONF_FRESHNESS_WINDOW,
    CONF_MQTT_PREFIX,
    CONF_SATELLITE_ENTITY,
    CONF_SATELLITE_ID,
    CONF_SATELLITES,
    CONF_TOKEN,
    DEFAULT_FRESHNESS_WINDOW,
    DEFAULT_MQTT_PREFIX,
    EVENT_SPEAKER_RECOGNITION,
    HEALTH_POLL_INTERVAL_SECONDS,
    MQTT_EVENT_SUFFIX,
    OFFLINE_AFTER_FAILURES,
    SIGNAL_SPEAKER_UPDATE,
)
from .selection import pick_satellite

_LOGGER = logging.getLogger(__name__)


@dataclass
class Ambiguity:
    """A second possible reading of a transcript span (plan §13)."""

    original: str
    alternative: str
    kind: str = "alternative"


def _parse_ambiguities(raw: Any) -> list[Ambiguity]:
    """Read the event's sidecar hints, ignoring anything malformed."""
    if not isinstance(raw, list):
        return []
    out: list[Ambiguity] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        alternative = str(item.get("alternative") or "").strip()
        if not alternative:
            continue
        out.append(
            Ambiguity(
                original=str(item.get("original") or "").strip(),
                alternative=alternative,
                kind=str(item.get("kind") or "alternative"),
            )
        )
    return out


@dataclass
class SpeakerState:
    """Latest recognition for one satellite."""

    speaker: str | None          # None = unknown / not recognised
    confidence: float
    distance: float | None
    nearest: str | None
    nearest_distance: float | None   # margin gate input
    role: str | None
    weight: float                    # plan §11
    satellite_id: str
    recognized_at: datetime
    uncertain: bool = False          # margin gate said "too close to call"
    whisper: bool = False            # the utterance was whispered
    whisper_score: float | None = None
    reason: str | None = None        # why speaker is None
    trust: int | None = None         # how sure, 0 to 4
    ambiguities: list[Ambiguity] = field(default_factory=list)
    context_prior: float = 0.0       # plan §12, frozen at wake (phase 2)


class MurdockCoordinator:
    """Holds per-satellite speaker state and the proxy connection."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self.api = MurdockApiClient(
            hass,
            entry.data[CONF_BASE_URL],
            entry.data.get(CONF_TOKEN),
        )
        self.available: bool = False
        self.proxy_version: str | None = None
        self.vocabulary_version: str | None = None
        self.last_event_at: datetime | None = None
        self._states: dict[str, SpeakerState] = {}
        self._unsubs: list = []
        # (satellite_id, timestamp) of the last applied payload, so a
        # recognition delivered over both paths is only applied once.
        self._last_seen: tuple[str, Any] | None = None
        self.mqtt_subscribed: bool = False
        # Consecutive failed health polls; see OFFLINE_AFTER_FAILURES.
        self._failures: int = 0
        self._switch_checked: bool = False
        # The add-on's slug, for a configuration link into its panel.
        self.addon_slug: str | None = None
        # Device registry id of the proxy device, parent of the satellites.
        self.proxy_device_id: str | None = None
        # Prompt for reauth once, not on every poll.
        self.auth_failed: bool = False

    @property
    def id_prefix(self) -> str:
        """Stable prefix for unique ids: the entry, not the address.

        Ids used to start with the URL, so reaching the same proxy by a
        different address would have created a second set of entities.
        """
        return self.entry.entry_id

    # ------------------------------------------------------------------
    # Config accessors
    # ------------------------------------------------------------------

    @property
    def _option(self):
        return {**self.entry.data, **self.entry.options}

    @property
    def freshness_window(self) -> timedelta:
        seconds = self._option.get(
            CONF_FRESHNESS_WINDOW, DEFAULT_FRESHNESS_WINDOW
        )
        return timedelta(seconds=float(seconds))

    @property
    def satellites(self) -> list[dict[str, Any]]:
        """Configured satellite mappings ({satellite_id, satellite_entity})."""
        return list(self._option.get(CONF_SATELLITES, []))

    @property
    def mqtt_topic(self) -> str:
        """Recognition topic, or "" when MQTT consumption is disabled."""
        prefix = str(
            self._option.get(CONF_MQTT_PREFIX, DEFAULT_MQTT_PREFIX) or ""
        ).strip().strip("/")
        return f"{prefix}/{MQTT_EVENT_SUFFIX}" if prefix else ""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def async_setup(self) -> None:
        self._unsubs.append(
            self.hass.bus.async_listen(
                EVENT_SPEAKER_RECOGNITION, self._handle_event
            )
        )
        await self._async_subscribe_mqtt()
        self._unsubs.append(
            async_track_time_interval(
                self.hass,
                self._async_health_poll,
                timedelta(seconds=HEALTH_POLL_INTERVAL_SECONDS),
            )
        )
        await self.async_initial_sync()

    async def _async_subscribe_mqtt(self) -> None:
        """Subscribe to Murdock's MQTT recognition topic, if MQTT is set up.

        Best-effort: no broker, no MQTT integration, or a bad topic just
        means this path stays unused — the event bus still works.
        """
        topic = self.mqtt_topic
        if not topic:
            return
        if "mqtt" not in self.hass.config.components:
            _LOGGER.debug(
                "MQTT integration not loaded — relying on the event bus"
            )
            return
        try:
            from homeassistant.components import mqtt

            unsub = await mqtt.async_subscribe(
                self.hass, topic, self._handle_mqtt_message
            )
        except Exception:
            _LOGGER.warning(
                "Could not subscribe to %s — relying on the event bus",
                topic, exc_info=True,
            )
            return
        self._unsubs.append(unsub)
        self.mqtt_subscribed = True
        _LOGGER.debug("Subscribed to %s", topic)

    async def async_shutdown(self) -> None:
        for unsub in self._unsubs:
            unsub()
        self._unsubs.clear()
        self.mqtt_subscribed = False

    async def async_initial_sync(self) -> None:
        """Rebuild state from the proxy after an HA restart (plan §7)."""
        try:
            self.proxy_version = await self.api.get_version()
            rows = await self.api.get_state()
            self.available = True
        except MurdockAuthError as exc:
            # Murdock answered, so it is reachable; only the token is wrong.
            self.available = True
            self._async_auth_failed(exc)
            async_dispatcher_send(self.hass, SIGNAL_SPEAKER_UPDATE, None)
            return
        except MurdockApiError as exc:
            _LOGGER.warning("Murdock initial sync failed: %s", exc)
            self.available = False
            async_dispatcher_send(self.hass, SIGNAL_SPEAKER_UPDATE, None)
            return
        for row in rows:
            sat = row.get("satellite_id")
            if not sat:
                continue
            recognized_at = dt_util.utc_from_timestamp(
                float(row.get("recognized_at") or 0)
            )
            self._states[sat] = SpeakerState(
                speaker=row.get("speaker"),
                confidence=0.0,
                distance=row.get("distance"),
                nearest=None,
                nearest_distance=None,
                role=None,
                weight=float(row.get("weight") or 0.0),
                satellite_id=sat,
                recognized_at=recognized_at,
                reason=None if row.get("speaker") else row.get("outcome"),
            )
        await self._async_refresh_vocabulary_meta()
        async_dispatcher_send(self.hass, SIGNAL_SPEAKER_UPDATE, None)

    async def _async_health_poll(self, _now=None) -> None:
        was_available = self.available
        try:
            info = await self.api.get_version_info()
        except MurdockAuthError as exc:
            self._failures = 0
            self.available = True
            self._async_auth_failed(exc)
        except MurdockApiError as exc:
            self._failures += 1
            if self._heard_recently():
                # A recognition just arrived over MQTT or the event bus:
                # the proxy is plainly working, whatever this poll says.
                _LOGGER.debug("Health poll failed but events are flowing: %s", exc)
            elif self._failures >= OFFLINE_AFTER_FAILURES:
                if self.available:
                    _LOGGER.warning(
                        "Murdock unreachable for %d polls in a row — marking "
                        "it offline. Last error: %s", self._failures, exc,
                    )
                self.available = False
            else:
                _LOGGER.info(
                    "Murdock health poll failed (%d of %d before going "
                    "offline): %s", self._failures, OFFLINE_AFTER_FAILURES, exc,
                )
        else:
            if self._failures and not self.available:
                _LOGGER.info("Murdock reachable again at %s", self.api.base_url)
            self._failures = 0
            self.auth_failed = False
            self.available = True
            self.proxy_version = str(info.get("version", "")) or self.proxy_version
            self.addon_slug = info.get("addon_slug") or self.addon_slug
            await self._async_refresh_vocabulary_meta()
            await self._async_prefer_internal_url(info)
        if was_available != self.available:
            async_dispatcher_send(self.hass, SIGNAL_SPEAKER_UPDATE, None)

    @callback
    def _async_auth_failed(self, exc: MurdockAuthError) -> None:
        """Start reauth. The entry stays loaded: MQTT needs no token."""
        if self.auth_failed:
            return
        self.auth_failed = True
        _LOGGER.warning(
            "Murdock at %s refused the API token (%s); re-authentication started",
            self.api.base_url, exc,
        )
        self.entry.async_start_reauth(self.hass)

    def _heard_recently(self) -> bool:
        if self.last_event_at is None:
            return False
        window = timedelta(
            seconds=HEALTH_POLL_INTERVAL_SECONDS * OFFLINE_AFTER_FAILURES
        )
        return dt_util.utcnow() - self.last_event_at < window

    async def _async_prefer_internal_url(self, info: dict[str, Any]) -> None:
        """Move to the add-on's own hostname when one is on offer.

        ``homeassistant.local`` has to be resolved over mDNS from inside
        the Core container, which is slow and occasionally fails — and
        each failure used to read as "proxy offline". The add-on's
        container name resolves on the Supervisor's Docker network, with
        no mDNS involved. Switched only after the new address has
        answered, and only once per start.
        """
        internal = (info.get("internal_url") or "").rstrip("/")
        if self._switch_checked or not internal:
            return
        self._switch_checked = True
        if internal == self.api.base_url:
            return
        probe = MurdockApiClient(self.hass, internal, self.entry.data.get(CONF_TOKEN))
        try:
            await probe.get_version_info()
        except MurdockApiError as exc:
            _LOGGER.debug("Internal address %s not reachable: %s", internal, exc)
            return
        _LOGGER.info(
            "Switching the Murdock address from %s to %s — no mDNS lookup "
            "needed on the add-on network", self.api.base_url, internal,
        )
        self.hass.config_entries.async_update_entry(
            self.entry,
            data={**self.entry.data, CONF_BASE_URL: internal},
            unique_id=internal,
        )

    async def _async_refresh_vocabulary_meta(self) -> None:
        try:
            meta = await self.api.get_vocabulary_meta()
            self.vocabulary_version = (
                str(meta.get("version")) if meta.get("available") else None
            )
        except MurdockApiError:
            pass

    # ------------------------------------------------------------------
    # Event ingestion
    # ------------------------------------------------------------------

    @callback
    def _handle_event(self, event: Event) -> None:
        """Recognition from the HA event bus (Murdock's REST push)."""
        self._apply_payload(event.data or {}, source="event")

    @callback
    def _handle_mqtt_message(self, msg) -> None:
        """Recognition from Murdock's MQTT topic (token-free path)."""
        if msg.retain:
            _LOGGER.debug("Ignoring retained recognition on %s", msg.topic)
            return
        try:
            data = json.loads(msg.payload)
        except (TypeError, ValueError):
            _LOGGER.debug("Ignoring non-JSON payload on %s", msg.topic)
            return
        if not isinstance(data, dict):
            return
        self._apply_payload(data, source="mqtt")

    @callback
    def _apply_payload(self, data: dict[str, Any], *, source: str) -> None:
        sat = data.get("satellite_id")
        if not sat:
            return
        # Running both paths delivers the same recognition twice.
        marker = (sat, data.get("timestamp"))
        if marker[1] is not None and marker == self._last_seen:
            _LOGGER.debug("Duplicate recognition via %s — ignored", source)
            return
        self._last_seen = marker
        state = SpeakerState(
            speaker=data.get("speaker") if data.get("is_known") else None,
            confidence=float(data.get("confidence") or 0.0),
            distance=data.get("distance"),
            nearest=data.get("nearest_speaker"),
            nearest_distance=data.get("nearest_distance"),
            role=data.get("role"),
            weight=float(data.get("weight") or 0.0),
            satellite_id=sat,
            recognized_at=dt_util.utcnow(),
            uncertain=bool(data.get("uncertain")),
            whisper=bool(data.get("whisper")),
            whisper_score=data.get("whisper_score"),
            reason=data.get("reason"),
            trust=data.get("trust"),
            ambiguities=_parse_ambiguities(data.get("ambiguities")),
        )
        self._states[sat] = state
        self.available = True
        self._failures = 0
        self.last_event_at = state.recognized_at
        async_dispatcher_send(self.hass, SIGNAL_SPEAKER_UPDATE, sat)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def state_for_satellite(self, satellite_id: str) -> SpeakerState | None:
        """Fresh state for a satellite, or None once it has aged out."""
        state = self._states.get(satellite_id)
        if state is None:
            return None
        if dt_util.utcnow() - state.recognized_at > self.freshness_window:
            return None
        return state

    def raw_state_for_satellite(self, satellite_id: str) -> SpeakerState | None:
        """State ignoring the freshness window (sensors show the last event)."""
        return self._states.get(satellite_id)

    def satellite_for_device(self, device_id: str | None) -> str | None:
        """Resolve an LLMContext device_id to a satellite_id (plan §8).

        A satellite entered in the options comes first, then the device's own
        satellite entity, then, for a device that is none, the satellite in
        its area. Never a guess.
        """
        if not device_id:
            return None
        dev = dr.async_get(self.hass).async_get(device_id)
        return pick_satellite(
            device_id, self._mapped_satellites(),
            own=self._satellite_entities(device_id), reported=self._states,
            area_id=dev.area_id if dev else None,
        )

    def _satellite_at(self, device_id: str | None) -> str | None:
        """The satellite a device is, also when Murdock has not heard anybody
        there yet, but not the one in the same room."""
        if not device_id:
            return None
        own = self._satellite_entities(device_id)
        return pick_satellite(device_id, self._mapped_satellites(), own=own, reported=own)

    def _mapped_satellites(self) -> list[tuple[str, str | None, str | None]]:
        """The satellites from the options, as (id, device, area)."""
        mapped = []
        for sat in self.satellites:
            sat_id = sat.get(CONF_SATELLITE_ID)
            entity_id = sat.get(CONF_SATELLITE_ENTITY)
            if sat_id and entity_id:
                mapped.append((sat_id, *self._place_of(entity_id)))
        return mapped

    def _place_of(self, entity_id: str) -> tuple[str | None, str | None]:
        """An entity's device and area."""
        entry = er.async_get(self.hass).async_get(entity_id)
        if entry is None:
            return None, None
        area_id = entry.area_id
        if area_id is None and entry.device_id:
            dev = dr.async_get(self.hass).async_get(entry.device_id)
            area_id = dev.area_id if dev else None
        return entry.device_id, area_id

    def _satellite_entities(self, device_id: str) -> list[str]:
        return [
            entry.entity_id
            for entry in er.async_entries_for_device(er.async_get(self.hass), device_id)
            if entry.domain == "assist_satellite"
        ]

    def area_name_for_satellite(self, satellite_id: str) -> str | None:
        """Display name of the satellite's area, for the prompt line."""
        entity_id = next(
            (sat.get(CONF_SATELLITE_ENTITY) for sat in self.satellites
             if sat.get(CONF_SATELLITE_ID) == satellite_id),
            satellite_id,  # not in the options: Murdock names it by its entity
        )
        area_id = self._place_of(entity_id)[1] if entity_id else None
        if not area_id:
            return None
        from homeassistant.helpers import area_registry as ar

        area = ar.async_get(self.hass).async_get_area(area_id)
        return area.name if area else None

    def heard_at_device(self, device_id: str | None) -> tuple | None:
        """What a prompt says about the voice at a device, as one value to
        compare. The confidence is left out: it differs every time."""
        state = self.state_for_device(device_id)
        if state is None:
            return ()
        return (
            state.speaker, state.nearest if state.speaker is None else None,
            state.trust, state.uncertain, state.whisper,
            tuple((a.kind, a.original, a.alternative) for a in state.ambiguities),
        )

    async def async_who(self, device_id: str | None, user_id: str | None) -> dict[str, Any]:
        """Who is talking, by the same rules as for the memory. Raises
        :class:`MurdockApiError` when Murdock does not answer."""
        satellite = self._satellite_at(device_id)
        return await self.api.who(
            satellite_id=satellite, user_id=None if satellite else user_id)

    async def async_memory(
        self, device_id: str | None, user_id: str | None, agent: str, agent_name: str,
        on_behalf_of: str | None = None, conversation_id: str | None = None,
    ) -> dict[str, Any] | None:
        """What an agent gets from Murdock's memory; None when Murdock did
        not answer.

        At a satellite the voice says who is talking. The account only
        counts on other devices: a wall tablet is signed in as somebody.
        A device that only shares a room with a satellite is not one: who
        was heard there may be somebody else.
        """
        if not self.available:
            return None
        satellite = self._satellite_at(device_id)
        try:
            return await self.api.memory_context(
                satellite_id=satellite, user_id=None if satellite else user_id,
                agent=agent, agent_name=agent_name, on_behalf_of=on_behalf_of,
                conversation_id=conversation_id,
            )
        except MurdockApiError as exc:
            _LOGGER.debug("No memory for this conversation: %s", exc)
            return None

    def state_for_device(self, device_id: str | None) -> SpeakerState | None:
        sat = self.satellite_for_device(device_id)
        if sat is None:
            return None
        return self.state_for_satellite(sat)
