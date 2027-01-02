"""Actions for automations and other integrations.

``murdock.who_is_speaking`` says who is talking at a device, if Murdock is
sure enough for personal things. Herold asks it before it lists somebody's
reminders.

``murdock.act_for`` says for whom the next conversation is, when nobody is
talking: a reminder that is due, or an automation that has an agent write
something for one person. It holds for the context it was called in, which
all steps of an automation or script share.

``murdock.briefing`` reads what Murdock prepared, for a morning message or a
dashboard. ``murdock.house_facts`` is what Murdock itself asks for to prepare
it from.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from homeassistant.const import ATTR_DEVICE_ID
from homeassistant.core import ServiceCall, SupportsResponse, callback
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError, Unauthorized
from homeassistant.helpers import config_validation as cv

from .api import MurdockApiError
from .const import DOMAIN
from .house import async_facts, lines_that_hold
from .selection import pick_coordinator

try:  # Home Assistant 2026.12 replaced voluptuous.
    import probatio as vol
except ImportError:
    import voluptuous as vol

if TYPE_CHECKING:
    from homeassistant.core import Context, HomeAssistant

SERVICE_WHO = "who_is_speaking"
SERVICE_ACT_FOR = "act_for"
SERVICE_BRIEFING = "briefing"
SERVICE_HOUSE_FACTS = "house_facts"
ATTR_SPEAKER = "speaker"

#: Long enough for an agent that retries, or checks its work afterwards.
_ACTS_FOR_SECONDS = 600
_ERRANDS = f"{DOMAIN}_errands"


@callback
def ordered_by(hass: HomeAssistant, context: Context | None) -> str | None:
    """The person a conversation without a device is for, if anybody said."""
    name, until = (hass.data.get(_ERRANDS) or {}).get(
        context.id if context else None, (None, 0.0))
    return name if time.monotonic() < until else None


@callback
def async_register_services(hass: HomeAssistant) -> None:
    """Register both actions, once for all entries."""

    async def who_is_speaking(call: ServiceCall) -> dict[str, Any]:
        device_id = call.data.get(ATTR_DEVICE_ID)
        coordinator = pick_coordinator((hass.data.get(DOMAIN) or {}).values(), device_id)
        if coordinator is None:
            raise ServiceValidationError("Murdock is not set up")
        try:
            found = await coordinator.async_who(device_id, call.context.user_id)
        except MurdockApiError as exc:
            raise HomeAssistantError(f"Murdock did not answer: {exc}") from exc
        return {"speaker": found.get("speaker"), "resident": bool(found.get("resident"))}

    async def act_for(call: ServiceCall) -> None:
        now = time.monotonic()
        errands = {key: value for key, value in (hass.data.get(_ERRANDS) or {}).items()
                   if value[1] > now}
        errands[call.context.id] = (call.data[ATTR_SPEAKER], now + _ACTS_FOR_SECONDS)
        hass.data[_ERRANDS] = errands

    def any_entry() -> Any:
        coordinator = pick_coordinator((hass.data.get(DOMAIN) or {}).values(), None)
        if coordinator is None:
            raise ServiceValidationError("Murdock is not set up")
        return coordinator

    async def is_admin(context: Context) -> bool:
        """Automations and Home Assistant itself have no user."""
        if not context.user_id:
            return True
        user = await hass.auth.async_get_user(context.user_id)
        return user is not None and user.is_admin

    async def briefing(call: ServiceCall) -> dict[str, Any]:
        coordinator, speaker = any_entry(), call.data.get(ATTR_SPEAKER)
        try:
            if speaker and not await is_admin(call.context):
                # Everybody may ask about themselves, by their own account.
                found = await coordinator.api.who(
                    satellite_id=None, user_id=call.context.user_id)
                if (found.get("speaker") or "").casefold() != speaker.casefold():
                    raise Unauthorized(context=call.context)
            prepared = await coordinator.api.briefing(speaker)
        except MurdockApiError as exc:
            raise HomeAssistantError(f"Murdock did not answer: {exc}") from exc
        lines = lines_that_hold(hass, prepared)
        return {"lines": lines, "text": " ".join(lines), "prepared_at": prepared.get("at")}

    async def house_facts(call: ServiceCall) -> dict[str, Any]:
        # It reads calendars and lists by name, whoever they belong to.
        if not await is_admin(call.context):
            raise Unauthorized(context=call.context)
        return await async_facts(
            hass, call.context, call.data.get("entities") or [], call.data.get("history", False))

    hass.services.async_register(
        DOMAIN, SERVICE_BRIEFING, briefing,
        schema=vol.Schema({vol.Optional(ATTR_SPEAKER): cv.string}),
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN, SERVICE_HOUSE_FACTS, house_facts,
        schema=vol.Schema({
            vol.Optional("entities"): cv.entity_ids,
            vol.Optional("history"): cv.boolean,
        }),
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN, SERVICE_WHO, who_is_speaking,
        schema=vol.Schema({vol.Optional(ATTR_DEVICE_ID): cv.string}),
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN, SERVICE_ACT_FOR, act_for,
        schema=vol.Schema({vol.Required(ATTR_SPEAKER): cv.string}),
    )
