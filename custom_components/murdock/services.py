"""Actions for automations and other integrations.

``murdock.who_is_speaking`` says who is talking at a device, if Murdock is
sure enough for personal things. Herold asks it before it lists somebody's
reminders.

``murdock.act_for`` says for whom the next conversation is, when nobody is
talking: a reminder that is due, or an automation that has an agent write
something for one person. It holds for the context it was called in, which
all steps of an automation or script share.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from homeassistant.const import ATTR_DEVICE_ID
from homeassistant.core import ServiceCall, SupportsResponse, callback
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers import config_validation as cv

from .api import MurdockApiError
from .const import DOMAIN
from .selection import pick_coordinator

try:  # Home Assistant 2026.12 replaced voluptuous.
    import probatio as vol
except ImportError:
    import voluptuous as vol

if TYPE_CHECKING:
    from homeassistant.core import Context, HomeAssistant

SERVICE_WHO = "who_is_speaking"
SERVICE_ACT_FOR = "act_for"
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

    hass.services.async_register(
        DOMAIN, SERVICE_WHO, who_is_speaking,
        schema=vol.Schema({vol.Optional(ATTR_DEVICE_ID): cv.string}),
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN, SERVICE_ACT_FOR, act_for,
        schema=vol.Schema({vol.Required(ATTR_SPEAKER): cv.string}),
    )
