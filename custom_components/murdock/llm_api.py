"""LLM API: the speaker line (plan §18) and the assistants' memory.

Registered like Herold's API; enable it in the conversation agent's
options (Voice assistants → agent → LLM APIs). Until 2026.10 Home
Assistant built the prompt again on every turn. Since then it keeps it for
the whole conversation; ``conversations.py`` makes it build a new one when
the voice or the house changes.

One API for all entries: its id is the integration's, and Home Assistant
refuses a second API under the same id. Each turn picks the entry that
answers for the turn's device (``selection.pick_coordinator``).
"""

from __future__ import annotations

import logging
from functools import partial
from typing import TYPE_CHECKING

from homeassistant.core import callback
from homeassistant.helpers import llm

from .api import MurdockApiError
from .const import DOMAIN
from .conversations import Conversations, Exchange, Told
from .house import lines_that_hold, prepared_lines, room_overview, room_scene
from .memory import MemoryTool
from .selection import pick_coordinator
from .services import ordered_by

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from .coordinator import MurdockCoordinator

_LOGGER = logging.getLogger(__name__)

_INSTRUCTION = (
    'Die Zeile "Sprecher:" nennt die per Stimmerkennung identifizierte '
    'Person. Steht dort "unbekannt" oder "unsicher", nimm nicht an, dass '
    "es der Hauptnutzer ist — frage nach, bevor du etwas Personenbezogenes "
    "tust oder speicherst."
)

_GUESS_LINE = (
    "Für Notizen und Anrede reicht das. Bei Heiklem wie Türen, Alarm oder "
    "Einkäufen frag nach."
)

_WHISPER_LINE = (
    "Die Person flüstert. Antworte ebenfalls leise und knapp, und lies das "
    "nicht als Aufforderung, etwas geheim zu halten."
)

_HINT_INSTRUCTION = (
    '"Transkript-Hinweis" nennt eine zweite mögliche Lesart der Äußerung. '
    "Wenn die Zweitlesart besser zu einer existierenden Entität passt, "
    "nutze sie."
)


def build_speaker_line(
    coordinator: MurdockCoordinator | None, device_id: str | None,
    guessed: str | None = None,
) -> str:
    """The one line that must never be missing (plan §18).

    A silent absence reads as "no objections, probably the main user" —
    so unknown/stale/uncertain states are spelled out explicitly.
    ``guessed`` names who the memory takes an unrecognised voice for, where
    its strictness setting allows that.
    """
    if guessed:
        return f"Sprecher: vermutlich {guessed}, die Stimme ist nicht sicher erkannt. {_GUESS_LINE}"
    if coordinator is None:
        return "Sprecher: unbekannt"
    state = coordinator.state_for_device(device_id)
    if state is None:
        return "Sprecher: unbekannt"
    if state.uncertain:
        return "Sprecher: unsicher"
    if not state.speaker:
        return "Sprecher: unbekannt"
    area = coordinator.area_name_for_satellite(state.satellite_id)
    location = area or state.satellite_id
    line = (
        f"Sprecher: {state.speaker} "
        f"(Konfidenz {state.confidence:.2f}, Satellit {location})"
    )
    if state.role:
        line += f" — Rolle: {state.role}"
    return line


def build_api_prompt(
    coordinator: MurdockCoordinator | None, llm_context: llm.LLMContext,
    guessed: str | None = None,
) -> str:
    parts = [
        build_speaker_line(coordinator, llm_context.device_id, guessed),
        _INSTRUCTION,
    ]
    state = (coordinator.state_for_device(llm_context.device_id)
             if coordinator is not None else None)
    # Whispering is worth telling the agent even when the speaker is
    # unknown: the useful reaction is a quieter, shorter answer, and that
    # does not depend on knowing who it was.
    if state and state.whisper:
        parts.append(_WHISPER_LINE)
    if state and state.ambiguities:
        hints = "; ".join(_render_hint(a) for a in state.ambiguities)
        parts.append(f"Transkript-Hinweis: {hints}")
        parts.append(_HINT_INSTRUCTION)
    return "\n".join(parts)


def _render_hint(hint) -> str:
    """Phrase one ambiguity for the prompt."""
    if hint.kind == "additional" or not hint.original:
        return f'eine zweite Engine hörte zusätzlich "{hint.alternative}"'
    if hint.kind == "reading":
        return f'die Äußerung könnte auch lauten: "{hint.alternative}"'
    return f'"{hint.original}" könnte auch "{hint.alternative}" heißen'


class MurdockLLMApi(llm.API):
    """LLM API exposing the current speaker and what is known about them."""

    def __init__(self, hass: HomeAssistant) -> None:
        super().__init__(hass=hass, id=DOMAIN, name="Murdock")
        self.conversations = Conversations(self._heard, self._chat_logs)

    def _heard(self, device_id: str | None) -> tuple | None:
        coordinator = self.coordinator_for(device_id)
        return coordinator.heard_at_device(device_id) if coordinator else ()

    def _chat_logs(self) -> dict:
        from homeassistant.components.conversation.chat_log import DATA_CHAT_LOGS

        return self.hass.data.get(DATA_CHAT_LOGS) or {}

    @callback
    def async_follow_conversations(self) -> Callable[[], None]:
        """Watch the chat logs. Returns what stops it."""
        try:
            from homeassistant.components.conversation.chat_log import (
                async_subscribe_chat_logs,
            )
        except ImportError:
            # Home Assistant before 2025.11 builds every prompt anew anyway.
            return lambda: None

        @callback
        def on_event(conversation_id: str, event: str, data: dict) -> None:
            exchange = self.conversations.on_event(conversation_id, event, data)
            if exchange is not None:
                self.hass.async_create_background_task(
                    self._async_learn_from(exchange), "murdock memory turn"
                )

        return async_subscribe_chat_logs(self.hass, on_event)

    async def _async_learn_from(self, exchange: Exchange) -> None:
        coordinator = self.coordinator_for(exchange.told.device_id)
        if coordinator is None:
            return
        try:
            await coordinator.api.memory_turn(
                exchange.asked, exchange.answered,
                exchange.told.speaker_id, exchange.told.agent_id or "default",
                exchange.conversation_id,
            )
        except MurdockApiError as exc:
            _LOGGER.debug("An exchange was not handed to Murdock: %s", exc)

    def _about_now(self, memory: dict, device_id: str | None) -> str:
        """The briefing and the state of the room, as far as they are switched
        on in Murdock. Nobody gets no answer because of them."""
        try:
            return "\n".join(filter(None, [
                prepared_lines(self.hass, memory.get("briefing")),
                room_overview(self.hass, device_id) if memory.get("room") else "",
            ]))
        except Exception:
            _LOGGER.exception("No overview of the house for this conversation")
            return ""

    def _scene(self, memory: dict, device_id: str | None) -> str:
        """What :meth:`_about_now` tells, as far as a change matters."""
        try:
            return "\n".join([
                *lines_that_hold(self.hass, memory.get("briefing")),
                room_scene(self.hass, device_id) if memory.get("room") else "",
            ])
        except Exception:
            _LOGGER.debug("The house could not be compared", exc_info=True)
            return ""

    def coordinator_for(self, device_id: str | None) -> MurdockCoordinator | None:
        return pick_coordinator(
            (self.hass.data.get(DOMAIN) or {}).values(), device_id
        )

    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        """Build the prompt for who is talking now, with their memory."""
        device_id = llm_context.device_id
        coordinator = self.coordinator_for(device_id)
        heard = self._heard(device_id)
        agent_id = getattr(llm_context, "agent_id", None)
        agent = agent_id or "default"
        memory = None
        # Somebody at a device speaks for themselves.
        errand = None if device_id else ordered_by(self.hass, llm_context.context)
        log = _current_chat_log()
        if coordinator is not None:
            memory = await coordinator.async_memory(
                device_id,
                llm_context.context.user_id if llm_context.context else None,
                agent, assistant_name(self.hass, agent_id), on_behalf_of=errand,
                conversation_id=log.conversation_id if log else None,
            )
        known = memory if memory and memory.get("enabled") else {}
        prompt = build_api_prompt(coordinator, llm_context, known.get("guessed"))
        if known:
            # First what stays the same from one conversation to the next:
            # providers cache a prompt up to the first difference.
            prompt = f"{known['prompt']}\n{prompt}"
        # Last what differs every time.
        if about_now := self._about_now(memory or {}, device_id):
            prompt = f"{prompt}\n{about_now}"
        if log is not None:
            house = {k: memory[k] for k in ("briefing", "room") if (memory or {}).get(k)}
            look = partial(self._scene, house, device_id) if house else None
            self.conversations.told(log.conversation_id, Told(
                device_id, agent_id,
                # Without an answer from Murdock the next turn tries again. What
                # was for an errand does not stay for whoever comes next.
                heard=heard if memory is not None and errand is None else None,
                speaker_id=known.get("speaker_id"),
                learn=bool(known.get("learning")),
                scene=look() if look else "", look=look,
            ))
        return llm.APIInstance(
            api=self,
            api_prompt=prompt,
            llm_context=llm_context,
            tools=[
                MemoryTool(coordinator, spec, known.get("speaker_id"), agent)
                for spec in known.get("tools", [])
            ],
        )


def assistant_name(hass: HomeAssistant, agent_id: str | None) -> str:
    """What people call this assistant: the name of the voice assistant that
    uses the agent. The agent itself often only goes by its model's name."""
    if not agent_id:
        return ""
    try:
        from homeassistant.components.assist_pipeline import async_get_pipelines

        for pipeline in async_get_pipelines(hass):
            if pipeline.conversation_engine == agent_id and pipeline.name:
                return pipeline.name
    except (ImportError, KeyError):
        pass
    state = hass.states.get(agent_id)
    return state.name if state else ""


def _current_chat_log():
    try:
        from homeassistant.components.conversation.chat_log import current_chat_log
    except ImportError:
        return None
    return current_chat_log.get()
