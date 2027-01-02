"""Which conversation was told who is talking.

Since 2026.11 Home Assistant builds an agent's prompt once per conversation
and keeps it, so that providers can cache it. A conversation at a satellite
goes on for minutes, though, also after a new wake word, and somebody else
may take over. The agent would go on talking to the first person, with that
person's notes.

The same goes for the house: a lamp the agent was told is on may be off by
the next sentence.

Home Assistant reports a new sentence just before it decides whether to keep
the prompt. That is the moment to drop one that no longer fits.

No Home Assistant imports: this is tested without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Hashable, Mapping, Optional


@dataclass(frozen=True)
class Told:
    """What a conversation's prompt was built for."""

    device_id: Optional[str]
    agent_id: Optional[str]
    heard: Optional[Hashable]       # None: incomplete, build it again
    speaker_id: Optional[int] = None
    learn: bool = False
    scene: str = ""                 # the house as the prompt describes it
    look: Optional[Callable[[], str]] = field(default=None, compare=False)  # and as it is now

    @property
    def outdated(self) -> bool:
        return self.look is not None and self.look() != self.scene


@dataclass(frozen=True)
class Exchange:
    """A question and its answer, for Murdock to learn from."""

    told: Told
    asked: str
    answered: str
    conversation_id: str = ""


def _take_back_notes(content: list) -> None:
    """Blank what was looked up for one person before another one goes on.
    What the agent said aloud stays, it belongs to the conversation."""
    nothing = {"result": "Nicht mehr verfügbar."}
    for i, item in enumerate(content):
        if item.role == "tool_result" and item.tool_name.endswith("recall"):
            if hasattr(item, "result"):
                content[i] = replace(item, result=replace(item.result, data=nothing))
            else:  # Home Assistant before 2026.12
                content[i] = replace(item, tool_result=nothing)


class Conversations:
    """Keeps running conversations up to date about who is talking.

    ``heard`` returns what is known about the voice at a device right now;
    two values that differ call for a new prompt.
    """

    def __init__(
        self, heard: Callable[[Optional[str]], Hashable],
        logs: Callable[[], Mapping[str, Any]],
    ) -> None:
        self._heard = heard
        self._logs = logs
        self._told: dict[str, Told] = {}

    def told(self, conversation_id: str, told: Told) -> None:
        self._told[conversation_id] = told

    def on_event(
        self, conversation_id: str, event: str, data: Mapping[str, Any]
    ) -> Optional[Exchange]:
        """Follow Home Assistant's chat logs. Returns a finished exchange
        where learning from it is wanted."""
        told = self._told.get(conversation_id)
        if told is None:
            return None
        if event == "deleted":
            del self._told[conversation_id]
            return None
        if event != "content_added":
            return None
        content = data.get("content") or {}
        log = self._logs().get(conversation_id)
        if log is None:
            return None
        if content.get("role") == "user":
            # Home Assistant builds the prompt again when llm_api is missing.
            if told.heard is None or told.heard != self._heard(told.device_id):
                log.llm_api = None
                if told.speaker_id is not None:
                    _take_back_notes(log.content)
            elif told.outdated:
                log.llm_api = None
            return None
        if content.get("role") != "assistant" or not told.learn:
            return None
        answered = (content.get("content") or "").strip()
        if (
            not answered or content.get("tool_calls")
            or content.get("agent_id") != told.agent_id
            or answered.startswith("Error: ") or answered == "(no response)"
        ):
            return None
        asked = next((c.content for c in reversed(log.content) if c.role == "user"), "")
        return Exchange(told, asked, answered, conversation_id) if asked else None
