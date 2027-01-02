"""The assistants' memory: Murdock's tools, offered to an agent.

Murdock decides what there is to see and do and for whom
(``murdock/core/memory.py`` in the add-on). This only carries it over.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.helpers import llm

from .api import MurdockApiError
from .const import DOMAIN

try:  # Home Assistant 2026.12 replaced voluptuous.
    import probatio as vol
except ImportError:
    import voluptuous as vol

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .coordinator import MurdockCoordinator


def _schema(parameters: dict[str, dict[str, Any]]) -> vol.Schema:
    fields = {}
    for name, spec in parameters.items():
        marker = vol.Required if spec.get("required") else vol.Optional
        if spec.get("options"):
            kind: Any = vol.In(spec["options"])
        elif spec.get("type") == "integer":
            kind = vol.Coerce(int)
        else:
            kind = str
        fields[marker(name, description=spec.get("description"))] = kind
    return vol.Schema(fields)


class MemoryTool(llm.Tool):
    """One of Murdock's tools, bound to the person the prompt was built for."""

    integration = DOMAIN

    def __init__(
        self, coordinator: MurdockCoordinator, spec: dict[str, Any],
        speaker_id: int | None, agent: str,
    ) -> None:
        self.name = spec["name"]
        self.description = spec.get("description")
        self.parameters = _schema(spec.get("parameters") or {})
        if hasattr(llm, "ToolAnnotations"):
            self.annotations = llm.ToolAnnotations(
                read_only=self.name == "recall",
                destructive=self.name == "forget",
                open_world=False,
            )
        self._coordinator = coordinator
        self._speaker_id = speaker_id
        self._agent = agent

    async def async_call(
        self, hass: HomeAssistant, tool_input: llm.ToolInput, llm_context: llm.LLMContext
    ) -> Any:
        try:
            result = await self._coordinator.api.memory_tool(
                self.name, tool_input.tool_args, self._speaker_id, self._agent
            )
        except MurdockApiError:
            result = {"error": "Das Gedächtnis ist gerade nicht erreichbar."}
        if hasattr(llm, "ToolResult"):
            return llm.ToolResult(data=result, error="error" in result)
        return result
