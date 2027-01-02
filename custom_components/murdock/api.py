"""HTTP client for Murdock's FastAPI (plan §6).

Thin async wrapper — no retries, short timeouts. Murdock being down must
never stall HA: callers treat every error as "proxy unreachable" and
keep working from their last known state (source, not dependency).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import aiohttp

from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

_LOGGER = logging.getLogger(__name__)

_TIMEOUT = aiohttp.ClientTimeout(total=10)
# Somebody is waiting for an answer. Murdock takes a few milliseconds.
_PROMPT_TIMEOUT = aiohttp.ClientTimeout(total=1)
_TOOL_TIMEOUT = aiohttp.ClientTimeout(total=4)


class MurdockApiError(Exception):
    """Raised when the proxy is unreachable or answers with an error."""


class MurdockAuthError(MurdockApiError):
    """The proxy refused the token (missing or wrong)."""


class MurdockApiClient:
    """Client against Murdock's REST API."""

    def __init__(
        self, hass: HomeAssistant, base_url: str, token: str | None = None
    ) -> None:
        self._session = async_get_clientsession(hass)
        self._base_url = base_url.rstrip("/")
        self._token = token or None

    @property
    def base_url(self) -> str:
        return self._base_url

    async def _request(
        self, method: str, path: str, json: Any | None = None,
        timeout: aiohttp.ClientTimeout = _TIMEOUT,
    ) -> Any:
        headers = {}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        url = f"{self._base_url}{path}"
        started = time.monotonic()
        for attempt in (1, 2):
            try:
                async with self._session.request(
                    method, url, json=json, headers=headers, timeout=timeout
                ) as resp:
                    if resp.status >= 400:
                        error = MurdockAuthError if resp.status == 401 else MurdockApiError
                        body = (await resp.text())[:200]
                        raise error(f"{method} {url} → {resp.status}: {body}")
                    return await resp.json()
            except MurdockApiError:
                raise
            except aiohttp.ClientConnectionError as exc:
                # A pooled connection the server had already closed fails
                # at once with a reset or disconnect; a fresh one usually
                # works. Only that is retried — a timeout is not.
                if attempt == 1:
                    _LOGGER.debug(
                        "%s %s: %s on a pooled connection — retrying fresh",
                        method, url, type(exc).__name__,
                    )
                    continue
                raise MurdockApiError(
                    f"{method} {url} failed after "
                    f"{(time.monotonic() - started) * 1000:.0f} ms: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            except Exception as exc:
                raise MurdockApiError(
                    f"{method} {url} failed after "
                    f"{(time.monotonic() - started) * 1000:.0f} ms: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        raise MurdockApiError(f"{method} {url} failed")  # pragma: no cover

    async def get_version(self) -> str:
        return str((await self.get_version_info()).get("version", ""))

    async def get_version_info(self) -> dict[str, Any]:
        """Version plus, when Murdock runs as an add-on, its internal URL."""
        data = await self._request("GET", "/api/version")
        return data if isinstance(data, dict) else {}

    async def get_satellites(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/api/satellites")
        return list(data.get("satellites", []))

    async def get_state(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/api/state")
        return list(data.get("satellites", []))

    async def get_vocabulary_meta(self) -> dict[str, Any]:
        return await self._request("GET", "/api/vocabulary")

    async def push_vocabulary(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request("POST", "/api/vocabulary", json=payload)

    async def memory_context(
        self, *, satellite_id: str | None, user_id: str | None,
        agent: str, agent_name: str, on_behalf_of: str | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """The memory block for an agent's prompt, its tools and the briefing."""
        return await self._request(
            "POST", "/api/memory/context", timeout=_PROMPT_TIMEOUT,
            json={"satellite_id": satellite_id, "user_id": user_id,
                  "agent": agent, "agent_name": agent_name,
                  "on_behalf_of": on_behalf_of, "conversation_id": conversation_id},
        )

    async def briefing(self, speaker: str | None) -> dict[str, Any]:
        """The prepared briefing, with what concerns one person if named."""
        return await self._request("POST", "/api/briefing/read", json={"speaker": speaker})

    async def who(self, *, satellite_id: str | None, user_id: str | None) -> dict[str, Any]:
        """Who is talking, if Murdock is sure enough for personal things."""
        return await self._request(
            "POST", "/api/memory/who", timeout=_PROMPT_TIMEOUT,
            json={"satellite_id": satellite_id, "user_id": user_id},
        )

    async def memory_tool(
        self, tool: str, args: dict[str, Any], speaker_id: int | None, agent: str
    ) -> dict[str, Any]:
        return await self._request(
            "POST", "/api/memory/tool", timeout=_TOOL_TIMEOUT,
            json={"tool": tool, "args": args, "speaker_id": speaker_id, "agent": agent},
        )

    async def memory_turn(
        self, asked: str, answered: str, speaker_id: int | None, agent: str,
        conversation_id: str | None = None,
    ) -> None:
        """An exchange to learn from."""
        await self._request(
            "POST", "/api/memory/turn",
            json={"asked": asked, "answered": answered,
                  "speaker_id": speaker_id, "agent": agent,
                  "conversation_id": conversation_id},
        )
