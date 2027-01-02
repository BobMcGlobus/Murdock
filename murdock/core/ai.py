"""Murdock's own AI: a small language model for work nobody is waiting for.

Looking after the memory, the briefing, hearing mistakes and the health check
need a model now and then. It is either a Home Assistant AI task or any service with OpenAI's chat
API, which OpenRouter, OpenAI, Google, Ollama and most others speak.

Every request is counted. Once the last 24 hours have used up the limit, the
next one is refused: a loop or a talkative model must not run up a bill. The
requests themselves are never stored, only how large they were.
"""

from __future__ import annotations

import json
import logging
import re
import time
from threading import RLock
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from urllib.parse import urlsplit

import httpx

from murdock.core.db import get_setting, set_setting

if TYPE_CHECKING:
    from murdock.core.context import AppContext

_LOGGER = logging.getLogger("murdock.ai")

HOME_ASSISTANT, API = "homeassistant", "api"
SOURCES = (HOME_ASSISTANT, API)

DEFAULT_DAILY_TOKENS = 50_000
MAX_ANSWER_TOKENS = 4_000
KEEP_CALLS_DAYS = 30
TIMEOUT_SECONDS = 120.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    purpose TEXT NOT NULL,
    model TEXT NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    ms REAL NOT NULL,
    error TEXT
);
"""


class LimitReached(RuntimeError):
    """The last 24 hours used up what was allowed."""


def listed(answer: Any, key: str) -> List[Dict[str, Any]]:
    """The list ``key`` in an answer that should be ``{key: [{…}, …]}``,
    which may come in a code block or with a sentence around it. Raises
    ``RuntimeError`` where there is none."""
    if isinstance(answer, str):
        found = re.search(r"\{.*\}", answer, re.DOTALL)
        try:
            answer = json.loads(found.group()) if found else None
        except ValueError:
            answer = None
    items = answer.get(key) if isinstance(answer, dict) else None
    if not isinstance(items, list):
        raise RuntimeError(f"the AI did not answer with a list of {key}")
    return [item for item in items if isinstance(item, dict)]


def _roughly(text: str) -> int:
    """Tokens of a text, for services that do not count them."""
    return len(text) // 4 + 1


def _origin(url: str) -> tuple:
    parts = urlsplit(url)
    return parts.scheme, parts.hostname, parts.port


class InternalAI:
    """One question at a time to the model chosen in the web interface."""

    def __init__(self, ctx: "AppContext") -> None:
        self.ctx = ctx
        self._lock = RLock()
        self._client: Optional[httpx.AsyncClient] = None
        with self._lock:
            ctx.db.executescript(_SCHEMA)
            ctx.db.commit()

    # --- Settings --------------------------------------------------------------

    def _get(self, key: str, default: str = "") -> str:
        value = get_setting(self.ctx.db, f"ai_{key}")
        return default if value is None else value

    def _set(self, key: str, value: str) -> None:
        set_setting(self.ctx.db, f"ai_{key}", value)

    @property
    def source(self) -> str:
        value = self._get("source", HOME_ASSISTANT)
        return value if value in SOURCES else HOME_ASSISTANT

    @property
    def daily_tokens(self) -> int:
        try:
            return max(0, int(self._get("daily_tokens", str(DEFAULT_DAILY_TOKENS))))
        except ValueError:
            return DEFAULT_DAILY_TOKENS

    @property
    def ready(self) -> bool:
        if self.source == API:
            return bool(self._get("base_url") and self._get("model"))
        return bool(self.ctx.ha and self.ctx.ha.configured)

    def configure(
        self, *, source: Optional[str] = None, base_url: Optional[str] = None,
        model: Optional[str] = None, api_key: Optional[str] = None,
        clear_key: bool = False, daily_tokens: Optional[int] = None,
    ) -> None:
        """Change what is given. An empty key means "leave it", so a form
        that never shows the key cannot wipe it."""
        if source is not None and source not in SOURCES:
            raise ValueError("source")
        if base_url is not None:
            base_url = base_url.strip().rstrip("/")
            parts = urlsplit(base_url)
            if base_url and (parts.scheme not in ("http", "https") or not parts.hostname
                             or parts.username or parts.query or parts.fragment):
                raise ValueError("not a usable address")
            # A key belongs to the service it was entered for.
            if _origin(base_url) != _origin(self._get("base_url")):
                clear_key = True
            self._set("base_url", base_url)
        if clear_key:
            self._set("api_key", "")
        if api_key and api_key.strip():
            self._set("api_key", api_key.strip())
        if source is not None:
            self._set("source", source)
        if model is not None:
            self._set("model", model.strip())
        if daily_tokens is not None:
            self._set("daily_tokens", str(max(0, int(daily_tokens))))

    def status(self) -> Dict[str, Any]:
        """Everything the web interface shows; of the key only whether there
        is one."""
        since = time.time() - 86400
        with self._lock:
            used = self.ctx.db.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(tokens_in + tokens_out), 0) AS tokens "
                "FROM ai_calls WHERE created_at > ?", (since,)).fetchone()
            last = self.ctx.db.execute(
                "SELECT created_at, purpose, model, tokens_in, tokens_out, ms, error "
                "FROM ai_calls ORDER BY id DESC LIMIT 1").fetchone()
        return {
            "source": self.source, "base_url": self._get("base_url"),
            "model": self._get("model"), "key_set": bool(self._get("api_key")),
            "daily_tokens": self.daily_tokens, "ready": self.ready,
            "calls_24h": used["n"], "tokens_24h": used["tokens"],
            "last": dict(last) if last else None,
        }

    # --- Asking ------------------------------------------------------------------

    async def ask(self, purpose: str, instructions: str) -> Any:
        """The model's answer. Raises ``RuntimeError`` when there is none.

        Everything goes to the one service that was chosen: the API, or the
        AI task in Home Assistant, where empty means the one it prefers.
        """
        ai_task = self.ctx.memory.ai_task
        spent = self.status()["tokens_24h"]
        if spent + _roughly(instructions) > self.daily_tokens:
            raise LimitReached(
                f"daily limit reached: {spent} of {self.daily_tokens} tokens used")
        started = time.monotonic()
        model, counted, error = ai_task or HOME_ASSISTANT, {}, None
        answer: Any = ""
        try:
            if self.source == API:
                model = self._get("model")
                answer, counted = await self._ask_api(instructions)
            else:
                answer = await self.ctx.ha.generate_data(
                    f"Murdock: {purpose}", instructions, ai_task or None,
                    timeout=TIMEOUT_SECONDS)
            return answer
        except RuntimeError as exc:
            error = str(exc)[:200]
            raise
        finally:
            self._count(
                purpose, model, counted.get("prompt_tokens") or _roughly(instructions),
                counted.get("completion_tokens") or (_roughly(str(answer)) if answer else 0),
                (time.monotonic() - started) * 1000, error)

    def _count(
        self, purpose: str, model: str, tokens_in: int, tokens_out: int, ms: float,
        error: Optional[str],
    ) -> None:
        now = time.time()
        with self._lock:
            self.ctx.db.execute(
                "INSERT INTO ai_calls(created_at, purpose, model, tokens_in, tokens_out, ms, "
                "error) VALUES(?, ?, ?, ?, ?, ?, ?)",
                (now, purpose, model, int(tokens_in), int(tokens_out), round(ms, 1), error))
            self.ctx.db.execute("DELETE FROM ai_calls WHERE created_at < ?",
                                (now - KEEP_CALLS_DAYS * 86400,))
            self.ctx.db.commit()
        _LOGGER.info("%s via %s: %d + %d tokens in %.0f ms%s", purpose, model, tokens_in,
                     tokens_out, ms, f", failed: {error}" if error else "")

    async def _ask_api(self, instructions: str) -> "tuple[str, Dict[str, Any]]":
        if not self.ready:
            raise RuntimeError("no address or model set for the AI")
        body: Dict[str, Any] = {
            "model": self._get("model"),
            "messages": [{"role": "user", "content": instructions}],
            "max_tokens": MAX_ANSWER_TOKENS,
        }
        response = await self._post(body)
        if response.status_code == 400 and "max_completion_tokens" in response.text:
            # OpenAI renamed it for its newer models, the others did not.
            body["max_completion_tokens"] = body.pop("max_tokens")
            response = await self._post(body)
        if response.status_code in (401, 403):
            raise RuntimeError("the AI service refused the key")
        if response.status_code == 404:
            raise RuntimeError("the AI service knows no such address or model")
        if response.status_code >= 300:
            raise RuntimeError(f"the AI service answered {response.status_code}: "
                               f"{self._without_key(response.text)[:200]}")
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("the AI service answered something else") from exc
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("the AI service answered nothing")
        return text, usage if isinstance(usage, dict) else {}

    async def _post(self, body: Dict[str, Any]) -> httpx.Response:
        if self._client is None:
            # Redirects stay off: the key must not follow one elsewhere.
            self._client = httpx.AsyncClient(timeout=TIMEOUT_SECONDS, follow_redirects=False)
        key = self._get("api_key")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            return await self._client.post(
                f"{self._get('base_url')}/chat/completions", json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"the AI service did not answer: {type(exc).__name__}") from exc

    def _without_key(self, text: str) -> str:
        key = self._get("api_key")
        return text.replace(key, "…") if key else text

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
