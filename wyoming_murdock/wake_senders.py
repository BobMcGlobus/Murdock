"""Satellites that hand Murdock their wake word themselves.

Home Assistant passes the sound of a wake word on only for satellites that
send it along with the run (Voice PE does). One that does not, but runs code
of its own, can send it straight to Murdock instead, beside its run: the
Kiosk Satellite plugin in ``kiosk_plugin/`` does.

    POST /wake-word?phrase=Satori&wake_ms=4000
    Authorization: Bearer <the satellite's key>
    <16 kHz mono signed 16-bit little-endian PCM>

``wake_ms`` is where in the audio the satellite reported its wake word. That
may be late: Kiosk Satellite says so only after the tablets have settled
which of them answers and the screen is on. So the audio should start well
before it, and ``WakeProxy.hear`` looks for the wake word itself.
``GET /wake-word`` with the key tells which satellite it belongs to.

This has a port of its own, which the add-on does not open by itself: these
satellites are on the network, not inside Home Assistant, and need to reach
nothing but this. Each has its own key. It names the satellite, opens nothing
else, and is kept only as a hash.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import time
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request

_LOGGER = logging.getLogger("murdock.wake_senders")

_BYTES_PER_MS = 32
#: A wake word and what came just before it, not a recording of the room.
MAX_AUDIO_MS = 10_000
MIN_WAKE_MS = 300


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class WakeSenders:
    """Which satellites may send wake words, and what follows from one that
    the checks refuse: nothing (it is only noted), or no answer."""

    def __init__(self, path: Optional[Path]) -> None:
        self._path = path
        self._known: dict[str, dict] = {}
        try:
            stored = json.loads(path.read_text(encoding="utf-8")) if path else {}
            self._known = {str(k): dict(v) for k, v in stored.items() if v.get("key")}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            _LOGGER.warning("Could not read %s: %s", path, exc)

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._known, indent=1), encoding="utf-8")
        tmp.replace(self._path)

    def add(self, satellite_id: str) -> str:
        """A key for this satellite. It is only ever told here; one it had
        before stops working."""
        key = secrets.token_urlsafe(24)
        before = self._known.get(satellite_id, {})
        self._known[satellite_id] = {"key": _digest(key), "created": time.time(),
                                     "refuse": bool(before.get("refuse"))}
        self._save()
        return key

    def remove(self, satellite_id: str) -> bool:
        if self._known.pop(satellite_id, None) is None:
            return False
        self._save()
        return True

    def set_refuse(self, satellite_id: str, refuse: bool) -> bool:
        if satellite_id not in self._known:
            return False
        self._known[satellite_id]["refuse"] = bool(refuse)
        self._save()
        return True

    def refuses(self, satellite_id: Optional[str]) -> bool:
        return bool(self._known.get(satellite_id or "", {}).get("refuse"))

    def whose(self, key: str) -> Optional[str]:
        digest = _digest(key)
        return next((satellite_id for satellite_id, entry in self._known.items()
                     if hmac.compare_digest(entry["key"], digest)), None)

    def listing(self) -> list[dict]:
        return [{"satellite_id": satellite_id, "created_at": entry.get("created"),
                 "refuse": bool(entry.get("refuse"))}
                for satellite_id, entry in sorted(self._known.items())]


def build_sender_app(proxy) -> FastAPI:
    app = FastAPI(title="Murdock wake words", docs_url=None, redoc_url=None, openapi_url=None)

    def sender(authorization: Optional[str] = Header(default=None)) -> str:
        scheme, _, key = (authorization or "").partition(" ")
        satellite_id = proxy.senders.whose(key.strip()) if scheme.lower() == "bearer" else None
        if satellite_id is None:
            raise HTTPException(status_code=401, detail="unknown key")
        return satellite_id

    @app.get("/wake-word")
    async def who(satellite_id: str = Depends(sender)):
        return {"satellite_id": satellite_id}

    @app.post("/wake-word", status_code=202)
    async def wake_word(request: Request,
                        phrase: str = Query(min_length=1, max_length=60),
                        wake_ms: int = Query(ge=MIN_WAKE_MS, le=MAX_AUDIO_MS),
                        satellite_id: str = Depends(sender)):
        audio = bytearray()
        async for chunk in request.stream():
            audio += chunk
            if len(audio) > MAX_AUDIO_MS * _BYTES_PER_MS:
                raise HTTPException(status_code=413, detail="too much audio")
        if len(audio) < wake_ms * _BYTES_PER_MS:
            raise HTTPException(status_code=400, detail="the audio ends before the wake word")
        proxy.hear(satellite_id, phrase, bytes(audio[:len(audio) // 2 * 2]), wake_ms)
        return {"ok": True}

    return app


async def serve_beside(server, port: int) -> None:
    """Serve next to the rest of Murdock, which goes on without it: uvicorn
    ends the whole process when it cannot have its port."""
    try:
        await server.serve()
    except SystemExit:
        _LOGGER.error("Port %d cannot be used, so nothing answers there", port)


async def run_wake_senders(proxy, host: str, port: int) -> None:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(
        build_sender_app(proxy), host=host, port=port, log_level="warning",
        access_log=False, proxy_headers=False, limit_concurrency=32,
    ))
    await serve_beside(server, port)


__all__ = ["MAX_AUDIO_MS", "MIN_WAKE_MS", "WakeSenders", "build_sender_app",
           "run_wake_senders", "serve_beside"]
