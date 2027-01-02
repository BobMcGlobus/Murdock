"""FastAPI application for Murdock Web UI."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from murdock import __version__
from murdock.core.context import AppContext

from .auth import ApiAuth, AuthMiddleware
from .routes_auth import router as auth_router
from .routes_briefing import router as briefing_router
from .routes_hearing import router as hearing_router
from .routes_backup import router as backup_router
from .routes_integration import router as integration_router
from .routes_assistant import ai_router, board_router, checkup_router
from .routes_memory import router as memory_router
from .routes_stt_services import router as stt_services_router
from .routes_recognition import router as recognition_router
from .routes_settings import router as settings_router
from .routes_status import router as status_router
from .routes_speakers import router as speakers_router
from .routes_unknown import router as unknown_router
from .routes_voice_training import router as voice_training_router
from .routes_wake import router as wake_router

_LOGGER = logging.getLogger("murdock.api")

_STATIC_DIR = Path(__file__).parent.parent / "ui" / "static"


async def _keep_rooms_current(context: AppContext) -> None:
    """Rooms get renamed, and Home Assistant may start after Murdock."""
    while True:
        answered = await context.refresh_satellite_rooms()
        await asyncio.sleep(600 if answered else 60)


def create_app(context: AppContext, auth: Optional[ApiAuth] = None) -> FastAPI:
    """Build the FastAPI application bound to an :class:`AppContext`."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        rooms = asyncio.create_task(_keep_rooms_current(context))
        learning = asyncio.create_task(context.learner.run())
        checking = asyncio.create_task(context.health.run())
        briefing = asyncio.create_task(context.briefing.run())
        hearing = asyncio.create_task(context.hearing.run())
        # Satellites an earlier run left with their microphone off.
        context.quiet.touch()
        yield
        rooms.cancel()
        learning.cancel()
        checking.cancel()
        briefing.cancel()
        hearing.cancel()
        await context.ai.close()
        context.quiet.close()

    app = FastAPI(
        title="Murdock",
        description="Speaker recognition proxy for Home Assistant",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.context = context
    app.state.auth = auth or ApiAuth.from_settings(context.settings)

    # No CORS: the UI is same-origin and the integration calls server to server.
    app.add_middleware(AuthMiddleware, auth=app.state.auth)

    app.include_router(auth_router)
    app.include_router(status_router)
    app.include_router(speakers_router)
    app.include_router(unknown_router)
    app.include_router(settings_router)
    app.include_router(recognition_router)
    app.include_router(backup_router)
    app.include_router(integration_router)
    app.include_router(memory_router)
    app.include_router(ai_router)
    app.include_router(checkup_router)
    app.include_router(board_router)
    app.include_router(briefing_router)
    app.include_router(hearing_router)
    app.include_router(stt_services_router)
    app.include_router(voice_training_router)
    app.include_router(wake_router)

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "speakers": len(context.speakers.list_speakers()),
        }

    if _STATIC_DIR.exists():
        app.mount(
            "/static",
            StaticFiles(directory=str(_STATIC_DIR)),
            name="static",
        )

        # Cache the raw HTML once — we template-replace per request, but
        # the file itself is tiny and never changes at runtime.
        _INDEX_HTML = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")

        @app.get("/", include_in_schema=False)
        async def index(request: Request) -> HTMLResponse:
            # Home Assistant's ingress proxy forwards requests with an
            # X-Ingress-Path header pointing at the rewritten base (e.g.
            # ``/api/hassio_ingress/<token>``). We inject that into
            # window.API_BASE so the SPA's absolute /api/... fetches get
            # re-routed through ingress instead of hitting HA's own API.
            ingress_path = request.headers.get("X-Ingress-Path", "")
            ingress_path = ingress_path.rstrip("/")
            html = _INDEX_HTML.replace("__API_BASE__", ingress_path)
            # Cache-bust CSS/JS per release so an add-on update never leaves
            # stale assets in the browser.
            html = html.replace("__VERSION__", __version__)
            return HTMLResponse(html)
    else:
        _LOGGER.warning("UI static dir not found at %s", _STATIC_DIR)

    return app
