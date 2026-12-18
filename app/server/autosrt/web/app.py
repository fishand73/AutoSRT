"""FastAPI application factory with bulletproof fnOS Unified Gateway asset/API routing."""

from __future__ import annotations

import logging
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from ..config import RuntimePaths
from ..version import APP_NAME, __version__
from .routes_settings import router as settings_router
from .routes_system import router as system_router
from .routes_tasks import router as tasks_router
from .state import build_services


# Guarantee strict browser MIME types even on minimal Linux hosts lacking /etc/mime.types
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("image/png", ".png")

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger("autosrt.web")


class NoCacheStaticFiles(StaticFiles):
    """StaticFiles subclass that disables browser heuristic caching so upgrades apply immediately in fnOS iframe."""

    async def get_response(self, path: str, scope: dict[str, Any]):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response


class GatewayPrefixMiddleware:
    """
    ASGI middleware supporting BOTH fnOS Unified Gateway (/app/autosrt) and local dev (/).
    Handles both cases cleanly:
      - Gateway forwards full path (/app/autosrt/static/...) -> strips prefix cleanly
      - Gateway already strips prefix before forwarding (/static/...) -> still injects public base prefix into HTML
    """

    def __init__(self, app: Any, prefix: str = "/app/autosrt") -> None:
        self.app = app
        self.prefix = prefix.rstrip("/") if prefix else ""

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") in ("http", "websocket"):
            path: str = scope.get("path", "") or "/"
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in (scope.get("headers") or [])
            }
            is_gateway = False
            detected_prefix = ""

            if self.prefix and (path == self.prefix or path.startswith(f"{self.prefix}/")):
                is_gateway = True
                detected_prefix = self.prefix
                new_path = path[len(self.prefix) :] or "/"
                scope = dict(scope)
                scope["path"] = new_path
                raw_path = scope.get("raw_path")
                if isinstance(raw_path, (bytes, bytearray)):
                    prefix_bytes = self.prefix.encode("utf-8")
                    if raw_path == prefix_bytes:
                        scope["raw_path"] = b"/"
                    elif raw_path.startswith(prefix_bytes + b"/"):
                        scope["raw_path"] = raw_path[len(prefix_bytes) :] or b"/"
            elif headers.get("x-forwarded-prefix"):
                is_gateway = True
                detected_prefix = headers["x-forwarded-prefix"].rstrip("/")
            elif "x-trim-userid" in headers or "x-trim-username" in headers or os.environ.get("AUTOSRT_FNOS_ENV") == "1":
                if self.prefix:
                    is_gateway = True
                    detected_prefix = self.prefix

            if "state" not in scope or not isinstance(scope["state"], dict):
                scope = dict(scope)
                scope["state"] = {}
            else:
                scope = dict(scope)
                scope["state"] = dict(scope["state"])
            scope["state"]["base_prefix"] = detected_prefix if is_gateway else ""

            async def _send_wrapper(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start" and message.get("status") == 404:
                    logger.warning(
                        "404 Not Found: orig_path=%s rewritten_path=%s base_prefix=%s",
                        path,
                        scope.get("path"),
                        detected_prefix,
                    )
                await send(message)

            await self.app(scope, receive, _send_wrapper)
            return

        await self.app(scope, receive, send)


def _render_index_html(base_prefix: str) -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    raw = index_path.read_text(encoding="utf-8")
    prefix = base_prefix.rstrip("/") if base_prefix else ""
    html = (
        raw.replace("__AUTOSRT_BASE__", prefix)
        .replace("__AUTOSRT_VERSION__", __version__)
    )
    return HTMLResponse(
        content=html,
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        },
    )


def create_app(
    paths: RuntimePaths | None = None,
    *,
    start_background: bool = True,
    gateway_prefix: str = "/app/autosrt",
) -> FastAPI:
    services = build_services(paths)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services
        if start_background:
            await services.worker.start()
            await services.watcher.start()
        try:
            yield
        finally:
            if start_background:
                await services.watcher.stop()
                await services.worker.stop()

    app = FastAPI(
        title=f"{APP_NAME} for fnOS",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.services = services

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if gateway_prefix:
        app.add_middleware(GatewayPrefixMiddleware, prefix=gateway_prefix)

    app.include_router(system_router)
    app.include_router(tasks_router)
    app.include_router(settings_router)

    @app.get("/api/health")
    async def health(request: Request):
        return {
            "status": "ok",
            "app": APP_NAME,
            "version": __version__,
            "base_prefix": getattr(request.state, "base_prefix", ""),
        }

    if STATIC_DIR.exists():
        # Versioned mount busts browser cache for ALL relative ES module imports automatically on every upgrade
        app.mount(
            f"/static/v/{__version__}",
            NoCacheStaticFiles(directory=str(STATIC_DIR)),
            name="static_versioned",
        )
        app.mount("/static", NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        async def index(request: Request):
            base_prefix = getattr(request.state, "base_prefix", "")
            return _render_index_html(base_prefix)

        @app.get("/{full_path:path}")
        async def spa_fallback(request: Request, full_path: str):
            if full_path.startswith("api/") or full_path == "api":
                raise HTTPException(status_code=404, detail="API endpoint not found")
            if full_path.startswith("static/"):
                rel = full_path[len("static/") :]
                if rel.startswith(f"v/{__version__}/"):
                    rel = rel[len(f"v/{__version__}/") :]
                cand = (STATIC_DIR / rel).resolve()
                if str(cand).startswith(str(STATIC_DIR.resolve())) and cand.exists() and cand.is_file():
                    media_type, _ = mimetypes.guess_type(str(cand))
                    return FileResponse(
                        str(cand),
                        media_type=media_type,
                        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
                    )
                raise HTTPException(status_code=404, detail="Static asset not found")
            cand = (STATIC_DIR / full_path).resolve()
            if str(cand).startswith(str(STATIC_DIR.resolve())) and cand.exists() and cand.is_file():
                media_type, _ = mimetypes.guess_type(str(cand))
                return FileResponse(str(cand), media_type=media_type)
            base_prefix = getattr(request.state, "base_prefix", "")
            return _render_index_html(base_prefix)

    return app


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
