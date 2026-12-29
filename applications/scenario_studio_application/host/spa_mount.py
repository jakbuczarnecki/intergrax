# © Artur Czarnecki. All rights reserved.

"""Serve the built web client (``web/dist``) behind the API, with a fallback for its deep links.

The files are listed once at start and only listed files are served, so a request path never
becomes a filesystem path. The mount answers only when no route of the host matches, and never
under a path of the host's own doors.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from fastapi import FastAPI
from starlette.responses import FileResponse, PlainTextResponse
from starlette.types import Receive, Scope, Send

_LOGGER = logging.getLogger(__name__)

DEFAULT_WEB_DIST_DIR = Path(__file__).resolve().parents[1] / "web" / "dist"

#: Paths the web client never answers, whether or not a route exists there.
RESERVED_PATHS = ("/v1", "/mcp", "/health", "/ready", "/docs", "/redoc", "/openapi.json")

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

# Fixed here: the operating system's type table (the Windows registry) may name scripts text/plain,
# which nosniff makes a browser refuse.
_MEDIA_TYPES = {
    ".css": "text/css",
    ".html": "text/html",
    ".js": "text/javascript",
    ".json": "application/json",
    ".svg": "image/svg+xml",
}
_ASSETS = "/assets/"


def _listed_files(dist_dir: Path) -> dict[str, Path]:
    root = dist_dir.resolve()
    return {
        f"/{path.relative_to(root).as_posix()}": path
        for path in root.rglob("*")
        if path.is_file() and path.resolve().is_relative_to(root)
    }


def _under(path: str, prefixes: Iterable[str]) -> bool:
    return any(path == prefix or path.startswith(f"{prefix}/") for prefix in prefixes)


def mount_studio_spa(app: FastAPI, dist_dir: Path, *, reserved_paths: Iterable[str] = ()) -> bool:
    """Mount the build in ``dist_dir``; without a build the host starts without the web client."""
    files = _listed_files(dist_dir) if (dist_dir / "index.html").is_file() else {}
    index = files.get("/index.html")
    if index is None:
        _LOGGER.warning("scenario studio web client not served: no build (index.html) in %s", dist_dir)
        return False
    reserved = (*RESERVED_PATHS, *(path.rstrip("/") for path in reserved_paths if path.rstrip("/")))
    not_found = app.router.default

    async def serve(scope: Scope, receive: Receive, send: Send) -> None:
        path = str(scope.get("path", ""))
        if scope["type"] != "http" or scope["method"] not in ("GET", "HEAD") or _under(path, reserved):
            await not_found(scope, receive, send)
            return
        file = files.get(path)
        if file is None and path.startswith(_ASSETS):
            # A missing asset is an error, never the page.
            await PlainTextResponse("Not Found", status_code=404, headers=SECURITY_HEADERS)(scope, receive, send)
            return
        file = file or index
        # Asset names carry a content hash; everything else must be asked again.
        cache = "public, max-age=31536000, immutable" if path.startswith(_ASSETS) else "no-cache"
        response = FileResponse(
            file,
            media_type=_MEDIA_TYPES.get(file.suffix),
            headers={**SECURITY_HEADERS, "Cache-Control": cache},
        )
        await response(scope, receive, send)

    # The router's last resort: every route, and its slash redirect, is tried first.
    app.router.default = serve
    return True
