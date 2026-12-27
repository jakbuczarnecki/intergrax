# © Artur Czarnecki. All rights reserved.

"""The MCP endpoint answers its mount path with and without the trailing slash.

The platform wrapper app mounts MCP at the mount path and the API host at ``/``, so the bare
mount path would reach the API host and answer 404. A redirect is not used: MCP clients post
with an ``Authorization`` header that a redirect may drop.
"""

from __future__ import annotations

from starlette.types import ASGIApp, Receive, Scope, Send


class McpMountPathMiddleware:
    def __init__(self, app: ASGIApp, *, mount_path: str) -> None:
        self._app = app
        self._bare = mount_path.rstrip("/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] == self._bare:
            path = f"{self._bare}/"
            scope = {**scope, "path": path, "raw_path": path.encode()}
        await self._app(scope, receive, send)
