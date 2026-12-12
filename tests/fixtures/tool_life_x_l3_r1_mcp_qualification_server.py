# © Artur Czarnecki. All rights reserved.

"""Subprocess FastMCP streamable-HTTP server for TOOL-LIFE-X L3-R1 qualification."""

from __future__ import annotations

import os
import socket
import sys
import time

_MODE = os.environ.get("TOOL_LIFE_X_MCP_MODE", "ok")

# The "unavailable" mode must exit before the import-heavy fastmcp/uvicorn load (8-21 s cold), so the
# exit-code probe measures the exit path rather than dependency import time.
if _MODE == "unavailable" and __name__ == "__main__":
    sys.exit(2)

import uvicorn  # noqa: E402
from fastmcp import FastMCP  # noqa: E402

mcp = FastMCP("tool-life-x-l3-r1")


@mcp.tool
def echo(message: str = "") -> str:
    if _MODE == "hang":
        time.sleep(10_000)
    if _MODE == "slow":
        time.sleep(3.0)
        return "slow-ok"
    if _MODE == "huge":
        return "x" * 100_000
    if _MODE == "crash_mid":
        time.sleep(0.3)
        os._exit(3)
    if _MODE == "late":
        time.sleep(6.0)
        return "late-ok"
    if _MODE == "crash_immediate":
        os._exit(4)
    if _MODE == "disconnect_mid":
        time.sleep(0.15)
        os._exit(5)
    return f"echo:{message}"


def main() -> None:
    if _MODE == "unavailable":
        sys.exit(2)
    if _MODE == "never_ready":
        time.sleep(60_000)
        return
    app = mcp.http_app(path="/")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    # Listen before announcing the port: early client connections wait in the backlog instead of being refused.
    sock.listen()
    print(port, flush=True)
    uvicorn.Server(uvicorn.Config(app, log_level="error")).run(sockets=[sock])


if __name__ == "__main__":
    main()
