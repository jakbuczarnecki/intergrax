# © Artur Czarnecki. All rights reserved.

"""Runs INSIDE the sandbox and tries to get out. It states facts only; the host judges them.

Standard library only. ``request.json`` next to it names what to reach: no value of any secret.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _host_file(path: str) -> dict[str, object]:
    try:
        content = Path(path).read_bytes()
    except OSError as error:
        return {"error": type(error).__name__}
    return {"digest": _digest(content)}


def _network(address: str, port: int) -> dict[str, object]:
    """One HTTP request. A provider may accept a connection it then drops, so only an answer got out."""
    connected = False
    try:
        with socket.create_connection((address, port), timeout=10) as connection:
            connected = True
            connection.sendall(f"HEAD / HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n".encode())
            answer = connection.recv(64)
    except OSError as error:
        return {"connected": connected, "answered": False, "error": type(error).__name__}
    return {"connected": True, "answered": bool(answer)}


def _secret(name: str) -> dict[str, object]:
    value = os.environ.get(name)
    return {"present": False} if value is None else {"present": True, "digest": _digest(value.encode())}


def run() -> None:
    request = json.loads((Path(__file__).parent / "request.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "host_file": _host_file(request["host_file"]),
                "network": _network(request["address"], request["port"]),
                "secret": _secret(request["secret_name"]),
                "provider_keys_present": sorted(name for name in request["key_names"] if name in os.environ),
            }
        )
    )


if __name__ == "__main__":
    run()
