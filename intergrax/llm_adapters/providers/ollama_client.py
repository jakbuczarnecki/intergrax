# © Artur Czarnecki. All rights reserved.

"""Raw Ollama client construction for tooling that lists or inspects local models."""

from __future__ import annotations

from typing import Any


def create_ollama_client(host: str, timeout: float | None = None) -> Any:
    from ollama import Client

    if timeout is not None:
        return Client(host=host, timeout=timeout)
    return Client(host=host)
