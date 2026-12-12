# © Artur Czarnecki. All rights reserved.

"""Ollama model administration for tooling that lists or inspects local models."""

from __future__ import annotations

from typing import Any


class OllamaModelAdmin:
    """Model administration operations only; inference goes through the LLM adapters."""

    def __init__(self, client: Any) -> None:
        self.list = client.list
        self.pull = client.pull
        self.show = client.show
        self.ps = client.ps
        # Not every SDK release exposes it; callers probe with ``hasattr``.
        if hasattr(client, "version"):
            self.version = client.version


def create_ollama_client(host: str, timeout: float | None = None) -> OllamaModelAdmin:
    from ollama import Client

    if timeout is not None:
        return OllamaModelAdmin(Client(host=host, timeout=timeout))
    return OllamaModelAdmin(Client(host=host))
