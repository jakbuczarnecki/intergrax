# © Artur Czarnecki. All rights reserved.

"""A stand-in for the ``ollama`` SDK and its server: no process is contacted and nothing is measured."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from typing import Any

import pytest

FAKE_MODEL_ID = "llama3.1:8b"
FAKE_DIGEST = "a" * 64


class FakeOllamaServer:
    def __init__(self) -> None:
        self.models = {FAKE_MODEL_ID: FAKE_DIGEST}
        self.reachable = True
        self.hosts: list[str | None] = []
        # One entry per chat call: the keyword arguments the SDK client received.
        self.chats: list[dict[str, Any]] = []
        self.answer: Callable[[list[dict[str, str]]], str] = lambda messages: "notes"
        self.prompt_tokens = 20
        # The transport timeout of the client each chat call ran on.
        self.chat_timeouts: list[float | None] = []
        # Raised by every chat call, as a hung server does once the transport gives up.
        self.chat_error: Exception | None = None

    def client(self, host: str | None = None, timeout: float | None = None) -> Any:
        server = self
        server.hosts.append(host)

        def _list() -> Any:
            if not server.reachable:
                raise ConnectionError("refused")
            served = [types.SimpleNamespace(model=name, digest=digest) for name, digest in server.models.items()]
            return types.SimpleNamespace(models=served)

        def _chat(**kwargs: Any) -> dict[str, Any]:
            server.chats.append(kwargs)
            server.chat_timeouts.append(timeout)
            if server.chat_error is not None:
                raise server.chat_error
            return {
                "model": kwargs["model"],
                "message": {"role": "assistant", "content": server.answer(kwargs["messages"])},
                "done_reason": "stop",
                "prompt_eval_count": server.prompt_tokens,
                "eval_count": 5,
            }

        return types.SimpleNamespace(
            list=_list,
            chat=_chat,
            show=lambda model: {},
            ps=lambda: {},
            pull=lambda model: {},
            _client=types.SimpleNamespace(close=lambda: None),
        )


@pytest.fixture
def fake_ollama(monkeypatch: pytest.MonkeyPatch) -> FakeOllamaServer:
    server = FakeOllamaServer()
    module = types.ModuleType("ollama")
    module.Client = server.client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ollama", module)
    for name in (
        "OLLAMA_HOST",
        "INTERGRAX_PRICE_TABLE",
        "INTERGRAX_PRICE_TABLE_DIGEST",
        "INTERGRAX_PRICE_TABLE_LAB_OVERRIDE",
    ):
        monkeypatch.delenv(name, raising=False)
    return server
