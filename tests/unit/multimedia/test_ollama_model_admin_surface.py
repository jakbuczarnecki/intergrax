# © Artur Czarnecki. All rights reserved.

"""The public Ollama client factory exposes model administration, never inference."""

from __future__ import annotations

import sys
import types

import pytest
from intergrax.llm_adapters.providers.ollama_client import create_ollama_client

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _FakeSdkClient:
    def __init__(self, host: str, timeout: float | None = None) -> None:
        self.host = host

    def list(self) -> str:
        return f"models@{self.host}"

    def pull(self) -> None: ...

    def show(self) -> None: ...

    def ps(self) -> None: ...

    def chat(self) -> None: ...

    def generate(self) -> None: ...


@pytest.fixture
def _fake_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("ollama")
    module.__dict__["Client"] = _FakeSdkClient
    monkeypatch.setitem(sys.modules, "ollama", module)


@pytest.mark.usefixtures("_fake_sdk")
def test_factory_exposes_model_administration_only() -> None:
    admin = create_ollama_client("http://host:11434")
    assert admin.list() == "models@http://host:11434"
    for inference in ("chat", "generate", "embed", "_client"):
        assert not hasattr(admin, inference)
    assert not hasattr(admin, "version")
