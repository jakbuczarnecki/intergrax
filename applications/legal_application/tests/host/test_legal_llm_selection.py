# © Artur Czarnecki. All rights reserved.

"""The shipped legal host takes its LLM from the documented settings and selects none on its own."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.llm_adapters.contracts.llm_provider import llm_provider_slug
from intergrax.llm_adapters.llm_provider_registry import LLMAdapterRegistry
from intergrax.llm_adapters.registry.registration_contract import LLMProviderNotConfiguredError
from testing_support.builder import MeteringFakeLLMAdapter
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_recording_otlp_transport,
)

from legal_application.host.main import create_legal_process_app
from legal_application.host.settings import LegalBackendSettings
from legal_application.tests.legal_reference_lifecycle import activated_legal_composition

pytestmark = pytest.mark.unit

_LLM_ENV = ("LEGAL_LLM_PROVIDER", "LEGAL_LLM_MODEL", "INTERGRAX_LLM_PROVIDER", "INTERGRAX_LLM_MODEL")


def _host_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, llm_env: dict[str, str]) -> None:
    install_diagnostic_cursor_secret(monkeypatch)
    install_recording_otlp_transport(monkeypatch)
    for name in _LLM_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "INTERGRAX_QDRANT_TENANT_ID": "tenant-a",
        "LEGAL_HOST_TENANT_ID": "tenant-a",
        "LEGAL_RUNTIME_EVENTS_DB_PATH": str(tmp_path / "events.db"),
        "LEGAL_OBSERVABILITY_OTLP_ENDPOINT": "http://127.0.0.1:4317",
        **llm_env,
    }.items():
        monkeypatch.setenv(name, value)


def _build_host(tmp_path: Path) -> None:
    settings = LegalBackendSettings.from_env()
    with activated_legal_composition(settings, tmp_path) as (composition, _):
        create_legal_process_app(process_composition=composition, settings=settings)


@pytest.mark.parametrize(
    ("llm_env", "selected"),
    [
        ({"LEGAL_LLM_PROVIDER": "vllm", "LEGAL_LLM_MODEL": "legal-model"}, ("vllm", "legal-model")),
        (
            {
                "LEGAL_LLM_PROVIDER": "vllm",
                "LEGAL_LLM_MODEL": "legal-model",
                "INTERGRAX_LLM_PROVIDER": "openai",
                "INTERGRAX_LLM_MODEL": "platform-model",
            },
            ("vllm", "legal-model"),
        ),
        (
            {"INTERGRAX_LLM_PROVIDER": "openai", "INTERGRAX_LLM_MODEL": "platform-model"},
            ("openai", "platform-model"),
        ),
    ],
    ids=["legal-only", "legal-wins", "platform-only"],
)
def test_host_binds_the_selected_provider_and_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    llm_env: dict[str, str],
    selected: tuple[str, str],
) -> None:
    _host_env(monkeypatch, tmp_path, llm_env)
    created: set[tuple[str, object]] = set()
    adapter = MeteringFakeLLMAdapter()

    def record(provider: str, **kwargs: object) -> MeteringFakeLLMAdapter:
        created.add((llm_provider_slug(provider), kwargs.get("model")))
        return adapter

    monkeypatch.setattr(LLMAdapterRegistry, "create", record)

    _build_host(tmp_path)

    assert created == {selected}


def test_host_without_a_selection_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _host_env(monkeypatch, tmp_path, {})

    with pytest.raises(LLMProviderNotConfiguredError):
        _build_host(tmp_path)


def test_host_with_an_unknown_provider_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _host_env(monkeypatch, tmp_path, {"LEGAL_LLM_PROVIDER": "no-such-provider"})

    with pytest.raises(ValueError, match="no-such-provider"):
        _build_host(tmp_path)
