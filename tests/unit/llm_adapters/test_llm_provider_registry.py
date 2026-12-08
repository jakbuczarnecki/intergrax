# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider
from intergrax.llm_adapters.llm_provider_registry import (
    LLMAdapterDependencyError,
    LLMAdapterRegistry,
)
from intergrax.llm_adapters.providers.native_ollama_adapter import NativeOllamaAdapter
from intergrax.llm_adapters.providers.ollama_adapter import LangChainOllamaAdapter
from intergrax.llm_adapters.registry.catalog_capabilities import (
    unwrap_catalog_capability_adapter,
)
from intergrax.llm_adapters.registry.registration_contract import LLMAdapterRegistrationSpec
from intergrax.utils.attribute_access import optional
from tests.unit.llm_adapters.registry_state_test_support import (
    RegistryStateSnapshot,
    restore_registry_state,
    snapshot_registry_state,
)

pytestmark = pytest.mark.unit


_Factory = Callable[..., LLMAdapter]


class _TestAdapter(BaseLLMAdapter):
    provider = "unit-test"
    model = "unit-test"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.kwargs = dict(kwargs)

    @property
    def context_window_tokens(self) -> int:
        return 1

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        return build_adapter_response(content="ok")


@pytest.fixture()
def _restore_registry_state() -> Iterator[RegistryStateSnapshot]:
    snapshot = snapshot_registry_state()
    try:
        yield snapshot
    finally:
        restore_registry_state(snapshot)


def test_normalize_provider_accepts_enum_values(_restore_registry_state: dict[str, Any]) -> None:
    key = LLMAdapterRegistry._normalize_provider(LLMProvider.OPENAI)
    assert key == LLMProvider.OPENAI.value


def test_normalize_provider_strips_and_lowercases(_restore_registry_state: dict[str, Any]) -> None:
    key = LLMAdapterRegistry._normalize_provider("  OpEnAI  ")
    assert key == "openai"


def test_normalize_provider_rejects_empty(_restore_registry_state: dict[str, Any]) -> None:
    with pytest.raises(ValueError) as exc:
        LLMAdapterRegistry._normalize_provider("   ")

    assert "provider must not be empty" in str(exc.value)


def test_register_overwrites_existing_factory(_restore_registry_state: dict[str, Any]) -> None:
    provider = "unit-test-provider"

    def factory_v1(**kwargs: Any) -> LLMAdapter:
        return _TestAdapter(version="v1")

    def factory_v2(**kwargs: Any) -> LLMAdapter:
        return _TestAdapter(version="v2")

    LLMAdapterRegistry.register(provider, factory_v1)
    out1 = LLMAdapterRegistry.create(provider)
    assert isinstance(out1, _TestAdapter)
    assert out1.kwargs["version"] == "v1"

    with pytest.raises(ValueError) as exc:
        LLMAdapterRegistry.register(provider, factory_v2)

    assert "already registered" in str(exc.value)

    LLMAdapterRegistry.register(provider, factory_v2, override=True)
    out2 = LLMAdapterRegistry.create(provider)
    assert isinstance(out2, _TestAdapter)
    assert out2.kwargs["version"] == "v2"


def test_create_raises_for_unregistered_provider(_restore_registry_state: dict[str, Any]) -> None:
    LLMAdapterRegistry.reset_for_testing()
    with pytest.raises(ValueError) as exc:
        LLMAdapterRegistry.create("missing-provider")

    msg = str(exc.value)
    assert "LLM adapter not registered" in msg
    assert "missing-provider" in msg


def test_create_forwards_kwargs_to_factory(_restore_registry_state: dict[str, Any]) -> None:
    provider = "unit-test-kwargs"

    def factory(**kwargs: Any) -> LLMAdapter:
        return _TestAdapter(**kwargs)

    LLMAdapterRegistry.register(provider, factory)

    out = LLMAdapterRegistry.create(provider, x=1, y="a")
    assert isinstance(out, _TestAdapter)
    assert out.kwargs == {"x": 1, "y": "a"}


def test_create_rejects_non_adapter_factory(_restore_registry_state: dict[str, Any]) -> None:
    provider = "invalid-return-type"

    def bad_factory(**kwargs: object) -> object:
        return object()

    LLMAdapterRegistry.register(provider, bad_factory, override=True)
    with pytest.raises(TypeError, match="expected LLMAdapter"):
        LLMAdapterRegistry.create(provider)


def test_ollama_default_resolves_to_native_adapter(
    _restore_registry_state: dict[str, Any],
) -> None:
    adapter = LLMAdapterRegistry.create(
        LLMProvider.OLLAMA,
        client=object(),
        model="qwen2.5:14b",
    )
    concrete = unwrap_catalog_capability_adapter(adapter)

    assert isinstance(concrete, NativeOllamaAdapter)
    assert not isinstance(concrete, LangChainOllamaAdapter)


def test_normalize_provider_rejects_non_string_and_non_enum(_restore_registry_state: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        LLMAdapterRegistry._normalize_provider(None)  # type: ignore[arg-type]

    with pytest.raises((TypeError, ValueError)):
        LLMAdapterRegistry._normalize_provider(42)  # type: ignore[arg-type]

    with pytest.raises((TypeError, ValueError)):
        LLMAdapterRegistry._normalize_provider(object())  # type: ignore[arg-type]


def test_missing_optional_llm_dependency_is_controlled(
    _restore_registry_state: dict[str, _Factory],
) -> None:
    import importlib.abc
    import importlib.machinery
    from collections.abc import Sequence as _Sequence

    class _AnthropicBlocker(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: _Sequence[str] | None,
            target: object | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == "anthropic" or fullname.startswith("anthropic."):
                return importlib.machinery.ModuleSpec(fullname, self)
            return None

        def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
            return None

        def exec_module(self, module: object) -> None:
            name = optional(module, "__name__", "anthropic")
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)

    from tests.unit.llm_adapters.registry_state_test_support import evict_provider_adapter_modules

    removed: dict[str, object] = evict_provider_adapter_modules()
    removed.update(
        {
            name: sys.modules.pop(name)
            for name in list(sys.modules)
            if name == "anthropic" or name.startswith("anthropic.")
        }
    )
    blocker = _AnthropicBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        with pytest.raises(
            LLMAdapterDependencyError,
            match=r"Intergrax-ai\[llm-anthropic\]",
        ):
            LLMAdapterRegistry.create(LLMProvider.CLAUDE, model="claude-3")
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(removed)


def test_register_from_spec_delegates_to_same_storage(
    _restore_registry_state: dict[str, Any],
) -> None:
    provider = "typed-spec-provider"

    def factory(**kwargs: object) -> LLMAdapter:
        return _TestAdapter(**kwargs)

    LLMAdapterRegistry.register_from_spec(LLMAdapterRegistrationSpec(provider_id=provider, factory=factory))
    out = LLMAdapterRegistry.create(provider)
    assert isinstance(out, _TestAdapter)


def test_ensure_builtin_registrations_installs_ollama_and_groq(
    _restore_registry_state: dict[str, Any],
) -> None:
    LLMAdapterRegistry.reset_for_testing()
    LLMAdapterRegistry.ensure_builtin_registrations_installed()
    providers = set(LLMAdapterRegistry.registered_providers())
    assert LLMProvider.OLLAMA.value in providers
    assert LLMProvider.GROQ.value in providers


def test_repeated_builtin_bootstrap_is_idempotent(_restore_registry_state: dict[str, Any]) -> None:
    LLMAdapterRegistry.reset_for_testing()
    LLMAdapterRegistry.ensure_builtin_registrations_installed()
    first = snapshot_registry_state()
    LLMAdapterRegistry.ensure_builtin_registrations_installed()
    assert snapshot_registry_state() == first


def test_registry_reset_restores_builtins_on_next_create(
    _restore_registry_state: dict[str, Any],
) -> None:
    LLMAdapterRegistry.reset_for_testing()
    LLMAdapterRegistry.ensure_builtin_registrations_installed()
    LLMAdapterRegistry.reset_for_testing()
    providers = LLMAdapterRegistry.registered_providers()
    assert LLMProvider.OLLAMA.value in providers
    assert LLMProvider.GROQ.value in providers


def test_custom_provider_retained_after_builtin_bootstrap(
    _restore_registry_state: dict[str, Any],
) -> None:
    def custom_factory(**kwargs: object) -> LLMAdapter:
        return _TestAdapter(**kwargs)

    LLMAdapterRegistry.register("custom-retained-provider", custom_factory)
    LLMAdapterRegistry.ensure_builtin_registrations_installed()
    assert "custom-retained-provider" in LLMAdapterRegistry.registered_providers()
    adapter = LLMAdapterRegistry.create("custom-retained-provider")
    assert isinstance(adapter, _TestAdapter)


def test_explicit_override_not_silently_replaced_by_bootstrap(
    _restore_registry_state: dict[str, Any],
) -> None:
    provider = "openai"

    def overridden_factory(**kwargs: object) -> LLMAdapter:
        return _TestAdapter(version="override")

    LLMAdapterRegistry.register(provider, overridden_factory, override=True)
    LLMAdapterRegistry.ensure_builtin_registrations_installed()
    adapter = LLMAdapterRegistry.create(provider)
    assert isinstance(adapter, _TestAdapter)
    assert adapter.kwargs.get("version") == "override"
