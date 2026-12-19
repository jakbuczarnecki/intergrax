# © Artur Czarnecki. All rights reserved.

"""Test-only strict PRODUCT memory wiring with runner-backed qualification evidence.

Uses ``MemoryProviderQualificationRunner`` evidence (same helpers as MEM 5A admission
tests) — not synthetic bypass of admission.
"""

from __future__ import annotations

from typing import Any

from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.memory.contracts.provider_identity import (
    BUILTIN_SQLITE_USER_PROFILE_ID,
    MemoryProviderCapabilityKind,
)

_SQLITE_ORGANIZATION_PROFILE_STORE_ID = "sqlite.organization_profile"
_SQLITE_SESSION_STORAGE_ID = "sqlite.session_storage"


def _strict_product_memory_evidence_kwargs(
    env: ApplicationEnvironmentProfile,
    kwargs: dict[str, Any],
) -> None:
    from tests.unit.applications.test_mem_audit5a_production_provider_admission import (
        _durability_for_provider,
        _evidence_for_provider,
    )

    if env.application_profile.value == "product" and env.execution_mode.value == "strict":
        # Callers forward an explicit None for "not supplied"; supplied registries are kept.
        if kwargs.get("qualification_evidence_registry") is None:
            kwargs["qualification_evidence_registry"] = _evidence_for_provider(
                BUILTIN_SQLITE_USER_PROFILE_ID,
            )
        if kwargs.get("durability_evidence_registry") is not None:
            return
        durability = _durability_for_provider(BUILTIN_SQLITE_USER_PROFILE_ID)
        for provider_id in (_SQLITE_ORGANIZATION_PROFILE_STORE_ID, _SQLITE_SESSION_STORAGE_ID):
            seeded = _durability_for_provider(
                provider_id,
                capability=MemoryProviderCapabilityKind.SESSION_STORAGE,
            )
            durability.register(
                seeded.resolve(provider_id, MemoryProviderCapabilityKind.SESSION_STORAGE).evidence,
            )
        kwargs["durability_evidence_registry"] = durability


def resolve_memory_platform_wiring_for_strict_product_tests(
    env: ApplicationEnvironmentProfile,
    *,
    integration_profile: Any = None,
    _original_resolve=None,
    **kwargs: Any,
):
    if _original_resolve is None:
        raise RuntimeError("strict_product_memory_test_wiring_missing_original_resolver")

    _strict_product_memory_evidence_kwargs(env, kwargs)
    return _original_resolve(
        env,
        integration_profile=integration_profile,
        **kwargs,
    )


def build_session_manager_from_environment_for_strict_product_tests(
    env: ApplicationEnvironmentProfile,
    *args: Any,
    _original_build=None,
    **kwargs: Any,
):
    if _original_build is None:
        raise RuntimeError("strict_product_memory_test_wiring_missing_original_session_builder")

    _strict_product_memory_evidence_kwargs(env, kwargs)
    return _original_build(env, *args, **kwargs)


def apply_strict_product_memory_test_patches(monkeypatch) -> None:
    """Patch memory resolution sites used by harness host bootstrap in unit tests."""
    import intergrax.applications._shared.environment_wiring as environment_wiring
    import intergrax.applications._shared.memory_wiring as memory_wiring
    import intergrax.applications._shared.runtime_config_bridge as runtime_config_bridge

    original_resolve = memory_wiring.resolve_memory_platform_wiring

    def _wrapped_resolve(env, *, integration_profile=None, **kwargs):
        return resolve_memory_platform_wiring_for_strict_product_tests(
            env,
            integration_profile=integration_profile,
            _original_resolve=original_resolve,
            **kwargs,
        )

    original_session = memory_wiring.build_session_manager_from_environment

    def _wrapped_session(env, *args, **kwargs):
        return build_session_manager_from_environment_for_strict_product_tests(
            env,
            *args,
            _original_build=original_session,
            **kwargs,
        )

    monkeypatch.setattr(memory_wiring, "resolve_memory_platform_wiring", _wrapped_resolve)
    monkeypatch.setattr(memory_wiring, "build_session_manager_from_environment", _wrapped_session)
    if hasattr(environment_wiring, "resolve_memory_platform_wiring"):
        monkeypatch.setattr(environment_wiring, "resolve_memory_platform_wiring", _wrapped_resolve)
    monkeypatch.setattr(runtime_config_bridge, "resolve_memory_platform_wiring", _wrapped_resolve)
    monkeypatch.setattr(
        runtime_config_bridge,
        "build_session_manager_from_environment",
        _wrapped_session,
    )
