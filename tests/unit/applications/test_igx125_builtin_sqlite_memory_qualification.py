# © Artur Czarnecki. All rights reserved.

"""T-IGX-125-A: live qualification evidence for the built-in durable SQLite memory providers."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared import memory_builtin_qualification as qual_module
from intergrax.applications._shared.memory_builtin_qualification import (
    qualify_builtin_sqlite_memory_providers,
)
from intergrax.applications._shared.memory_provider_admission import (
    MemoryOrgSessionAdmissionError,
    MemoryOrgSessionAdmissionReason,
    validate_organization_and_session_admission,
)
from intergrax.applications._shared.memory_wiring import resolve_memory_platform_wiring
from intergrax.applications._shared.package_wiring import package_gate_memory_admission_evidence
from intergrax.memory.contracts.provider_durability_evidence import (
    MemoryProviderDurabilityEvidenceResolveStatus,
    MemoryProviderTrustedDurabilityStatus,
)
from intergrax.memory.contracts.provider_qualification import MemoryProviderCapabilityKind
from intergrax.memory.stores.sqlite_user_profile_store import SQLiteUserProfileStore
from intergrax.runtime.organization.stores.sqlite_organization_profile_store import (
    SQLiteOrganizationProfileStore,
)
from intergrax.runtime.persistence.sqlite_composition import create_sqlite_session_storage
from tests.unit.applications.test_mem_final_audit_5b_sqlite_production_restart_e2e import (
    _product_sqlite_env,
)

pytestmark = [pytest.mark.unit]

_REF_TIME = "2026-12-05T00:00:00+00:00"


def _durability_status(registry: object, provider_id: str, capability: MemoryProviderCapabilityKind):
    lookup = registry.resolve(provider_id, capability)  # type: ignore[attr-defined]
    assert lookup.resolve_status is MemoryProviderDurabilityEvidenceResolveStatus.FOUND
    assert lookup.evidence is not None
    return lookup.evidence.durability_status


def _assert_org_session_admission(tmp_path: Path, durability_registry: object) -> None:
    env = _product_sqlite_env(tmp_path, "igx125.org.session")
    env.memory_profile = env.memory_profile.model_copy(update={"enable_org_memory": True})
    storage = create_sqlite_session_storage(data_dir=tmp_path / "admission-session")
    org_store = SQLiteOrganizationProfileStore(str(tmp_path / "admission-org.db"))
    try:
        validate_organization_and_session_admission(
            env,
            session_storage=storage,
            organization_profile_store=org_store,
            durability_evidence_registry=durability_registry,  # type: ignore[arg-type]
        )
    finally:
        org_store.close()
        storage._connection.close()  # noqa: SLF001


@pytest.mark.asyncio
async def test_builtin_sqlite_qualification_produces_trusted_evidence(tmp_path: Path) -> None:
    result = await qualify_builtin_sqlite_memory_providers(
        tmp_path / "qual",
        qualification_run_id="igx125-pass",
        reference_time_iso=_REF_TIME,
    )
    assert result.all_passed
    durability = result.admission_evidence.durability_registry
    assert (
        _durability_status(durability, "sqlite.user_profile", MemoryProviderCapabilityKind.USER_PROFILE_STORE)
        is MemoryProviderTrustedDurabilityStatus.DURABLE
    )
    for provider_id in ("sqlite.session_storage", "sqlite.organization_profile"):
        assert (
            _durability_status(durability, provider_id, MemoryProviderCapabilityKind.SESSION_STORAGE)
            is MemoryProviderTrustedDurabilityStatus.DURABLE
        )

    env = _product_sqlite_env(tmp_path, "igx125.user.profile")
    wiring = resolve_memory_platform_wiring(
        env,
        tenant_id="tenant-igx125",
        qualification_evidence_registry=result.admission_evidence.qualification_registry,
        durability_evidence_registry=durability,
    )
    assert isinstance(wiring.user_profile_store, SQLiteUserProfileStore)
    wiring.user_profile_store.close()
    _assert_org_session_admission(tmp_path, durability)


@pytest.mark.asyncio
async def test_failed_org_delete_proof_keeps_admission_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _failing_org_proof(db_path: Path, *, run_id: str) -> tuple[bool, bool]:
        return True, False

    monkeypatch.setattr(qual_module, "_prove_sqlite_organization_profile_restart_reopen", _failing_org_proof)
    result = await qualify_builtin_sqlite_memory_providers(
        tmp_path / "qual",
        qualification_run_id="igx125-org-fail",
        reference_time_iso=_REF_TIME,
    )
    assert not result.all_passed
    durability = result.admission_evidence.durability_registry
    assert (
        _durability_status(durability, "sqlite.organization_profile", MemoryProviderCapabilityKind.SESSION_STORAGE)
        is MemoryProviderTrustedDurabilityStatus.NOT_DURABLE
    )
    with pytest.raises(MemoryOrgSessionAdmissionError) as exc_info:
        _assert_org_session_admission(tmp_path, durability)
    assert exc_info.value.reason is MemoryOrgSessionAdmissionReason.ORG_STORE_NOT_DURABLE


@pytest.mark.asyncio
async def test_failed_session_update_proof_yields_not_durable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _failing_session_proof(data_dir: Path, *, run_id: str) -> tuple[bool, bool]:
        return True, False

    monkeypatch.setattr(qual_module, "_prove_sqlite_session_storage_restart_reopen", _failing_session_proof)
    result = await qualify_builtin_sqlite_memory_providers(
        tmp_path / "qual",
        qualification_run_id="igx125-session-fail",
        reference_time_iso=_REF_TIME,
    )
    assert not result.all_passed
    assert (
        _durability_status(
            result.admission_evidence.durability_registry,
            "sqlite.session_storage",
            MemoryProviderCapabilityKind.SESSION_STORAGE,
        )
        is MemoryProviderTrustedDurabilityStatus.NOT_DURABLE
    )


def test_package_gate_memory_admission_evidence_is_cached_per_process() -> None:
    first = package_gate_memory_admission_evidence()
    assert package_gate_memory_admission_evidence() is first
