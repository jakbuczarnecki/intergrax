# © Artur Czarnecki. All rights reserved.

"""AFS-W2-03-P13: the durable security audit trail bootstrap is written under the host tenant."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.security_audit_trail_wiring import resolve_security_audit_trail_wiring
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.runtime.events.store import resolve_runtime_event_persistence
from intergrax.runtime.security.security_audit_trail import EvidencePlaneSecurityAuditTrail

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_BOOTSTRAP = ["audit_trail.bootstrap", "audit_trail.ready"]


def _persistence(db_path: Path):  # type: ignore[no-untyped-def]
    port = resolve_runtime_event_persistence(db_path=db_path)
    assert port is not None
    return port


def _actions(db_path: Path, tenant_id: str) -> list[str]:
    trail = EvidencePlaneSecurityAuditTrail(_persistence(db_path))
    return [entry.action for entry in trail.list_entries(tenant_id=tenant_id)]


def test_bootstrap_entries_are_written_under_the_host_tenant(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    env = ApplicationEnvironmentProfile.product_defaults()
    wiring = resolve_security_audit_trail_wiring(
        env, evidence_persistence=_persistence(db_path), tenant_id="host-tenant"
    )
    assert wiring.enabled is True
    assert _actions(db_path, "host-tenant") == _BOOTSTRAP
    assert _actions(db_path, env.profile_id) == []


@pytest.mark.parametrize("tenant_id", [None, "", "   "])
def test_a_missing_host_tenant_falls_back_to_the_profile_id(tmp_path: Path, tenant_id: str | None) -> None:
    db_path = tmp_path / "evidence.db"
    env = ApplicationEnvironmentProfile.product_defaults()
    resolve_security_audit_trail_wiring(env, evidence_persistence=_persistence(db_path), tenant_id=tenant_id)
    assert _actions(db_path, env.profile_id) == _BOOTSTRAP


def test_the_per_tenant_chain_continues_across_a_restart_under_the_host_tenant(tmp_path: Path) -> None:
    db_path = tmp_path / "evidence.db"
    env = ApplicationEnvironmentProfile.product_defaults()
    for _ in range(2):
        resolve_security_audit_trail_wiring(env, evidence_persistence=_persistence(db_path), tenant_id="host-tenant")
    assert _actions(db_path, "host-tenant") == _BOOTSTRAP * 2
