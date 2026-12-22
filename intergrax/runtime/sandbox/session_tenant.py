# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""A sandbox session serves only runs of the tenant it was opened for (AFS-W7-10, EX-D4-04)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class TenantBoundSandboxSession(Protocol):
    """Session that states the tenant it was opened for."""

    @property
    def tenant_id(self) -> str: ...


def sandbox_tenant_refusal(session: object, run_tenant_id: str | None) -> str | None:
    """
    Return the refusal code for this run and session, or ``None`` when the run may use it.

    Fail closed when either tenant is missing. Labels are compared exactly: a session a lab
    host opened under a label tenant serves only runs that carry the same label.
    """
    if run_tenant_id is None or not run_tenant_id.strip():
        return "sandbox_run_tenant_missing"
    if not isinstance(session, TenantBoundSandboxSession) or not str(session.tenant_id or "").strip():
        return "sandbox_session_tenant_missing"
    if session.tenant_id != run_tenant_id:
        return "sandbox_tenant_mismatch"
    return None
