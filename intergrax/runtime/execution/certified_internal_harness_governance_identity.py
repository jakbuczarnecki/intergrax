# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""CERTIFIED INTERNAL harness admission — not production Host/Admission auth.

Used only by certified internal composition (debug, lab, unit tests)
that call :func:`build_host_task_execution` without Tier-3 host wiring.
Production application hosts must inject real admission via applications wiring.
"""

from __future__ import annotations

from collections.abc import Callable

from intergrax.contracts.admitted_root_governance_identity import (
    AdmittedRootGovernanceIdentity,
)
from intergrax.runtime.task.task import Task


def admit_certified_internal_harness_root_governance_identity(
    task: Task,
) -> AdmittedRootGovernanceIdentity:
    """Admit from task fields only; the task must carry an explicit ``workspace_id``.

    No workspace is invented: a task without one is refused (fail closed).
    """
    tenant = task.tenant_id.strip()
    if not tenant:
        raise ValueError("certified harness admitted identity requires task.tenant_id")
    principal = (task.user_id or "").strip()
    if not principal:
        raise ValueError("certified harness admitted identity requires task.user_id")
    workspace_raw = task.metadata.get("workspace_id")
    workspace = workspace_raw.strip() if isinstance(workspace_raw, str) else ""
    if not workspace:
        raise ValueError(
            "certified harness admitted identity requires an explicit workspace_id "
            "(task.metadata['workspace_id'] or a composition-bound workspace)"
        )
    return AdmittedRootGovernanceIdentity(
        tenant_id=tenant,
        workspace_id=workspace,
        principal_id=principal,
    )


def bind_certified_internal_harness_workspace(
    workspace_id: str,
) -> Callable[[Task], AdmittedRootGovernanceIdentity]:
    """Admission for a composition that supplies its workspace explicitly.

    The bound workspace applies to tasks that carry none; a task carrying a
    different workspace is refused (the composition never widens or rewrites it).
    """
    bound = (workspace_id or "").strip()
    if not bound:
        raise ValueError("bound certified harness workspace_id must be non-empty")

    def _admit(task: Task) -> AdmittedRootGovernanceIdentity:
        raw = task.metadata.get("workspace_id")
        carried = raw.strip() if isinstance(raw, str) else ""
        if carried and carried != bound:
            raise ValueError("task workspace_id does not match the workspace bound by the harness composition")
        if carried:
            return admit_certified_internal_harness_root_governance_identity(task)
        scoped = task.model_copy(update={"metadata": {**task.metadata, "workspace_id": bound}})
        return admit_certified_internal_harness_root_governance_identity(scoped)

    return _admit


__all__ = [
    "admit_certified_internal_harness_root_governance_identity",
    "bind_certified_internal_harness_workspace",
]
