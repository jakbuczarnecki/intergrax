# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Host upstream authority evidence for root admission (not trusted authority)."""

from __future__ import annotations

from enum import StrEnum

from intergrax.contracts.autonomous_work.execution_authority import validate_authority_scopes
from intergrax.contracts.collaborative_work import EffectiveAuthorityDecision
from intergrax.contracts.delegation_authority import (
    ParentExecutionAuthority,
    resolve_root_parent_execution_authority,
)
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.long_running.checkpoint_resume_validation import (
    narrow_resume_execution_authority,
    resolve_resume_execution_authority,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.task.task import Task

_DEFAULT_HOST_UPSTREAM_SCOPES: tuple[str, ...] = ("workspace.execute",)
ROOT_AUTHORITY_REFUSAL_KEY = "root_authority_refusal"


class RootAuthorityRefusal(StrEnum):
    RECORDED_AUTHORITY_EMPTY = "recorded_authority_empty"
    ADMITTED_AUTHORITY_OUTSIDE_RECORD = "admitted_authority_outside_record"


class RootAuthorityRefusedError(ValueError):
    """The root must not start: its recorded authority leaves nothing to run with."""

    def __init__(self, reason: RootAuthorityRefusal) -> None:
        super().__init__(reason.value)
        self.reason = reason


def root_authority_ceiling(
    task: Task,
    *,
    resume_checkpoint: TaskCheckpoint | None,
    restore_existing_execution: bool,
) -> ParentExecutionAuthority | None:
    """Upper bound of the root authority; ``None`` means nothing was recorded to bound it.

    A recorded restricted-and-empty authority refuses the root: it is not the same as no record.
    """
    recorded = task.execution_authority
    if resume_checkpoint is not None:
        # Resume narrowing reads an empty historical value as "no bound", so refuse it first.
        historical = resume_checkpoint.task_snapshot.get("execution_authority")
        if historical is not None and ParentExecutionAuthority.model_validate(historical).is_unknown:
            raise RootAuthorityRefusedError(RootAuthorityRefusal.RECORDED_AUTHORITY_EMPTY)
        recorded = resolve_resume_execution_authority(resume_checkpoint, task)
    if recorded is None:
        # A restored execution with no record ran with unknown authority; it gets no more than that.
        return ParentExecutionAuthority.unknown() if restore_existing_execution else None
    if recorded.is_unknown:
        raise RootAuthorityRefusedError(RootAuthorityRefusal.RECORDED_AUTHORITY_EMPTY)
    return recorded


def bounded_root_authority(
    admitted: ParentExecutionAuthority,
    ceiling: ParentExecutionAuthority | None,
) -> ParentExecutionAuthority:
    """Admission's authority, never above ``ceiling`` (from :func:`root_authority_ceiling`)."""
    if ceiling is None:
        return admitted
    if ceiling.is_unknown:
        return ceiling
    bounded = narrow_resume_execution_authority(admitted, ceiling)
    if bounded.is_unknown:
        raise RootAuthorityRefusedError(RootAuthorityRefusal.ADMITTED_AUTHORITY_OUTSIDE_RECORD)
    return bounded


def host_upstream_collaborative_scopes(task: Task) -> tuple[str, ...]:
    authority = resolve_root_parent_execution_authority(task.execution_authority)
    if authority.unrestricted:
        return validate_authority_scopes(_DEFAULT_HOST_UPSTREAM_SCOPES)
    if authority.permission_scopes:
        return validate_authority_scopes(authority.permission_scopes)
    return validate_authority_scopes(_DEFAULT_HOST_UPSTREAM_SCOPES)


def host_upstream_effective_authority_decision() -> EffectiveAuthorityDecision:
    return EffectiveAuthorityDecision(
        decision=PolicyDecision(
            action=PolicyAction.ALLOW,
            reason="host_task_upstream_evidence",
            policy_rule_id="host.root_execution.upstream_evidence",
        ),
    )


def host_workspace_id(task: Task) -> str:
    workspace = (task.metadata.get("workspace_id") or "").strip()
    if workspace:
        return workspace
    return task.tenant_id.strip()


def host_principal_id(task: Task) -> str:
    principal = (task.user_id or "").strip()
    if principal:
        return principal
    return task.tenant_id.strip() or "anonymous"
