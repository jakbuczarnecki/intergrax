# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Root execution of the attempt a retry opens inside one runtime invocation."""

from __future__ import annotations

from dataclasses import replace

from intergrax.contracts.child_execution_context_inheritance import (
    ChildExecutionContextInheritancePort,
    ChildExecutionContextInheritanceRequest,
)
from intergrax.contracts.execution_identity import AttemptId, ExecutionId, RunId, TaskId
from intergrax.contracts.execution_lineage import build_execution_lineage_attempt_scope
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.boundary import bind_retry_attempt_root_identity
from intergrax.runtime.execution.failure_evidence.active_context import (
    bind_active_execution_evidence_context,
    peek_active_execution_evidence_context,
)
from intergrax.runtime.execution.identity_authority import mint_root_execution_identity
from intergrax.runtime.execution.lineage.active_lineage import peek_active_execution_lineage
from intergrax.runtime.execution.lineage.root_activation import activate_root_execution_lineage


def open_retry_attempt_root_execution(
    *,
    run_id: RunId,
    attempt_id: AttemptId,
    task_id: TaskId,
    previous_execution_id: ExecutionId,
    context_inheritance: ChildExecutionContextInheritancePort | None = None,
) -> ExecutionId:
    """Give the new attempt its own root ``ExecutionId``; a segment root is never reused across attempts.

    The new execution spends the same run budget and closes with the previous root, which the runtime
    still holds for cancellation and deadline. The runtime's own context tokens restore everything
    bound here when the invocation ends.
    """
    execution_id = mint_root_execution_identity(run_id=run_id, attempt_id=attempt_id).execution_id
    if context_inheritance is not None:
        # What was pinned for the previous root (the profile revision) stays; nothing is resolved anew.
        context_inheritance.inherit_child_context(
            ChildExecutionContextInheritanceRequest(
                parent_execution_id=previous_execution_id,
                child_execution_id=execution_id,
            )
        )
    bind_retry_attempt_root_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
        task_id=task_id,
    )
    budget = peek_active_execution_budget()
    if budget is not None:
        budget.ledger.ensure_shared_participant(execution_id, parent_execution_id=previous_execution_id)
    evidence = peek_active_execution_evidence_context()
    if evidence is not None:
        bind_active_execution_evidence_context(replace(evidence, attempt_id=attempt_id))
    lineage = peek_active_execution_lineage()
    if lineage is not None:
        scope = build_execution_lineage_attempt_scope(
            tenant_id=lineage.scope.tenant_id,
            task_id=lineage.scope.task_id,
            run_id=run_id,
            attempt_id=attempt_id,
        )
        activate_root_execution_lineage(
            persistence=lineage.persistence,
            scope=scope,
            root_execution_id=execution_id,
        )
        lineage.persistence.admit_root(scope, execution_id, execution_id, graph_node_id=None)
    return execution_id


__all__ = ["open_retry_attempt_root_execution"]
