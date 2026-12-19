# © Artur Czarnecki. All rights reserved.

"""Orchestration-owned governed continuation grant derivation (G5C-2B-1)."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from intergrax.contracts.governed_continuation_grant import GovernedContinuationApprovalGrant
from intergrax.contracts.meaningful_side_effect import MeaningfulSideEffectRequest
from intergrax.contracts.orchestration_graph_slot_mse_operation import legacy_bare_operation_ids
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.human.models import HumanResponseVerdict
from intergrax.runtime.human.resume_rotation import resume_root_rotated
from intergrax.runtime.task.task import Task

__all__ = [
    "GovernedContinuationGrantCoordinator",
    "GovernedContinuationGrantError",
    "grant_belongs_to_same_or_legacy_proposal_scope",
    "grant_belongs_to_same_proposal_scope",
    "matches_current_requirement",
]


class GovernedContinuationGrantError(ValueError):
    """Fail-closed governed continuation grant creation without canonical approval."""


def matches_current_requirement(
    grant: GovernedContinuationApprovalGrant,
    *,
    current_side_effect: MeaningfulSideEffectRequest,
    current_operation_id: str,
    current_resource_scope: str | None,
    current_decision: PolicyDecision,
) -> bool:
    """Pure fail-closed matcher — does not consume grant or execute side effects."""
    if current_decision.action != PolicyAction.REQUIRE_HUMAN:
        return False

    current_rule_id = current_decision.policy_rule_id.strip()
    if not current_rule_id:
        return False

    grant_rule_id = (grant.policy_rule_id or "").strip()
    if grant_rule_id != current_rule_id:
        return False

    if not current_decision.has_attested_policy_bundle_refs():
        return False

    if not grant.has_attested_policy_bundle_refs():
        return False

    if grant.policy_bundle_id != current_decision.policy_bundle_id:
        return False
    if grant.policy_bundle_version != current_decision.policy_bundle_version:
        return False
    if grant.policy_bundle_digest != current_decision.policy_bundle_digest:
        return False

    if grant.task_id != current_side_effect.task_id:
        return False
    if grant.run_id != current_side_effect.run_id:
        return False
    if grant.attempt_id != current_side_effect.attempt_id:
        return False
    if grant.execution_id != current_side_effect.execution_id:
        return False

    operation_id = current_operation_id.strip()
    if not operation_id or grant.operation_id != operation_id:
        return False

    if grant.resource_scope != current_resource_scope:
        return False

    if grant.side_effect_scope_id != current_side_effect.side_effect_scope_id:
        return False

    grant_digest = grant.side_effect_scope_digest
    current_digest = current_side_effect.side_effect_scope_digest
    if grant_digest is None and current_digest is None:
        pass
    elif grant_digest is None or current_digest is None:
        return False
    elif grant_digest != current_digest:
        return False

    return True


def grant_belongs_to_same_proposal_scope(
    grant: GovernedContinuationApprovalGrant,
    *,
    side_effect: MeaningfulSideEffectRequest,
    operation_id: str,
    resource_scope: str | None,
) -> bool:
    """Identity-only same-proposal check — not sufficient to authorize execution."""
    return _grant_scope_matches(
        grant,
        side_effect=side_effect,
        operation_id=operation_id,
        resource_scope=resource_scope,
        allow_legacy_bare_operation_id=False,
    )


def grant_belongs_to_same_or_legacy_proposal_scope(
    grant: GovernedContinuationApprovalGrant,
    *,
    side_effect: MeaningfulSideEffectRequest,
    operation_id: str,
    resource_scope: str | None,
) -> bool:
    """Same-proposal check that also recognises a grant stored with the bare legacy operation id.

    For blocking and clearing only: a legacy grant never authorizes (no grant covers the
    per-tool / per-slot id), but it is still this proposal's leftover approval (AFS-W3-22-P9).
    """
    return _grant_scope_matches(
        grant,
        side_effect=side_effect,
        operation_id=operation_id,
        resource_scope=resource_scope,
        allow_legacy_bare_operation_id=True,
    )


def _grant_scope_matches(
    grant: GovernedContinuationApprovalGrant,
    *,
    side_effect: MeaningfulSideEffectRequest,
    operation_id: str,
    resource_scope: str | None,
    allow_legacy_bare_operation_id: bool,
) -> bool:
    if grant.task_id != side_effect.task_id:
        return False
    if grant.run_id != side_effect.run_id:
        return False
    if grant.attempt_id != side_effect.attempt_id:
        return False
    if grant.execution_id != side_effect.execution_id:
        return False

    normalized_operation = operation_id.strip()
    if not normalized_operation:
        return False
    if grant.operation_id != normalized_operation and not (
        allow_legacy_bare_operation_id
        and grant.operation_id
        in legacy_bare_operation_ids(
            operation_id=normalized_operation,
            side_effect_action=side_effect.action,
        )
    ):
        return False

    if grant.resource_scope != resource_scope:
        return False

    if grant.side_effect_scope_id != side_effect.side_effect_scope_id:
        return False

    grant_digest = grant.side_effect_scope_digest
    current_digest = side_effect.side_effect_scope_digest
    if grant_digest is None and current_digest is None:
        pass
    elif grant_digest is None or current_digest is None:
        return False
    elif grant_digest != current_digest:
        return False

    return True


class GovernedContinuationGrantCoordinator:
    """Derive scoped continuation grant from canonical pause + approval — no global state."""

    @staticmethod
    def clear_grant(task: Task) -> None:
        task.runtime.governance.governed_continuation_grant = None

    @staticmethod
    def clear_obsolete_grant_for_proposal(
        task: Task,
        *,
        side_effect: MeaningfulSideEffectRequest,
        operation_id: str,
        resource_scope: str | None,
    ) -> bool:
        """Clear a stored grant only when it belongs to the same proposal identity."""
        gov = task.runtime.governance
        stored = gov.governed_continuation_grant
        if stored is None:
            return False
        if not grant_belongs_to_same_or_legacy_proposal_scope(
            stored,
            side_effect=side_effect,
            operation_id=operation_id,
            resource_scope=resource_scope,
        ):
            return False
        gov.governed_continuation_grant = None
        task.sync_metadata()
        return True

    @staticmethod
    def consume_matching_grant(
        task: Task,
        *,
        expected_grant_id: str,
    ) -> GovernedContinuationApprovalGrant | None:
        """Consume a matched grant before side-effect execution.

        Verifies the stored grant still matches ``expected_grant_id`` (TOCTOU guard).
        On success the grant is cleared and is not restored if ``execute()`` later fails —
        at-most-once approval authorization, not exactly-once external execution.
        """
        gov = task.runtime.governance
        stored = gov.governed_continuation_grant
        if stored is None:
            return None
        if stored.grant_id != expected_grant_id:
            return None
        gov.governed_continuation_grant = None
        task.sync_metadata()
        return stored

    @staticmethod
    def _validate_resolution(task: Task) -> None:
        gov = task.runtime.governance
        resolution = gov.hitl_resolution
        if resolution is None:
            raise GovernedContinuationGrantError("canonical approval resolution required")
        if resolution.verdict is not HumanResponseVerdict.APPROVE:
            raise GovernedContinuationGrantError("approval resolution verdict is not approve")
        if resolution.task_id != task.task_id:
            raise GovernedContinuationGrantError("resolution task_id mismatch")

        pause_record = gov.pause_record
        if pause_record is None:
            raise GovernedContinuationGrantError("active pause record required")
        if resolution.pause_id != pause_record.pause_id:
            raise GovernedContinuationGrantError("resolution pause_id mismatch")
        if resolution.human_request_id != pause_record.human_request_id:
            raise GovernedContinuationGrantError("resolution human_request_id mismatch")

        human_request = gov.human_request
        if human_request is None:
            raise GovernedContinuationGrantError("active human request required")
        if human_request.request_id != pause_record.human_request_id:
            raise GovernedContinuationGrantError("human_request identity mismatch")
        if human_request.governed_continuation is None:
            raise GovernedContinuationGrantError("governed continuation correlation required")

        continuation = human_request.governed_continuation
        if not continuation.task_id:
            raise GovernedContinuationGrantError("continuation task_id required")
        if not continuation.run_id:
            raise GovernedContinuationGrantError("continuation run_id required")
        if continuation.task_id != task.task_id:
            raise GovernedContinuationGrantError("continuation task_id mismatch")
        if resolution.task_id != continuation.task_id:
            raise GovernedContinuationGrantError("resolution continuation task_id mismatch")

        if resolution.run_id is None:
            raise GovernedContinuationGrantError("resolution run_id required")
        if resolution.run_id != continuation.run_id:
            raise GovernedContinuationGrantError("continuation run_id mismatch")

        if resolution.attempt_id is None:
            raise GovernedContinuationGrantError("resolution attempt_id required")
        if resolution.execution_id is None:
            raise GovernedContinuationGrantError("resolution execution_id required")
        if resolution.attempt_id != continuation.attempt_id:
            raise GovernedContinuationGrantError("continuation attempt_id mismatch")
        if resolution.execution_id != continuation.execution_id:
            # A real resume rotates the root execution id (pause.py ``resume_root_rotated``): the
            # approval is applied in the resumed execution, the grant keeps the paused execution id.
            rotated = resume_root_rotated(
                resolved_execution=str(resolution.execution_id),
                governed_run_id=str(continuation.run_id),
                governed_task_id=str(continuation.task_id),
                task_id=task.task_id,
            )
            if not rotated:
                raise GovernedContinuationGrantError("continuation execution_id mismatch")

    @staticmethod
    def create_grant_from_approval(task: Task) -> GovernedContinuationApprovalGrant | None:
        gov = task.runtime.governance
        continuation = gov.human_request.governed_continuation if gov.human_request is not None else None
        if continuation is None:
            return None
        if continuation.side_effect_scope_id is None:
            return None

        GovernedContinuationGrantCoordinator._validate_resolution(task)
        resolution = gov.hitl_resolution
        pause_record = gov.pause_record
        assert resolution is not None
        assert pause_record is not None

        grant = GovernedContinuationApprovalGrant(
            grant_id=f"gcg_{uuid4().hex[:16]}",
            continuation_request_id=continuation.continuation_request_id,
            side_effect_scope_id=continuation.side_effect_scope_id,
            side_effect_scope_digest=continuation.side_effect_scope_digest,
            task_id=continuation.task_id,
            run_id=continuation.run_id,
            attempt_id=continuation.attempt_id,
            execution_id=continuation.execution_id,
            operation_id=continuation.operation_id,
            resource_scope=continuation.resource_scope,
            policy_rule_id=continuation.policy_rule_id,
            policy_bundle_id=continuation.policy_bundle_id,
            policy_bundle_version=continuation.policy_bundle_version,
            policy_bundle_digest=continuation.policy_bundle_digest,
            pause_id=resolution.pause_id,
            human_request_id=resolution.human_request_id,
            approved_at=datetime.now(UTC).isoformat(),
        )
        gov.governed_continuation_grant = grant
        return grant
