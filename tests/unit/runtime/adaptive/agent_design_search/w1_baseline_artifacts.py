# © Artur Czarnecki. All rights reserved.

"""Deterministic W1 serialized artifacts for the AHS-W2-01 byte-identity pin.

Only the W1 interface is used, so the same builder runs at the pinned pre-W2 baseline and at HEAD.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    AgentCandidateStatus,
    AgentDesignObjective,
    AggregateResourceLimits,
    BaselineConfigurationRef,
    ConfigurationDelta,
    W1TerminalEvidenceOutcome,
    canonical_record_json,
    compute_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import merge_strategy_configuration_digest
from intergrax.runtime.adaptive.contracts import ProfileArtifactType

_FIXED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _envelope() -> AdasOperationalEnvelope:
    return AdasOperationalEnvelope.model_validate(
        {
            "created_at": _FIXED,
            "created_by": "operator",
            "tenant_id": "tenant-a",
            "workspace_id": "ws-a",
            "accepted_scope_ref": "scope/lab",
            "retention_policy": "lab-default",
            "correlation_id": "corr-1",
            "trace_id": "trace-1",
            "policy_context_id": "policy-1",
        }
    )


def _baseline() -> BaselineConfigurationRef:
    return BaselineConfigurationRef(
        baseline_version_id="baseline-v1",
        baseline_configuration_digest=merge_strategy_configuration_digest(MergeStrategy.LAST_WINS),
        artifact_type=ProfileArtifactType.ORCHESTRATION,
    )


def _record(
    sequence: int,
    status: AgentCandidateStatus,
    gate: dict[str, object] | None = None,
    reason: str | None = None,
) -> AgentCandidateRecord:
    return AgentCandidateRecord.model_validate(
        {
            "snapshot_id": f"snap-cand-1-{sequence}",
            "sequence": sequence,
            "candidate_id": "cand-1",
            "objective_id": "obj-1",
            "search_run_id": "run-1",
            "tenant_id": "tenant-a",
            "workspace_id": "ws-a",
            "lineage_id": "line-1",
            "status": status,
            "envelope": _envelope(),
            "baseline": _baseline(),
            "candidate_configuration_digest": merge_strategy_configuration_digest(MergeStrategy.CONCAT),
            "configuration_delta": ConfigurationDelta(
                prior_value=MergeStrategy.LAST_WINS, replacement_value=MergeStrategy.CONCAT
            ),
            "created_by": "operator",
            "created_at": _FIXED,
            "static_gate_result": gate,
            "rejection_reason": reason,
        }
    )


def build_w1_artifacts() -> dict[str, object]:
    """Serialized W1 records, objective, sealed bundle and digests, built with fixed inputs."""
    objective = AgentDesignObjective(
        objective_id="obj-1",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class="merge-lab",
        target_capability="orchestration.profile",
        envelope=_envelope(),
        baseline=_baseline(),
        goal_summary="W1 merge_strategy LAB",
        success_metric="utility",
        dataset_id="ds-1",
        dataset_content_digest="b" * 64,
        acceptance_criteria_ref="crit-1",
        aggregate_limits=AggregateResourceLimits(
            aggregate_token_allowance=10_000.0,
            aggregate_monetary_allowance=100.0,
            deadline_at=_FIXED + timedelta(hours=1),
        ),
        created_by="operator",
        created_at=_FIXED,
        min_utility_delta=0.01,
    )
    draft = _record(0, AgentCandidateStatus.DRAFT)
    gate_payload: dict[str, object] = {
        "passed": False,
        "reason": "static gate rejected",
        "rule_ids": ["permission_expansion"],
    }
    failed = _record(1, AgentCandidateStatus.STATIC_GATE_FAILED, gate_payload, "static gate rejected")
    bundle = AgentCandidateEvidenceBundle.model_validate(
        {
            "bundle_id": "bundle-1",
            "candidate_id": "cand-1",
            "objective_id": "obj-1",
            "tenant_id": "tenant-a",
            "workspace_id": "ws-a",
            "created_at": _FIXED,
            "created_by": "operator",
            "baseline_configuration_digest": merge_strategy_configuration_digest(MergeStrategy.LAST_WINS),
            "candidate_configuration_digest": merge_strategy_configuration_digest(MergeStrategy.CONCAT),
            "candidate_record": failed,
            "static_gate_result": gate_payload,
            "terminal_evidence_outcome": W1TerminalEvidenceOutcome.STATIC_PRE_EXECUTION_REJECTION,
            "assembled_at": _FIXED,
            "sealed": True,
        }
    )
    bundle_digest = compute_evidence_bundle_digest(bundle)
    sealed = bundle.model_copy(update={"bundle_digest": bundle_digest})
    return {
        "merge_strategy_digests": {item.value: merge_strategy_configuration_digest(item) for item in MergeStrategy},
        "objective": canonical_record_json(objective),
        "record_draft": canonical_record_json(draft),
        "record_static_gate_failed": canonical_record_json(failed),
        "bundle_digest": bundle_digest,
        "sealed_bundle": canonical_record_json(sealed),
    }


def serialize(artifacts: dict[str, object]) -> str:
    return json.dumps(artifacts, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
