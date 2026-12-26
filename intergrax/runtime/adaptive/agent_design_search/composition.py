# © Artur Czarnecki. All rights reserved.

"""W2 candidate composition: conflict rejection and a deterministic composite identity.

A composite is a new identity. It carries no verdict of its parents; it is validated and
evaluated again by the search before it can be selected.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvaluationResult,
    BaselineConfigurationRef,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
    W2ConfigurationDelta,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    w2_configuration_digest,
)


class CompositionRejected(ValueError):
    def __init__(self, rule_id: str, reason: str) -> None:
        super().__init__(f"{rule_id}: {reason}")
        self.rule_id = rule_id
        self.reason = reason


@dataclass(frozen=True, slots=True)
class W2EvaluatedParent:
    draft: W2AgentCandidateDraft
    evaluation: AgentCandidateEvaluationResult
    utility_delta: float | None


class W2CompositeCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    composite_id: str
    objective_id: str
    search_run_id: str
    tenant_id: str
    workspace_id: str
    task_class: str
    baseline: BaselineConfigurationRef
    parent_candidate_ids: tuple[str, str]
    deltas: tuple[W2ConfigurationDelta, W2ConfigurationDelta]
    merge_strategy: MergeStrategy
    max_parallel_nodes: int | None
    candidate_configuration_digest: str
    lineage_digest: str
    static_gate_rule_ids: tuple[str, ...] = ()


def _lineage_digest(parent_ids: Sequence[str], configuration_digest: str, baseline_digest: str) -> str:
    payload = {
        "parents": sorted(parent_ids),
        "configuration": configuration_digest,
        "baseline": baseline_digest,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def compose_candidates(
    parents: Sequence[W2EvaluatedParent],
    *,
    objective: W2AgentDesignObjective,
    search_run_id: str,
    static_gate: AgentStaticGate,
    authoritative_tenant_id: str,
    authoritative_workspace_id: str,
) -> W2CompositeCandidate:
    """Compose exactly two supported, non-conflicting parents; the result is order independent."""
    if len(parents) != 2 or len({item.draft.candidate_id for item in parents}) != 2:
        raise CompositionRejected("parent_count", "composition needs two distinct parents")
    if any(item.draft.additional_delta is not None for item in parents):
        raise CompositionRejected("multi_surface_parent", "only single-surface parents compose")
    ordered = sorted(parents, key=lambda item: item.draft.configuration_delta.admitted_field)
    for parent in ordered:
        decision = static_gate.validate_w2_candidate(
            parent.draft,
            objective=objective,
            search_run_id=search_run_id,
            authoritative_tenant_id=authoritative_tenant_id,
            authoritative_workspace_id=authoritative_workspace_id,
        )
        if not decision.passed:
            raise CompositionRejected(decision.rule_ids[0], "parent fails the static gate for this search")
        result = parent.evaluation
        if result.candidate_id != parent.draft.candidate_id or not result.evidence_complete:
            raise CompositionRejected("unevaluated_parent", "parent has no complete evaluation")
        if not result.passed or parent.utility_delta is None or parent.utility_delta < 0:
            raise CompositionRejected("unsupported_parent", "parent failed or regressed against the baseline")
    deltas = (ordered[0].draft.configuration_delta, ordered[1].draft.configuration_delta)
    if deltas[0].admitted_field == deltas[1].admitted_field:
        raise CompositionRejected("same_field_conflict", "parents change the same field")
    _, values = static_gate.resolve_w2_baseline(
        objective=objective,
        authoritative_tenant_id=authoritative_tenant_id,
        authoritative_workspace_id=authoritative_workspace_id,
    )
    if values is None:
        raise CompositionRejected("baseline_rejected", "baseline cannot be resolved")
    merge, width = values
    for delta in deltas:
        if delta.admitted_field == "merge_strategy":
            merge = MergeStrategy(str(delta.replacement_value))
        else:
            width = int(str(delta.replacement_value))
    # The combined values are validated themselves; parent gate verdicts are not inherited.
    if (
        any(item.admitted_field not in objective.admitted_configuration_surface for item in deltas)
        or merge not in objective.allowed_merge_strategies
        or width not in objective.allowed_max_parallel_nodes
    ):
        raise CompositionRejected("composite_static_gate", "combined values are not admitted")
    digest = w2_configuration_digest(merge, width)
    seen = {objective.baseline.baseline_configuration_digest}
    seen.update(item.draft.candidate_configuration_digest for item in ordered)
    if digest in seen:
        raise CompositionRejected("duplicate_configuration", "composite equals the baseline or a parent")
    parent_ids = sorted(item.draft.candidate_id for item in ordered)
    lineage = _lineage_digest(parent_ids, digest, objective.baseline.baseline_configuration_digest)
    return W2CompositeCandidate(
        composite_id=f"comp_{lineage[:24]}",
        objective_id=objective.objective_id,
        search_run_id=search_run_id,
        tenant_id=authoritative_tenant_id,
        workspace_id=authoritative_workspace_id,
        task_class=objective.task_class,
        baseline=objective.baseline,
        parent_candidate_ids=(parent_ids[0], parent_ids[1]),
        deltas=deltas,
        merge_strategy=merge,
        max_parallel_nodes=width,
        candidate_configuration_digest=digest,
        lineage_digest=lineage,
        static_gate_rule_ids=("composite_surface_admitted", "composite_values_allowed"),
    )


def verify_composite_integrity(composite: W2CompositeCandidate) -> None:
    """Refuse a composite whose stored identity does not follow from its parents and deltas."""
    fields = [item.admitted_field for item in composite.deltas]
    if len(set(fields)) != 2:
        raise CompositionRejected("same_field_conflict", "composite deltas change the same field")
    if len(set(composite.parent_candidate_ids)) != 2 or list(composite.parent_candidate_ids) != sorted(
        composite.parent_candidate_ids
    ):
        raise CompositionRejected("parent_count", "composite needs two distinct, ordered parents")
    merge: MergeStrategy | None = None
    width: int | None = None
    try:
        for delta in composite.deltas:
            if delta.admitted_field == "merge_strategy":
                merge = MergeStrategy(str(delta.replacement_value))
            elif delta.admitted_field == "max_parallel_nodes":
                width = int(str(delta.replacement_value))
    except ValueError:
        raise CompositionRejected("composite_static_gate", "a delta carries an unusable replacement value") from None
    if merge is None and width is None:
        raise CompositionRejected("composite_static_gate", "composite carries no admitted delta")
    if merge is not None and merge is not composite.merge_strategy:
        raise CompositionRejected("merge_strategy_mismatch", "merge_strategy contradicts its delta")
    if width is not None and width != composite.max_parallel_nodes:
        raise CompositionRejected("parallel_nodes_mismatch", "max_parallel_nodes contradicts its delta")
    expected = w2_configuration_digest(composite.merge_strategy, composite.max_parallel_nodes)
    if composite.candidate_configuration_digest != expected:
        raise CompositionRejected("digest_mismatch", "configuration digest does not follow from the values")
    lineage = _lineage_digest(
        composite.parent_candidate_ids, expected, composite.baseline.baseline_configuration_digest
    )
    if composite.lineage_digest != lineage or composite.composite_id != f"comp_{lineage[:24]}":
        raise CompositionRejected("digest_mismatch", "lineage digest does not follow from the parents")
