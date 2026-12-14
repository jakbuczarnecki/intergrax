# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search import contracts as adas_contracts
from intergrax.runtime.adaptive.agent_design_search import static_gate as adas_static_gate
from intergrax.runtime.adaptive.agent_design_search import strategies as adas_strategies
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchiveError,
    InMemoryAgentDesignArchive,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentCandidateDraft,
    AgentCandidateRecord,
    AgentCandidateStatus,
    AgentDesignObjective,
    AgentDesignSearchRun,
    AggregateResourceLimits,
    BaselineConfigurationRef,
    ConfigurationDelta,
    ResourceAccountingEvidence,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    merge_strategy_configuration_digest,
)
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.utils.attribute_access import optional
from tests.unit.runtime.adaptive.agent_design_search.test_strategies import w2_context as _w2_context


def _envelope(tenant_id: str = "tenant-a", workspace_id: str = "ws-a") -> AdasOperationalEnvelope:
    now = datetime.now(UTC)
    return AdasOperationalEnvelope.model_validate(
        {
            "created_at": now,
            "created_by": "operator",
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
            "accepted_scope_ref": "scope/lab",
            "retention_policy": "lab-default",
            "correlation_id": "corr-1",
            "trace_id": "trace-1",
            "policy_context_id": "policy-1",
        }
    )


def seed_baseline_profile(
    store: InMemoryProfileVersionStore,
    *,
    merge: MergeStrategy = MergeStrategy.LAST_WINS,
    tenant_id: str = "tenant-a",
    version_id: str = "baseline-v1",
) -> BaselineConfigurationRef:
    store.create_from_draft(
        ProfileVersionDraft(
            version_id=version_id,
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload={"merge_strategy": merge.value},
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id=tenant_id,
        task_class="merge-lab",
    )
    digest = merge_strategy_configuration_digest(merge)
    return BaselineConfigurationRef(
        baseline_version_id=version_id,
        baseline_configuration_digest=digest,
        artifact_type=ProfileArtifactType.ORCHESTRATION,
    )


def sample_w1_objective(
    *,
    baseline: BaselineConfigurationRef,
    tenant_id: str = "tenant-a",
    workspace_id: str = "ws-a",
    limits: AggregateResourceLimits | None = None,
) -> AgentDesignObjective:
    now = datetime.now(UTC)
    if limits is None:
        limits = AggregateResourceLimits(
            aggregate_token_allowance=10_000.0,
            aggregate_monetary_allowance=100.0,
            deadline_at=now + timedelta(hours=1),
        )
    return AgentDesignObjective(
        objective_id="obj-w1-lab",
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        task_class="merge-lab",
        target_capability="orchestration.profile",
        envelope=_envelope(tenant_id, workspace_id),
        baseline=baseline,
        goal_summary="W1 merge_strategy LAB",
        success_metric="utility",
        dataset_id="ds-1",
        dataset_content_digest="b" * 64,
        acceptance_criteria_ref="crit-1",
        aggregate_limits=limits,
        created_by="operator",
        created_at=now,
        min_utility_delta=0.01,
    )


def test_merge_strategy_configuration_digest_stable() -> None:
    d1 = merge_strategy_configuration_digest(MergeStrategy.LAST_WINS)
    d2 = merge_strategy_configuration_digest(MergeStrategy.LAST_WINS)
    assert d1 == d2
    assert len(d1) == 64


def test_foreign_tenant_candidate_rejected() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    gate = AgentStaticGate(store)
    objective = sample_w1_objective(baseline=baseline)
    now = datetime.now(UTC)
    draft = AgentCandidateDraft(
        candidate_id="cand-1",
        objective_id=objective.objective_id,
        search_run_id="run-1",
        tenant_id="foreign",
        workspace_id=objective.workspace_id,
        lineage_id="lineage-1",
        generated_by="test",
        generation_strategy="rule_based_w1_merge",
        design_rationale="x",
        baseline=baseline,
        candidate_configuration_digest=merge_strategy_configuration_digest(MergeStrategy.CONCAT),
        configuration_delta=ConfigurationDelta(
            prior_value=MergeStrategy.LAST_WINS,
            replacement_value=MergeStrategy.CONCAT,
        ),
        created_at=now,
    )
    search_run = AgentDesignSearchRun(
        search_run_id="run-1",
        objective_id=objective.objective_id,
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        task_class=objective.task_class,
        envelope=objective.envelope,
        strategy_name="rule_based_w1_merge",
        status="running",
        baseline=baseline,
        resource_accounting=ResourceAccountingEvidence(),
        started_at=now,
    )
    decision = gate.validate_candidate(
        draft,
        objective=objective,
        search_run=search_run,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
    )
    assert not decision.passed
    assert "foreign_tenant" in decision.rule_ids


def test_foreign_workspace_rejected() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    gate = AgentStaticGate(store)
    objective = sample_w1_objective(baseline=baseline)
    now = datetime.now(UTC)
    draft = AgentCandidateDraft(
        candidate_id="cand-1",
        objective_id=objective.objective_id,
        search_run_id="run-1",
        tenant_id=objective.tenant_id,
        workspace_id="foreign-ws",
        lineage_id="lineage-1",
        generated_by="test",
        generation_strategy="rule_based_w1_merge",
        design_rationale="x",
        baseline=baseline,
        candidate_configuration_digest=merge_strategy_configuration_digest(MergeStrategy.CONCAT),
        configuration_delta=ConfigurationDelta(
            prior_value=MergeStrategy.LAST_WINS,
            replacement_value=MergeStrategy.CONCAT,
        ),
        created_at=now,
    )
    search_run = AgentDesignSearchRun(
        search_run_id="run-1",
        objective_id=objective.objective_id,
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        task_class=objective.task_class,
        envelope=objective.envelope,
        strategy_name="rule_based_w1_merge",
        status="running",
        baseline=baseline,
        resource_accounting=ResourceAccountingEvidence(),
        started_at=now,
    )
    decision = gate.validate_candidate(
        draft,
        objective=objective,
        search_run=search_run,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
    )
    assert not decision.passed
    assert "foreign_workspace" in decision.rule_ids


def test_invalid_configuration_digest_rejected() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    gate = AgentStaticGate(store)
    objective = sample_w1_objective(baseline=baseline)
    now = datetime.now(UTC)
    draft = AgentCandidateDraft(
        candidate_id="cand-1",
        objective_id=objective.objective_id,
        search_run_id="run-1",
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        lineage_id="lineage-1",
        generated_by="test",
        generation_strategy="rule_based_w1_merge",
        design_rationale="x",
        baseline=baseline,
        candidate_configuration_digest="0" * 64,
        configuration_delta=ConfigurationDelta(
            prior_value=MergeStrategy.LAST_WINS,
            replacement_value=MergeStrategy.CONCAT,
        ),
        created_at=now,
    )
    search_run = AgentDesignSearchRun(
        search_run_id="run-1",
        objective_id=objective.objective_id,
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        task_class=objective.task_class,
        envelope=objective.envelope,
        strategy_name="rule_based_w1_merge",
        status="running",
        baseline=baseline,
        resource_accounting=ResourceAccountingEvidence(),
        started_at=now,
    )
    decision = gate.validate_candidate(
        draft,
        objective=objective,
        search_run=search_run,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
    )
    assert not decision.passed
    assert "invalid_configuration" in decision.rule_ids


def test_baseline_binding_verified() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    gate = AgentStaticGate(store)
    objective = sample_w1_objective(baseline=baseline)
    decision = gate.validate_baseline_binding(
        baseline,
        objective=objective,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
        task_class=objective.task_class,
    )
    assert decision.passed


def _w2(module: ModuleType, name: str) -> Any:
    symbol = optional(module, name, None)
    assert symbol is not None, f"W2 interface missing: {module.__name__}.{name}"
    return symbol


def w2_objective(
    store: InMemoryProfileVersionStore,
    *,
    merge: str = "last_wins",
    max_parallel_nodes: int | None = None,
    max_candidates: int = 3,
    surfaces: tuple[str, ...] = ("merge_strategy", "max_parallel_nodes"),
) -> Any:
    now = datetime.now(UTC)
    payload: dict[str, object] = {"merge_strategy": merge}
    if max_parallel_nodes is not None:
        payload["max_parallel_nodes"] = max_parallel_nodes
    store.create_from_draft(
        ProfileVersionDraft(
            version_id="baseline-w2",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload=payload,
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id="tenant-a",
        task_class="merge-lab",
    )
    digest = _w2(adas_static_gate, "w2_configuration_digest")(MergeStrategy(merge), max_parallel_nodes)
    return _w2(adas_contracts, "W2AgentDesignObjective").model_validate(
        {
            "objective_id": "obj-w2-lab",
            "tenant_id": "tenant-a",
            "workspace_id": "ws-a",
            "task_class": "merge-lab",
            "target_capability": "orchestration.profile",
            "envelope": _envelope(),
            "baseline": BaselineConfigurationRef(
                baseline_version_id="baseline-w2",
                baseline_configuration_digest=digest,
                artifact_type=ProfileArtifactType.ORCHESTRATION,
            ),
            "goal_summary": "W2 LAB",
            "success_metric": "utility",
            "dataset_id": "ds-1",
            "dataset_content_digest": "b" * 64,
            "acceptance_criteria_ref": "crit-1",
            "admitted_configuration_surface": surfaces,
            "aggregate_limits": {
                "max_candidates": max_candidates,
                "aggregate_token_allowance": 10_000.0,
                "aggregate_monetary_allowance": 100.0,
                "deadline_at": now + timedelta(hours=1),
            },
            "created_by": "operator",
            "created_at": now,
        }
    )


def w2_propose(
    objective: Any,
    *,
    merge: str = "last_wins",
    max_parallel_nodes: int | None = None,
    known: frozenset[str] = frozenset(),
) -> tuple[Any, ...]:
    return _w2(adas_strategies, "RuleBasedW2VariantStrategy")().propose(
        objective=objective,
        search_run_id="run-w2",
        context=_w2_context(objective),
        baseline_merge_strategy=MergeStrategy(merge),
        baseline_max_parallel_nodes=max_parallel_nodes,
        known_configuration_digests=known,
    )


def _w2_draft(
    objective: Any,
    *,
    admitted_field: str,
    prior: object,
    replacement: object,
    scope: str,
    binding: dict[str, str] | None = None,
    candidate_id: str = "cand-w2",
) -> Any:
    merge, parallel = MergeStrategy.LAST_WINS, None
    if admitted_field == "merge_strategy":
        merge = MergeStrategy(str(replacement))
    elif type(replacement) is int:
        parallel = replacement
    delta = _w2(adas_contracts, "W2ConfigurationDelta").model_validate(
        {
            "admitted_field": admitted_field,
            "prior_value": prior,
            "replacement_value": replacement,
            "change_scope": scope,
            "domain_binding": binding,
        }
    )
    return _w2(adas_contracts, "W2AgentCandidateDraft").model_validate(
        {
            "candidate_id": candidate_id,
            "objective_id": objective.objective_id,
            "search_run_id": "run-w2",
            "tenant_id": objective.tenant_id,
            "workspace_id": objective.workspace_id,
            "lineage_id": f"lineage-{candidate_id}",
            "generated_by": "test",
            "generation_strategy": "test",
            "design_rationale": "x",
            "baseline": objective.baseline,
            "candidate_configuration_digest": _w2(adas_static_gate, "w2_configuration_digest")(merge, parallel),
            "configuration_delta": delta,
            "created_at": datetime.now(UTC),
        }
    )


def _binding(**overrides: str) -> dict[str, str]:
    return {"tenant_id": "tenant-a", "workspace_id": "ws-a", "task_class": "merge-lab", **overrides}


def _merge_draft(objective: Any, *, scope: str = "domain", binding: dict[str, str] | None = None) -> Any:
    return _w2_draft(
        objective,
        admitted_field="merge_strategy",
        prior="last_wins",
        replacement="concat",
        scope=scope,
        binding=binding if binding is not None else _binding(),
    )


def _parallel_draft(objective: Any, replacement: object, *, prior: int | None = None) -> Any:
    return _w2_draft(
        objective,
        admitted_field="max_parallel_nodes",
        prior=prior,
        replacement=replacement,
        scope="invariant",
    )


def _gate_w2(store: InMemoryProfileVersionStore, objective: Any, draft: Any) -> Any:
    return AgentStaticGate(store).validate_w2_candidate(
        draft,
        objective=objective,
        search_run_id="run-w2",
        authoritative_tenant_id="tenant-a",
        authoritative_workspace_id="ws-a",
    )


def test_w2_domain_delta_rejected_for_other_task_class() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    assert _gate_w2(store, objective, _merge_draft(objective)).passed
    decision = _gate_w2(store, objective, _merge_draft(objective, binding=_binding(task_class="other-lab")))
    assert not decision.passed
    assert decision.rule_ids == ("task_class_mismatch",)


def test_w2_domain_delta_cannot_be_declared_invariant() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    decision = _gate_w2(store, objective, _merge_draft(objective, scope="invariant"))
    assert not decision.passed
    assert decision.rule_ids == ("scope_misdeclared",)


def test_w2_foreign_tenant_domain_reference_rejected() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    for override in ({"tenant_id": "tenant-b"}, {"workspace_id": "ws-b"}):
        decision = _gate_w2(store, objective, _merge_draft(objective, binding=_binding(**override)))
        assert not decision.passed
        assert decision.rule_ids == ("foreign_domain_reference",)


def test_w2_excluded_surface_rejected_with_rule_id() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store, surfaces=("merge_strategy",))
    unknown = _w2_draft(objective, admitted_field="tool_policy", prior=None, replacement="any", scope="invariant")
    for draft in (unknown, _parallel_draft(objective, 2)):
        decision = _gate_w2(store, objective, draft)
        assert not decision.passed
        assert decision.rule_ids == ("excluded_surface",)


def test_w2_each_candidate_gated_and_rejection_archived(tmp_path: Path) -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    drafts = (*w2_propose(objective), _parallel_draft(objective, 8))
    decisions = [_gate_w2(store, objective, draft) for draft in drafts]
    assert [d.passed for d in decisions] == [True, True, False]
    scope = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
    database = tmp_path / "w2.db"
    for archive in (InMemoryAgentDesignArchive(), SQLiteAgentDesignArchive(database)):
        for draft, decision in zip(drafts, decisions, strict=True):
            base = {
                "candidate_id": draft.candidate_id,
                "objective_id": draft.objective_id,
                "search_run_id": draft.search_run_id,
                "lineage_id": draft.lineage_id,
                "envelope": objective.envelope,
                "baseline": draft.baseline,
                "candidate_configuration_digest": draft.candidate_configuration_digest,
                "configuration_delta": draft.configuration_delta,
                "created_by": objective.created_by,
                "created_at": draft.created_at,
                **scope,
            }
            archive.append_candidate_snapshot(
                AgentCandidateRecord(
                    snapshot_id=f"snap-{draft.candidate_id}-0",
                    sequence=0,
                    status=AgentCandidateStatus.DRAFT,
                    **base,
                ),
                **scope,
            )
            status = (
                AgentCandidateStatus.STATIC_GATE_PASSED if decision.passed else AgentCandidateStatus.STATIC_GATE_FAILED
            )
            archive.append_candidate_snapshot(
                AgentCandidateRecord(
                    snapshot_id=f"snap-{draft.candidate_id}-1",
                    sequence=1,
                    status=status,
                    static_gate_result=decision.as_record_payload(),
                    rejection_reason=None if decision.passed else decision.reason,
                    **base,
                ),
                **scope,
            )
        for draft, decision in zip(drafts, decisions, strict=True):
            latest = archive.get_latest_candidate_snapshot(draft.candidate_id, **scope)
            assert latest is not None
            assert latest.configuration_delta == draft.configuration_delta
            assert latest.static_gate_result is not None
            assert latest.static_gate_result["passed"] is decision.passed
        rejected = archive.get_latest_candidate_snapshot(drafts[-1].candidate_id, **scope)
        assert rejected is not None
        assert rejected.status is AgentCandidateStatus.STATIC_GATE_FAILED
        assert list(rejected.static_gate_result["rule_ids"]) == ["disallowed_configuration"]


def test_w2_max_parallel_nodes_outside_allow_list_rejected_with_rule_id() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store, max_parallel_nodes=2)
    for value in (3, 8, 256, 0):
        decision = _gate_w2(store, objective, _parallel_draft(objective, value, prior=2))
        assert not decision.passed
        assert decision.rule_ids == ("disallowed_configuration",)
    noop = _gate_w2(store, objective, _parallel_draft(objective, 2, prior=2))
    assert noop.rule_ids == ("noop_replacement",)
    stale = _gate_w2(store, objective, _parallel_draft(objective, 4, prior=1))
    assert stale.rule_ids == ("prior_value_mismatch",)


def test_w2_max_parallel_nodes_bool_or_unset_replacement_rejected() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store, max_parallel_nodes=2)
    for value in (True, False, None, "4"):
        decision = _gate_w2(store, objective, _parallel_draft(objective, value, prior=2))
        assert not decision.passed
        assert decision.rule_ids == ("invalid_configuration",)


def test_w2_archive_rejects_bool_int_replacement_alias(tmp_path: Path) -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    draft = _parallel_draft(objective, 1)
    swapped = _parallel_draft(objective, True)
    scope = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
    base = {
        "candidate_id": draft.candidate_id,
        "objective_id": draft.objective_id,
        "search_run_id": draft.search_run_id,
        "lineage_id": draft.lineage_id,
        "envelope": objective.envelope,
        "baseline": draft.baseline,
        "candidate_configuration_digest": draft.candidate_configuration_digest,
        "created_by": objective.created_by,
        "created_at": draft.created_at,
        **scope,
    }
    for archive in (InMemoryAgentDesignArchive(), SQLiteAgentDesignArchive(tmp_path / "alias.db")):
        archive.append_candidate_snapshot(
            AgentCandidateRecord(
                snapshot_id="snap-0",
                sequence=0,
                status=AgentCandidateStatus.DRAFT,
                configuration_delta=draft.configuration_delta,
                **base,
            ),
            **scope,
        )
        with pytest.raises(AgentDesignArchiveError, match="immutable configuration lineage"):
            archive.append_candidate_snapshot(
                AgentCandidateRecord(
                    snapshot_id="snap-1",
                    sequence=1,
                    status=AgentCandidateStatus.STATIC_GATE_PASSED,
                    static_gate_result=_gate_w2(store, objective, draft).as_record_payload(),
                    configuration_delta=swapped.configuration_delta,
                    **base,
                ),
                **scope,
            )


def test_w2_foreign_scope_and_binding_negatives() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    gate = AgentStaticGate(store)
    draft = _merge_draft(objective)
    for update, rule in (
        ({"tenant_id": "tenant-b"}, "foreign_tenant"),
        ({"workspace_id": "ws-b"}, "foreign_workspace"),
    ):
        assert _gate_w2(store, objective, draft.model_copy(update=update)).rule_ids == (rule,)
    unbound = draft.configuration_delta.model_copy(update={"domain_binding": None})
    decision = _gate_w2(store, objective, draft.model_copy(update={"configuration_delta": unbound}))
    assert decision.rule_ids == ("domain_binding_missing",)
    bound = _w2_draft(
        objective, admitted_field="max_parallel_nodes", prior=None, replacement=2, scope="invariant", binding=_binding()
    )
    assert _gate_w2(store, objective, bound).rule_ids == ("invariant_domain_binding",)
    scope = {"authoritative_tenant_id": "tenant-a", "authoritative_workspace_id": "ws-a"}
    assert gate.validate_w2_baseline_binding(objective.baseline, objective=objective, **scope).passed
    stale = objective.baseline.model_copy(update={"baseline_configuration_digest": "c" * 64})
    decision = gate.validate_w2_baseline_binding(stale, objective=objective, **scope)
    assert decision.rule_ids == ("baseline_digest_mismatch",)
    foreign_store = InMemoryProfileVersionStore()
    foreign_store.create_from_draft(
        ProfileVersionDraft(
            version_id="baseline-w2",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload={"merge_strategy": "last_wins"},
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id="tenant-b",
        task_class="merge-lab",
    )
    decision = AgentStaticGate(foreign_store).validate_w2_baseline_binding(
        objective.baseline, objective=objective, **scope
    )
    assert decision.rule_ids == ("foreign_tenant",)
