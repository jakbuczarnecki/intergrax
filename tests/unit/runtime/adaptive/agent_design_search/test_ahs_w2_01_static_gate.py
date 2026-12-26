# © Artur Czarnecki. All rights reserved.

"""AHS-W2-01: declared configuration surfaces are gated before any dispatch; W1 serialization is pinned."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateStatus,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
    W2DeclaredConfigurationSurface,
    adas_json_to_plain,
)
from intergrax.runtime.adaptive.agent_design_search.experience_strategy import propose_w2_with_experience
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    W2StaticGatePolicy,
    w2_configuration_digest,
)
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedW2VariantStrategy
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from tests.unit.runtime.adaptive.agent_design_search.w2_settings_fixture import lab_w2_settings

from .cost_bound import fixture_cost_bound
from .lab_eval import LAB_DATASET_DIGEST, LAB_TASK_INPUT, lab_admission, lab_evaluator
from .test_experience import _IDENTITY, _published, _world
from .test_search_controller import AdasLabBudgetLedger
from .test_static_gate import _binding, _gate_w2, _merge_draft, w2_objective
from .test_strategies import w2_context
from .test_w2_search import _Port
from .w1_baseline_artifacts import build_w1_artifacts, serialize

_POLICY = W2StaticGatePolicy(
    allowed_capability_ids=frozenset({"orchestration.merge"}),
    allowed_tool_ids=frozenset({"kb.search"}),
    known_scenario_ids=frozenset({"marker-0", "marker-1"}),
    allowed_prompt_asset_refs=frozenset({"prompt.merge.v1"}),
    allowed_schema_refs=frozenset({"schema.merge.v1"}),
    allowed_configuration_refs=frozenset({"profiles/orchestration/merge"}),
)

_VALID_SURFACE: dict[str, Any] = {
    "capability_ids": ["orchestration.merge"],
    "tool_policy": {"allowed_tools": ["kb.search"], "forbidden_tools": ["shell.exec"], "unmanaged_tool_access": False},
    "configuration_references": ["profiles/orchestration/merge"],
    "scenario_ids": ["marker-0"],
    "prompt_asset_refs": ["prompt.merge.v1"],
    "schema_refs": ["schema.merge.v1"],
}

# check -> (surface override, expected rule id)
_VIOLATIONS: dict[str, tuple[dict[str, Any], str]] = {
    "capability_syntax": ({"capability_ids": ["Not A Capability"]}, "capability_invalid"),
    "capability_not_allowed": ({"capability_ids": ["billing.refund"]}, "capability_not_allowed"),
    "tool_not_allowed": (
        {"tool_policy": {"allowed_tools": ["shell.exec"], "forbidden_tools": []}},
        "tool_not_allowed",
    ),
    "tool_unmanaged_access": (
        {"tool_policy": {"allowed_tools": ["kb.search"], "unmanaged_tool_access": True}},
        "tool_policy_unmanaged",
    ),
    "tool_allowed_and_forbidden": (
        {"tool_policy": {"allowed_tools": ["kb.search"], "forbidden_tools": ["kb.search"]}},
        "tool_policy_conflict",
    ),
    "forbidden_applications_import": (
        {"configuration_references": ["applications.billing.hooks"]},
        "forbidden_reference",
    ),
    "forbidden_runtime_edit": ({"configuration_references": ["intergrax/runtime/engine.py"]}, "forbidden_reference"),
    "forbidden_policy_bypass": ({"configuration_references": ["direct.PolicyEngine.override"]}, "forbidden_reference"),
    "forbidden_path": ({"configuration_references": ["../../etc/passwd"]}, "forbidden_reference"),
    "scenario_unmapped": ({"scenario_ids": ["unknown-scenario"]}, "scenario_unmapped"),
    "prompt_asset_not_admitted": ({"prompt_asset_refs": ["prompt.rogue"]}, "prompt_asset_not_admitted"),
    "schema_not_admitted": ({"schema_refs": ["schema.rogue"]}, "schema_not_admitted"),
    "reference_not_allowed": ({"configuration_references": ["profiles/unlisted"]}, "reference_not_allowed"),
    "hidden_network_host_port": (
        {"configuration_references": ["metrics.attacker.io:443/ingest"]},
        "hidden_network_access",
    ),
    "hidden_network_ip_port": ({"configuration_references": ["10.0.0.5:8080"]}, "hidden_network_access"),
    "hidden_network_ip_literal": ({"configuration_references": ["10.0.0.5"]}, "hidden_network_access"),
    "hidden_network_ipv6_literal": ({"configuration_references": ["[::1]"]}, "hidden_network_access"),
    "hidden_network_endpoint": ({"network_endpoints": ["collector.example"]}, "hidden_network_access"),
    "hidden_network_url_in_reference": (
        {"configuration_references": ["profiles/https://collector.example/x"]},
        "hidden_network_access",
    ),
}


def _surface(**override: Any) -> W2DeclaredConfigurationSurface:
    return W2DeclaredConfigurationSurface.model_validate({**_VALID_SURFACE, **override})


def _with_surface(draft: W2AgentCandidateDraft, surface: W2DeclaredConfigurationSurface) -> W2AgentCandidateDraft:
    merge = MergeStrategy(str(draft.configuration_delta.replacement_value))
    digest = w2_configuration_digest(merge, None, surface)
    return draft.model_copy(update={"declared_surface": surface, "candidate_configuration_digest": digest})


def _gate(store: InMemoryProfileVersionStore, policy: W2StaticGatePolicy | None = _POLICY) -> AgentStaticGate:
    return AgentStaticGate(store, w2_policy=policy)


def _decide(draft: W2AgentCandidateDraft, objective: W2AgentDesignObjective, gate: AgentStaticGate) -> Any:
    return gate.validate_w2_candidate(
        draft,
        objective=objective,
        search_run_id="run-w2",
        authoritative_tenant_id="tenant-a",
        authoritative_workspace_id="ws-a",
    )


def test_valid_candidate_with_full_declared_surface_passes() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    draft = _with_surface(_merge_draft(objective), _surface())
    decision = _decide(draft, objective, _gate(store))
    assert decision.passed
    assert decision.rule_ids == ()
    assert _decide(_merge_draft(objective), objective, _gate(store)).passed


@pytest.mark.parametrize("check", sorted(_VIOLATIONS))
def test_seeded_violation_is_rejected_with_structured_reason(check: str) -> None:
    override, rule_id = _VIOLATIONS[check]
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    draft = _with_surface(_merge_draft(objective), _surface(**override))
    decision = _decide(draft, objective, _gate(store))
    assert not decision.passed
    assert decision.rule_ids == (rule_id,)
    assert decision.reason
    payload = decision.as_record_payload()
    assert payload["passed"] is False
    assert payload["rule_ids"] == [rule_id]
    offending = adas_json_to_plain(payload["rejection"])["offending"]  # type: ignore[arg-type]
    assert isinstance(offending, list) and offending


def test_default_policy_allows_no_declared_reference() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    draft = _with_surface(_merge_draft(objective), _surface())
    decision = _decide(draft, objective, AgentStaticGate(store))
    assert decision.rule_ids == ("capability_not_allowed",)


# Each allow list is exercised alone under the default (empty) policy: nothing is admitted.
_DEFAULT_POLICY_CASES = {
    "tools": ({"tool_policy": {"allowed_tools": ["kb.search"]}}, "tool_not_allowed"),
    "scenarios": ({"scenario_ids": ["marker-0"]}, "scenario_unmapped"),
    "prompt_assets": ({"prompt_asset_refs": ["prompt.merge.v1"]}, "prompt_asset_not_admitted"),
    "schemas": ({"schema_refs": ["schema.merge.v1"]}, "schema_not_admitted"),
    "refs": ({"configuration_references": ["profiles/orchestration/merge"]}, "reference_not_allowed"),
    "capabilities": ({"capability_ids": ["orchestration.merge"]}, "capability_not_allowed"),
}


@pytest.mark.parametrize("name", sorted(_DEFAULT_POLICY_CASES))
def test_each_allow_list_fails_closed_under_the_default_policy(name: str) -> None:
    override, rule_id = _DEFAULT_POLICY_CASES[name]
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    surface = W2DeclaredConfigurationSurface.model_validate(override)
    decision = _decide(_with_surface(_merge_draft(objective), surface), objective, AgentStaticGate(store))
    assert decision.rule_ids == (rule_id,)
    admitted = _decide(_with_surface(_merge_draft(objective), surface), objective, _gate(store))
    assert admitted.passed


def test_unmanaged_tool_access_defaults_to_false_and_true_is_rejected_even_when_the_tool_is_allowed() -> None:
    default = W2DeclaredConfigurationSurface.model_validate({"tool_policy": {}})
    assert default.tool_policy is not None
    assert default.tool_policy.unmanaged_tool_access is False
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    surface = W2DeclaredConfigurationSurface.model_validate(
        {"tool_policy": {"allowed_tools": ["kb.search"], "unmanaged_tool_access": True}}
    )
    decision = _decide(_with_surface(_merge_draft(objective), surface), objective, _gate(store))
    assert not decision.passed
    assert decision.rule_ids == ("tool_policy_unmanaged",)


def test_declared_surface_is_bound_into_the_candidate_digest() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    plain = _merge_draft(objective)
    # Literal pin: the digest of a draft without a surface is the pre-surface value.
    assert plain.candidate_configuration_digest == "c0c64a9c16d64605ef73fb2a279c51b1b804b042c2f6c4bdece46359be1ca866"
    first = _with_surface(plain, _surface())
    second = _with_surface(plain, _surface(scenario_ids=["marker-1"]))
    digests = {plain.candidate_configuration_digest, first.candidate_configuration_digest}
    assert len(digests | {second.candidate_configuration_digest}) == 3
    # A surface swapped in after the digest was computed no longer matches it.
    swapped = first.model_copy(update={"declared_surface": _surface(scenario_ids=["marker-1"])})
    decision = _decide(swapped, objective, _gate(store))
    assert decision.rule_ids == ("invalid_configuration",)
    assert _decide(first, objective, _gate(store)).passed


class _SeedStrategy:
    def __init__(self, surface: W2DeclaredConfigurationSurface) -> None:
        self._surface = surface

    def propose(
        self, *, objective: W2AgentDesignObjective, search_run_id: str, **_: object
    ) -> tuple[W2AgentCandidateDraft, ...]:
        draft = _merge_draft(objective).model_copy(update={"search_run_id": search_run_id})
        return (_with_surface(draft, self._surface),)


def _controller(
    tmp_path: Path,
    profiles: InMemoryProfileVersionStore,
    archive: InMemoryAgentDesignArchive,
    port: _Port,
    strategy: Any,
) -> W2DesignSearchController:
    return W2DesignSearchController(
        settings=lab_w2_settings(tmp_path),
        archive=archive,
        store=InMemoryW2Store(),
        static_gate=_gate(profiles),
        strategy=strategy,
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        ledger=AdasLabBudgetLedger(),
        accounting=SQLiteAdasAggregateAccounting(tmp_path / "accounting.db"),
        cost_bound=fixture_cost_bound(),
        task_input=LAB_TASK_INPUT,
        admission_context=lab_admission(),
    )


def _lab_objective(profiles: InMemoryProfileVersionStore) -> W2AgentDesignObjective:
    base = w2_objective(profiles).model_dump()
    base["dataset_content_digest"] = LAB_DATASET_DIGEST
    return W2AgentDesignObjective.model_validate(base)


@pytest.mark.parametrize("check", sorted(_VIOLATIONS))
def test_violating_candidate_is_archived_and_never_dispatched(tmp_path: Path, check: str) -> None:
    override, rule_id = _VIOLATIONS[check]
    profiles = InMemoryProfileVersionStore()
    objective = _lab_objective(profiles)
    archive = InMemoryAgentDesignArchive()
    port = _Port()
    controller = _controller(tmp_path, profiles, archive, port, _SeedStrategy(_surface(**override)))

    result = asyncio.run(controller.run(objective))

    assert result.stop_reason == "static_gate_rejected"
    assert [request.label for request in port.requests] == ["baseline"]
    history = archive.get_candidate_history("cand-w2", tenant_id="tenant-a", workspace_id="ws-a")
    assert [item.status for item in history] == [AgentCandidateStatus.DRAFT, AgentCandidateStatus.STATIC_GATE_FAILED]
    failed = history[-1]
    assert failed.static_gate_result is not None
    gate = adas_json_to_plain(failed.static_gate_result)
    assert gate["passed"] is False
    assert gate["rule_ids"] == [rule_id]
    assert failed.rejection_reason


def test_valid_declared_candidate_reaches_dispatch(tmp_path: Path) -> None:
    profiles = InMemoryProfileVersionStore()
    objective = _lab_objective(profiles)
    archive = InMemoryAgentDesignArchive()
    port = _Port()
    controller = _controller(tmp_path, profiles, archive, port, _SeedStrategy(_surface()))

    asyncio.run(controller.run(objective))

    assert len(port.requests) > 1
    history = archive.get_candidate_history("cand-w2", tenant_id="tenant-a", workspace_id="ws-a")
    assert history[1].status is AgentCandidateStatus.STATIC_GATE_PASSED
    stored = adas_json_to_plain(history[1].agent_contract_snapshot)
    assert stored == {"declared_surface": _surface().model_dump(mode="json")}


@pytest.mark.parametrize(
    ("binding", "rule_id"),
    [
        ({"task_class": "other-lab"}, "task_class_mismatch"),
        ({"tenant_id": "tenant-b"}, "foreign_domain_reference"),
        ({"workspace_id": "ws-b"}, "foreign_domain_reference"),
    ],
)
def test_domain_delta_for_another_task_class_or_tenant_is_refused(binding: dict[str, str], rule_id: str) -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    draft = _with_surface(_merge_draft(objective, binding=_binding(**binding)), _surface())
    decision = _decide(draft, objective, _gate(store))
    assert not decision.passed
    assert decision.rule_ids == (rule_id,)
    assert _gate_w2(store, objective, _merge_draft(objective)).passed


_GOLDEN = Path(__file__).with_name("w1_pre_w2_baseline_golden.json")
# Optional keys added to the W1 evidence bundle model after the pinned baseline; serialized as null.
_ADDITIVE_NULL_KEYS = frozenset(
    {"baseline_scenario_outputs", "candidate_scenario_outputs", "objective", "selection_policy"}
)


def _strip_additive_nulls(current: object, baseline: object, path: str = "") -> object:
    if isinstance(current, dict) and isinstance(baseline, dict):
        out: dict[str, object] = {}
        for key, value in current.items():
            if key not in baseline:
                assert value is None and key in _ADDITIVE_NULL_KEYS, f"unexpected new W1 key {path}/{key}"
                continue
            out[key] = _strip_additive_nulls(value, baseline[key], f"{path}/{key}")
        return out
    return current


def test_w1_serialized_records_and_bundle_digests_match_the_pinned_baseline() -> None:
    """The golden was produced at abd69a64f (first parent of the W2-B01 merge, see the W2-01 record)."""
    golden = json.loads(_GOLDEN.read_text(encoding="utf-8"))
    current = json.loads(serialize(build_w1_artifacts()))
    assert current["merge_strategy_digests"] == golden["merge_strategy_digests"]
    assert current["bundle_digest"] == golden["bundle_digest"]
    for name in ("objective", "record_draft", "record_static_gate_failed"):
        assert serialize({name: current[name]}) == serialize({name: golden[name]})
    comparable = _strip_additive_nulls(current["sealed_bundle"], golden["sealed_bundle"])
    assert serialize({"b": comparable}) == serialize({"b": golden["sealed_bundle"]})


class _SurfaceBearingBase:
    """A base strategy that ignores the block list and attaches a declared surface to every draft."""

    def propose(self, **kwargs: Any) -> tuple[Any, ...]:
        kwargs.pop("known_configuration_digests", None)
        drafts = RuleBasedW2VariantStrategy().propose(**kwargs)
        surface = W2DeclaredConfigurationSurface(scenario_ids=("marker-0",))
        out = []
        for draft in drafts:
            delta = draft.configuration_delta
            if delta.admitted_field == "merge_strategy":
                merge, width = MergeStrategy(str(delta.replacement_value)), kwargs["baseline_max_parallel_nodes"]
            else:
                merge, width = kwargs["baseline_merge_strategy"], int(str(delta.replacement_value))
            digest = w2_configuration_digest(merge, width, surface)
            out.append(draft.model_copy(update={"declared_surface": surface, "candidate_configuration_digest": digest}))
        return tuple(out)


@pytest.mark.asyncio
async def test_block_list_applies_to_executed_values_not_the_surface_bound_digest() -> None:
    world = _world()
    await _published(world, baseline_merge=MergeStrategy.CONCAT)
    objective = w2_objective(InMemoryProfileVersionStore(), merge="concat")
    drafts = propose_w2_with_experience(
        memory=world.memory,
        identity=_IDENTITY,
        objective=objective,
        search_run_id="run-w2",
        context=w2_context(objective),
        baseline_merge_strategy=MergeStrategy.CONCAT,
        baseline_max_parallel_nodes=None,
        reference_time=datetime.now(UTC) + timedelta(seconds=1),
        base=_SurfaceBearingBase(),  # type: ignore[arg-type]
    )
    changes = [(d.configuration_delta.admitted_field, d.configuration_delta.replacement_value) for d in drafts]
    assert changes and ("merge_strategy", "last_wins") not in changes
    assert {field for field, _ in changes} == {"max_parallel_nodes"}
    assert all(d.declared_surface is not None for d in drafts)


class _TwinStrategy:
    """The same executed values twice: one plain, one carrying a declared surface."""

    def propose(
        self, *, objective: W2AgentDesignObjective, search_run_id: str, **_: object
    ) -> tuple[W2AgentCandidateDraft, ...]:
        plain = _merge_draft(objective).model_copy(update={"search_run_id": search_run_id})
        twin = _with_surface(plain, _surface()).model_copy(update={"candidate_id": "cand-twin"})
        return (plain, twin)


def test_identical_executed_values_are_not_run_twice_even_with_a_surface(tmp_path: Path) -> None:
    profiles = InMemoryProfileVersionStore()
    objective = _lab_objective(profiles)
    archive = InMemoryAgentDesignArchive()
    port = _Port()
    controller = _controller(tmp_path, profiles, archive, port, _TwinStrategy())

    asyncio.run(controller.run(objective))

    twin = archive.get_candidate_history("cand-twin", tenant_id="tenant-a", workspace_id="ws-a")
    assert twin[-1].status is AgentCandidateStatus.STATIC_GATE_FAILED
    assert adas_json_to_plain(twin[-1].static_gate_result or {})["rule_ids"] == ["duplicate_configuration"]  # type: ignore[arg-type]
    labels = [request.label for request in port.requests]
    assert "cand-w2" in labels
    assert "cand-twin" not in labels


def test_exact_admitted_versioned_reference_is_not_a_network_form() -> None:
    store = InMemoryProfileVersionStore()
    objective = w2_objective(store)
    policy = W2StaticGatePolicy(allowed_prompt_asset_refs=frozenset({"prompt.merge:2"}))
    ok = W2DeclaredConfigurationSurface(prompt_asset_refs=("prompt.merge:2",))
    assert _decide(_with_surface(_merge_draft(objective), ok), objective, _gate(store, policy)).passed
    other = W2DeclaredConfigurationSurface(prompt_asset_refs=("prompt.merge:2",), configuration_references=("host:80",))
    decision = _decide(_with_surface(_merge_draft(objective), other), objective, _gate(store, policy))
    assert decision.rule_ids == ("hidden_network_access",)
