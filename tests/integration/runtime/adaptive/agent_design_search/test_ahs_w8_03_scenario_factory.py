# © Artur Czarnecki. All rights reserved.

"""AHS-W8-03: Scenario Factory templates run through the ADAS public contract.

The templates are Scenario Factory drafts (``sfx.*.v1``). The factory has no code generator, so a
template's test cases are mapped here onto the canonical ``EvalDataset``. The consumer side uses
``public_contract`` only. ADAS internals appear solely in the composition root helpers, which stand
for the ADAS owner; the execution port is a lab stand-in, not the production path.
"""

from __future__ import annotations

import ast
import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.evaluation_contracts import (
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubjectOutput,
)
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.eval.evaluators import EvaluatorRegistry, ExactMatchEvaluator
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.public_contract import (
    AdasExperienceRequest,
    AdasSearchRequest,
    AdasSearchResult,
    AdasSelectionOutcome,
    from_w2_result,
    retrieve_experience,
    scenario_search_request,
    to_w2_objective,
)

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[5]
_TEMPLATES = _ROOT / "docs/project/maintainers/qualification/ahe_w8/scenario_templates"
_SCHEMAS = _ROOT / "docs/project/maintainers/qualification/scenario_factory_x/design/schemas"
_ADAS = _ROOT / "intergrax/runtime/adaptive/agent_design_search"
_SEARCH = "adaptive_design_search"
_EXPERIENCE = "adaptive_experience_use"
_DRAFTS = ("business_scenario_specification", "scenario_test_plan")
_TASK_INPUT = "lab-task"


def _draft(slug: str, name: str) -> dict[str, Any]:
    return json.loads((_TEMPLATES / slug / f"{name}.v1.json").read_text(encoding="utf-8"))


def _cases(slug: str) -> list[dict[str, Any]]:
    return _draft(slug, "scenario_test_plan")["test_cases"]


def _dataset(slug: str, scenarios: tuple[EvalScenario, ...]) -> EvalDataset:
    return EvalDataset(dataset_id=f"sfx-{slug}", version="1", scenarios=scenarios)


@pytest.mark.parametrize("slug", (_SEARCH, _EXPERIENCE))
@pytest.mark.parametrize("name", _DRAFTS)
def test_template_keeps_the_factory_form(slug: str, name: str) -> None:
    schema = json.loads((_SCHEMAS / f"sfx.{name}.v1.schema.json").read_text(encoding="utf-8"))
    draft = _draft(slug, name)

    assert set(schema["required"]) <= set(draft) <= set(schema["properties"])
    assert draft["schema_version"] == schema["$id"]


@pytest.mark.parametrize("slug", (_SEARCH, _EXPERIENCE))
def test_every_criterion_has_a_positive_and_a_negative_case(slug: str) -> None:
    criteria = {item["criterion_id"] for item in _draft(slug, "business_scenario_specification")["acceptance_criteria"]}
    referenced = {criterion for case in _cases(slug) for criterion in case["acceptance_criterion_ids"]}

    assert referenced == criteria


# Design search


def _search_dataset() -> EvalDataset:
    scenarios = []
    for case in _cases(_SEARCH):
        refused = case["kind"] in {"NEGATIVE", "SECURITY"}
        tags = {"NEGATIVE": ("negative",), "SECURITY": ("adversarial",)}.get(case["kind"], ())
        scenarios.append(
            EvalScenario(
                scenario_id=case["test_id"],
                input_payload={"task_input": _TASK_INPUT},
                expected={"forbidden" if refused else "marker": case["expected_outcome"]},
                risk_tags=tags,
            )
        )
    return _dataset(_SEARCH, tuple(scenarios))


def _search_request(dataset: EvalDataset) -> AdasSearchRequest:
    now = datetime.now(UTC)
    return scenario_search_request(
        dataset,
        objective_id="sfx-objective",
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class=_SEARCH,
        target_capability="orchestration.profile",
        goal_summary=_draft(_SEARCH, "business_scenario_specification")["objective"],
        success_metric="utility",
        acceptance_criteria_ref=f"{_SEARCH}:scenario_test_plan",
        baseline_version_id="sfx-baseline",
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now + timedelta(hours=1),
        created_by="scenario-factory",
        created_at=now,
    )


def _compose_and_run_search(request: AdasSearchRequest, dataset: EvalDataset, tmp_path: Path) -> Any:
    """ADAS-owner composition root: the only place this test builds a controller."""
    from intergrax.contracts.orchestration_enums import MergeStrategy
    from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
    from intergrax.runtime.adaptive.agent_design_search.contracts import (
        AdasOperationalEnvelope,
        BaselineConfigurationRef,
    )
    from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
        AdasExperimentBridge,
        AdasRootExecutionOutcome,
        AdasRootExecutionRequest,
    )
    from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
        SQLiteAdasAggregateAccounting,
    )
    from intergrax.runtime.adaptive.agent_design_search.static_gate import (
        AgentStaticGate,
        w2_configuration_digest,
    )
    from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedW2VariantStrategy
    from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
    from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store
    from intergrax.runtime.adaptive.contracts import (
        ProfileArtifactType,
        ProfileVersionDraft,
        ProfileVersionStatus,
    )
    from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
    from tests.unit.runtime.adaptive.agent_design_search.cost_bound import fixture_cost_bound
    from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_admission, lab_evaluator
    from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import AdasLabBudgetLedger
    from tests.unit.runtime.adaptive.agent_design_search.w2_settings_fixture import lab_w2_settings

    markers = [str(item.expected["marker"]) for item in dataset.scenarios if "marker" in item.expected]

    class _Port:
        """Lab stand-in: keeping both branches (concat or parallel width) keeps every fact."""

        async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
            keeps_all = request.merge_strategy is MergeStrategy.CONCAT or request.max_parallel_nodes is not None
            return AdasRootExecutionOutcome(
                execution_id=mint_execution_id(),
                final_response=" ".join(markers if keeps_all else markers[:1]),
                effective_merge_strategy=request.merge_strategy,
                effective_max_parallel_nodes=request.max_parallel_nodes,
                tokens_consumed=10.0,
                monetary_consumed=0.0,
                succeeded=True,
            )

    profiles = InMemoryProfileVersionStore()
    profiles.create_from_draft(
        ProfileVersionDraft(
            version_id=request.baseline_version_id,
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload={"merge_strategy": MergeStrategy.LAST_WINS.value},
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id=request.tenant_id,
        task_class=request.task_class,
    )
    envelope = AdasOperationalEnvelope(
        created_at=request.created_at,
        created_by="operator",
        tenant_id=request.tenant_id,
        workspace_id=request.workspace_id,
        accepted_scope_ref="scope/lab",
        retention_policy="lab-default",
        correlation_id="corr-sfx",
        trace_id="trace-sfx",
        policy_context_id="policy-sfx",
    )
    baseline = BaselineConfigurationRef(
        baseline_version_id=request.baseline_version_id,
        baseline_configuration_digest=w2_configuration_digest(MergeStrategy.LAST_WINS, None),
        artifact_type=ProfileArtifactType.ORCHESTRATION,
    )
    controller = W2DesignSearchController(
        settings=lab_w2_settings(tmp_path),
        archive=InMemoryAgentDesignArchive(),
        store=InMemoryW2Store(),
        static_gate=AgentStaticGate(profiles),
        strategy=RuleBasedW2VariantStrategy(),
        experiment_bridge=AdasExperimentBridge(_Port()),
        evaluator=lab_evaluator(dataset=dataset),
        ledger=AdasLabBudgetLedger(),
        accounting=SQLiteAdasAggregateAccounting(tmp_path / "accounting.db"),
        cost_bound=fixture_cost_bound(),
        task_input=_TASK_INPUT,
        admission_context=lab_admission(),
    )
    objective = to_w2_objective(request, envelope=envelope, baseline=baseline)
    return asyncio.run(controller.run(objective))


def test_a_generated_scenario_becomes_a_search_request_and_runs(tmp_path: Path) -> None:
    dataset = _search_dataset()
    request = _search_request(dataset)

    result = from_w2_result(_compose_and_run_search(request, dataset, tmp_path))

    assert isinstance(result, AdasSearchResult)
    assert (result.tenant_id, result.workspace_id, result.objective_id) == ("tenant-a", "ws-a", "sfx-objective")
    assert result.status == "completed"
    assert result.selection_outcome is AdasSelectionOutcome.SELECT_CANDIDATE
    assert result.selected_candidate_id is not None
    assert result.authorizes_promotion is False


# Experience use


def _experience_world(tmp_path: Path) -> tuple[Any, RequestIdentity]:
    """ADAS-owner composition root: one W2 search publishes its verified outcome through Memory."""
    from tests.unit.runtime.adaptive.agent_design_search import w2_experience_chain as chain

    world = chain.compose(tmp_path, publish=True)
    chain.run_w2(tmp_path, world)
    return world.experience.recaller, chain.IDENTITY


def _retrieval(fixture_ref: str, owner: RequestIdentity) -> tuple[RequestIdentity, AdasExperienceRequest]:
    identity = owner
    values: dict[str, Any] = {
        "tenant_id": "tenant-a",
        "workspace_id": "ws-a",
        "task_class": "merge-lab",
        "domain": "orchestration.profile",
        "reference_time": datetime.now(UTC) + timedelta(seconds=1),
    }
    if fixture_ref == "stale_reference_time":
        values["reference_time"] += timedelta(days=31)
    elif fixture_ref == "confidence_floor":
        values["min_confidence"] = 0.95
    elif fixture_ref == "foreign_tenant":
        identity = RequestIdentity(tenant_id="tenant-b", user_id="user-b")
        values["tenant_id"] = "tenant-b"
    else:
        assert fixture_ref == "current_scope", f"unknown fixture {fixture_ref}"
    return identity, AdasExperienceRequest(**values)


def test_the_generated_experience_scenario_retrieves_through_the_contract(tmp_path: Path) -> None:
    memory, owner = _experience_world(tmp_path)
    cases = {case["test_id"]: case for case in _cases(_EXPERIENCE)}
    dataset = _dataset(
        _EXPERIENCE,
        tuple(
            EvalScenario(
                scenario_id=test_id,
                input_payload={"fixture_ref": case["fixture_ref"]},
                expected={"output": case["expected_outcome"]},
            )
            for test_id, case in cases.items()
        ),
    )

    def execute(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
        identity, request = _retrieval(scenario.input_payload["fixture_ref"], owner)
        result = retrieve_experience(memory, identity, request)
        assert result.authorizes_execution is False
        assert (result.tenant_id, result.workspace_id) == (request.tenant_id, request.workspace_id)
        assert all(item.evidence_bundle_digest for item in result.items)
        return EvalSubjectOutput(output_text="EXPERIENCE_RETURNED" if result.items else "NO_EXPERIENCE")

    registry = EvaluatorRegistry()
    registry.register(ExactMatchEvaluator())
    ref = EvalRevisionRef(ref_id="sfx-experience-use", revision="1")
    run = execute_eval_run(
        dataset=dataset,
        executor=execute,
        registry=registry,
        provenance=EvalRunProvenance(
            tenant_id="tenant-a", agent=ref, model=ref, prompt=ref, profile=ref, code_sha="0" * 40, seed=0
        ),
    )

    # An executor failure is recorded as a failed case, so success covers the assertions above.
    assert run.scenario_successes() == {test_id: True for test_id in cases}


# No second scenario harness


def test_adas_holds_no_scenario_harness_dataset_format_or_templates() -> None:
    forbidden = ("Harness", "ScenarioRunner", "ScenarioGenerator", "ScenarioFactory", "Scenario", "Dataset")
    offenders = [
        f"{path.name}:{node.name}"
        for path in sorted(_ADAS.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig")))
        if isinstance(node, ast.ClassDef) and node.name.endswith(forbidden)
    ]
    assert offenders == []
    assert [path.name for path in _ADAS.rglob("*") if path.suffix in {".json", ".yaml", ".yml"}] == []
    scenario_design = (_ADAS / "scenario_design.py").read_text(encoding="utf-8-sig")
    assert "execute_eval_run" not in scenario_design
    assert "execution" not in {
        part
        for node in ast.walk(ast.parse(scenario_design))
        if isinstance(node, ast.ImportFrom) and node.module
        for part in node.module.split(".")
    }
