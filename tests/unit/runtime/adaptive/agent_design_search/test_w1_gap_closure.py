# © Artur Czarnecki. All rights reserved.

"""W1 gap witnesses: G-EV re-verifiable evidence, G-SC per-scenario execution, AUD-13 observed configuration."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.contracts.evaluation_contracts import EvalDataset, text_digest
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    SearchSelectionOutcome,
    compute_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
    AdasScenarioDispatch,
    AdasScenarioResult,
)
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer
from pydantic import ValidationError
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import LAB_DATASET, lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import FinalResponseLabRootPort
from tests.unit.runtime.adaptive.agent_design_search.test_w1_audit_witnesses import run_lab

pytestmark = pytest.mark.unit

_ADDED_BUNDLE_FIELDS = ("objective", "baseline_scenario_outputs", "candidate_scenario_outputs", "selection_policy")

DISTINCT_DATASET = EvalDataset(
    dataset_id=LAB_DATASET.dataset_id,
    version="distinct-inputs",
    scenarios=tuple(
        scenario.model_copy(update={"input_payload": {"task_input": f"lab-task {scenario.scenario_id}"}})
        for scenario in LAB_DATASET.scenarios
    ),
)


class ScenarioLabRootPort(FinalResponseLabRootPort):
    """One execution identity per arm; each scenario input is composed inside it."""

    dispatches_scenarios = True

    def __init__(self, *, drop_last: bool = False) -> None:
        super().__init__()
        self._drop_last = drop_last
        self.requests: list[AdasRootExecutionRequest] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        self.requests.append(request)
        execution_id = mint_execution_id()
        self.execution_ids.append(execution_id)
        composer = FinalResponseComposer(merge_strategy=request.merge_strategy)
        outputs = tuple(
            AdasScenarioResult(
                scenario_id=item.scenario_id,
                final_response=composer.compose_summary(
                    [
                        AgentExecutionResult(
                            agent_id=agent_id,
                            run_id="run_0123456789abcdef0123456789abcdef",
                            status=AgentExecutionStatus.COMPLETED,
                            summary=f"{marker} for {item.task_input}",
                        )
                        for agent_id, marker in (("a", "ADAS_MARKER_A"), ("b", "ADAS_MARKER_B"))
                    ]
                ),
            )
            for item in request.scenario_inputs
        )
        return AdasRootExecutionOutcome(
            execution_id=execution_id,
            final_response="",
            effective_merge_strategy=request.merge_strategy,
            tokens_consumed=10.0,
            monetary_consumed=0.01,
            succeeded=True,
            scenario_outputs=outputs[:-1] if self._drop_last else outputs,
        )


async def _sealed_bundle() -> AgentCandidateEvidenceBundle:
    result, _, archive = await run_lab()
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    return archive.sealed[0]


@pytest.mark.asyncio
async def test_gev_objective_and_outputs_are_reverifiable_from_the_bundle_alone() -> None:
    bundle = await _sealed_bundle()
    restored = AgentCandidateEvidenceBundle.model_validate_json(bundle.model_dump_json())
    assert restored.objective is not None
    assert (
        restored.objective_digest
        == hashlib.sha256(canonical_json_bytes(restored.objective.model_dump(mode="json"))).hexdigest()
    )
    for outputs, run in (
        (restored.baseline_scenario_outputs, restored.baseline_eval_run),
        (restored.candidate_scenario_outputs, restored.candidate_eval_run),
    ):
        assert outputs is not None and run is not None
        assert {item.scenario_id: text_digest(item.output_text) for item in outputs} == {
            item.scenario_id: item.output_digest for item in run.telemetry
        }
    assert compute_evidence_bundle_digest(restored) == bundle.bundle_digest


def _tamper_objective(payload: dict[str, Any]) -> None:
    payload["objective"]["min_utility_delta"] = 0.5


def _tamper_baseline_output(payload: dict[str, Any]) -> None:
    payload["baseline_scenario_outputs"][0]["output_text"] = "rewritten"


def _tamper_candidate_output(payload: dict[str, Any]) -> None:
    payload["candidate_scenario_outputs"].pop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (_tamper_objective, "objective does not match objective_digest"),
        (_tamper_baseline_output, "do not match the eval run output digests"),
        (_tamper_candidate_output, "do not match the eval run output digests"),
    ],
)
async def test_gev_tampered_evidence_is_rejected(tamper, message: str) -> None:
    payload = (await _sealed_bundle()).model_dump(mode="json")
    tamper(payload)
    with pytest.raises(ValidationError, match=message):
        AgentCandidateEvidenceBundle.model_validate(payload)


@pytest.mark.asyncio
async def test_gev_bundle_written_without_the_added_fields_stays_readable_with_the_same_digest() -> None:
    payload = (await _sealed_bundle()).model_dump(mode="json")
    for key in (*_ADDED_BUNDLE_FIELDS, "bundle_digest"):
        payload.pop(key)
    # The digest formula as it was before the fields existed: the whole payload without bundle_digest.
    stored_digest = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    legacy = AgentCandidateEvidenceBundle.model_validate({**payload, "bundle_digest": stored_digest})
    assert legacy.objective is None
    assert compute_evidence_bundle_digest(legacy) == stored_digest


@pytest.mark.asyncio
async def test_gsc_each_scenario_input_runs_inside_one_root_per_arm() -> None:
    port = ScenarioLabRootPort()
    result, _, archive = await run_lab(
        port=port, evaluator=lab_evaluator(dataset=DISTINCT_DATASET), dataset=DISTINCT_DATASET
    )
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    expected = tuple(
        AdasScenarioDispatch(scenario_id=item.scenario_id, task_input=item.input_payload["task_input"])
        for item in DISTINCT_DATASET.scenarios
    )
    assert [item.scenario_inputs for item in port.requests] == [expected, expected]
    assert result.resource_accounting.root_executions_consumed == 2
    outputs = archive.sealed[0].candidate_scenario_outputs
    assert outputs is not None
    for item in outputs:
        assert f"lab-task {item.scenario_id}" in item.output_text


@pytest.mark.asyncio
async def test_gsc_port_without_scenario_support_dispatches_nothing() -> None:
    result, port, archive = await run_lab(evaluator=lab_evaluator(dataset=DISTINCT_DATASET), dataset=DISTINCT_DATASET)
    assert result.stop_reason is not None and "[eval_scenario_input_unbound]" in result.stop_reason
    assert port.execution_ids == []
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_gsc_missing_scenario_output_fails_the_arm_and_blocks_the_candidate() -> None:
    port = ScenarioLabRootPort(drop_last=True)
    result, _, archive = await run_lab(
        port=port, evaluator=lab_evaluator(dataset=DISTINCT_DATASET), dataset=DISTINCT_DATASET
    )
    assert result.status == "failed"
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert [item.label for item in port.requests] == ["baseline"]
    assert archive.sealed == []


@pytest.mark.asyncio
async def test_aud13_mismatch_keeps_the_observed_strategy() -> None:
    outcome = await AdasExperimentBridge(FinalResponseLabRootPort(force_mismatch=True)).run_configuration_arm(
        AdasRootExecutionRequest(
            tenant_id="tenant-a",
            workspace_id="ws-a",
            task_input="lab-task",
            merge_strategy=MergeStrategy.LAST_WINS,
            search_run_id="search-1",
            objective_id="objective-1",
            label="baseline",
            admitted_run_budget=RunBudget(max_total_tokens=100),
        )
    )
    assert outcome.succeeded is False
    assert outcome.effective_merge_strategy is MergeStrategy.CONCAT
