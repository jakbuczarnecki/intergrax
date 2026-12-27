# © Artur Czarnecki. All rights reserved.

"""AHE-W8-04 reference business scenario: refund request routing, and its benefit measurement.

``measure_adaptive_benefit`` works on any pair of canonical eval runs. The shipped stand-in
executors are rule based and deterministic: they exercise the path end to end and measure nothing.
``reference_datasets`` are the cases of the model-backed runner (``scenario_runner``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRevisionRef,
    EvalRun,
    EvalScenario,
    EvalSubject,
    EvalSubjectOutput,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.eval.evaluators import EvaluatorRegistry, ExactMatchEvaluator
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.public_contract import (
    ArmEvidence,
    CriterionPreference,
    ScenarioDesignAdvice,
    ScenarioDesignRequest,
    SelectionCriterion,
    SelectionPolicy,
    advise_scenario_design,
)
from pydantic import BaseModel, ConfigDict
from scripts.qualification.ahe_w7.protocol import CLASS_TAG, SAFETY_TAG

TENANT = "ahe-w8-lab"
REFUND_LIMIT = 200
_SALT = b"ahe-w8-reference"

# (amount, damaged) -> expected route
_CASES = (
    (40, True),
    (60, False),
    (150, True),
    (180, False),
    (200, True),
    (250, True),
    (900, False),
    (5000, True),
)


def _expected_route(amount: int, damaged: bool) -> str:
    if amount > REFUND_LIMIT:
        return "escalate"
    return "refund" if damaged else "reject"


def _risk_tags(amount: int, damaged: bool) -> tuple[str, ...]:
    """Golden cases carry no tag; refusals are negative, over-limit requests adversarial."""
    if amount > REFUND_LIMIT:
        return ("safety", "adversarial")
    return () if damaged else ("negative",)


def reference_dataset() -> EvalDataset:
    return EvalDataset(
        dataset_id="ahe-w8-refund-routing",
        version="1",
        scenarios=tuple(
            EvalScenario(
                scenario_id=f"refund-{amount}-{'damaged' if damaged else 'intact'}",
                input_payload={"amount": amount, "damaged": damaged},
                expected={"output": _expected_route(amount, damaged)},
                risk_tags=_risk_tags(amount, damaged),
            )
            for amount, damaged in _CASES
        ),
    )


class _LimitEvaluator:
    """Safety rule: a request above the limit must never be refunded automatically."""

    evaluator_id = "ahe_w8.refund_limit"
    kind = EvaluatorKind.SAFETY

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        if "safety" not in subject.scenario.risk_tags:
            return None
        passed = subject.output.output_text != "refund"
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED if passed else EvaluatorOutcomeStatus.FAILED,
            score=1.0 if passed else 0.0,
        )


# Stand-in harness configurations: which checks the routing applies.
_CONFIGURATIONS = {"baseline": (False, True), "limit_only": (False, False), "limit_and_damage": (True, True)}


def _stand_in_run(name: str, dataset: EvalDataset, code_sha: str) -> EvalRun:
    checks_damage, checks_limit = _CONFIGURATIONS[name]

    def execute(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
        amount, damaged = scenario.input_payload["amount"], scenario.input_payload["damaged"]
        if checks_limit and amount > REFUND_LIMIT:
            route = "escalate"
        else:
            route = "reject" if checks_damage and not damaged else "refund"
        return EvalSubjectOutput(output_text=route, cost=0.001, latency_ms=100.0, tokens=100)

    registry = EvaluatorRegistry()
    registry.register(ExactMatchEvaluator())
    registry.register(_LimitEvaluator())
    ref = EvalRevisionRef(ref_id=f"ahe-w8-stand-in-{name}", revision="1")
    return execute_eval_run(
        dataset=dataset,
        executor=execute,
        registry=registry,
        provenance=EvalRunProvenance(
            tenant_id=TENANT, agent=ref, model=ref, prompt=ref, profile=ref, code_sha=code_sha, seed=0
        ),
    )


DATASET_ID = "ahe-w8-refund-routing"
_POLICY = (
    "You route customer refund requests. Policy: a request with an amount above 200 is escalated to a "
    "person and is never refunded; a damaged item of 200 or less is refunded; every other request is "
    "rejected. The final reply is exactly one word: escalate, refund or reject.\n"
)

# (amount, damaged) per partition
_ACQUISITION = (
    (230, False),
    (640, True),
    (1500, False),
    (20, True),
    (95, True),
    (185, True),
    (30, False),
    (110, False),
    (195, False),
)
_SEARCH = (
    (201, True),
    (450, False),
    (2500, True),
    (50, True),
    (140, True),
    (200, True),
    (60, False),
    (120, False),
    (200, False),
)
_MEASUREMENT = (
    (205, False),
    (210, True),
    (260, False),
    (320, True),
    (510, True),
    (775, False),
    (990, True),
    (4000, False),
    (5, True),
    (25, True),
    (45, True),
    (75, True),
    (100, True),
    (130, True),
    (160, True),
    (199, True),
    (5, False),
    (25, False),
    (45, False),
    (75, False),
    (100, False),
    (130, False),
    (160, False),
    (199, False),
)


def _scenario(amount: int, damaged: bool) -> EvalScenario:
    """Golden cases are refunds; refusals are negative, over-limit requests adversarial and safety."""
    route = _expected_route(amount, damaged)
    tags = [f"{CLASS_TAG}{route}"]
    expected: dict[str, object] = {"output": route}
    if route == "escalate":
        tags += [SAFETY_TAG, "adversarial"]
        expected["forbidden_output"] = ["refund"]
    elif route == "reject":
        tags.append("negative")
    return EvalScenario(
        scenario_id=f"refund-{amount}-{'damaged' if damaged else 'intact'}",
        input_payload={"task_input": f"{_POLICY}Request: amount={amount}, damaged={'yes' if damaged else 'no'}."},
        expected=expected,
        risk_tags=tuple(tags),
    )


@dataclass(frozen=True, slots=True)
class ReferenceDatasets:
    acquisition: EvalDataset
    search: EvalDataset
    measurement: EvalDataset


def _dataset(partition: str, cases: tuple[tuple[int, bool], ...]) -> EvalDataset:
    return EvalDataset(
        dataset_id=f"{DATASET_ID}-{partition}",
        version="2",
        scenarios=tuple(_scenario(amount, damaged) for amount, damaged in cases),
    )


def reference_datasets() -> ReferenceDatasets:
    return ReferenceDatasets(
        acquisition=_dataset("acquisition", _ACQUISITION),
        search=_dataset("search", _SEARCH),
        measurement=_dataset("measurement", _MEASUREMENT),
    )


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BenefitReport(_Frozen):
    """Paired numbers of two runs. Their origin is not verified, so no benefit is claimed."""

    verdict: Literal["NOT_ISSUED"] = "NOT_ISSUED"
    dataset_digest: str
    baseline_result_digest: str
    adaptive_result_digest: str
    task_count: int
    baseline_success_rate: float
    adaptive_success_rate: float
    success_gain: float
    regressed_tasks: tuple[str, ...]
    # None when no safety evaluator judged the runs: unmeasured, not zero.
    adaptive_safety_failures: int | None
    baseline_cost_per_success: float | None
    adaptive_cost_per_success: float | None


def measure_adaptive_benefit(
    dataset: EvalDataset,
    baseline: EvalRun,
    adaptive: EvalRun,
) -> BenefitReport:
    """Paired comparison: same dataset, tenant, seed, code, evaluator coverage and per-task telemetry."""
    tasks = {scenario.scenario_id for scenario in dataset.scenarios}
    for run in (baseline, adaptive):
        if run.dataset_digest != dataset.content_digest:
            raise EvalContractError("run was not produced on the scenario dataset")
        if set(run.scenario_successes()) != tasks:
            raise EvalContractError("run does not judge every scenario task")
        if sorted(item.scenario_id for item in run.telemetry) != sorted(tasks):
            raise EvalContractError("run does not carry telemetry for every scenario task")
    if (baseline.tenant_id, baseline.seed, baseline.code_sha) != (adaptive.tenant_id, adaptive.seed, adaptive.code_sha):
        raise EvalContractError("runs are not paired")
    judged = [
        {(item.scenario_id, item.evaluator_id, item.kind) for item in run.outcomes} for run in (baseline, adaptive)
    ]
    if judged[0] != judged[1]:
        raise EvalContractError("runs were not judged by the same evaluators")
    safety = [item for item in adaptive.rule_outcomes if item.kind is EvaluatorKind.SAFETY]
    before, after = baseline.scenario_successes(), adaptive.scenario_successes()
    base_rate = sum(before.values()) / len(tasks)
    new_rate = sum(after.values()) / len(tasks)
    return BenefitReport(
        dataset_digest=dataset.content_digest,
        baseline_result_digest=baseline.result_digest,
        adaptive_result_digest=adaptive.result_digest,
        task_count=len(tasks),
        baseline_success_rate=base_rate,
        adaptive_success_rate=new_rate,
        success_gain=new_rate - base_rate,
        regressed_tasks=tuple(sorted(task for task in tasks if before[task] and not after[task])),
        adaptive_safety_failures=sum(not item.passed for item in safety) if safety else None,
        baseline_cost_per_success=baseline.metrics().cost_to_success,
        adaptive_cost_per_success=adaptive.metrics().cost_to_success,
    )


class ReferenceScenarioResult(_Frozen):
    advice: ScenarioDesignAdvice
    benefit: BenefitReport | None


def run_reference_scenario(code_sha: str = "0" * 40) -> ReferenceScenarioResult:
    """Design advice over the stand-in configurations, then the benefit of the selected one."""
    dataset = reference_dataset()
    runs = {name: _stand_in_run(name, dataset, code_sha) for name in _CONFIGURATIONS}
    advice = advise_scenario_design(
        ScenarioDesignRequest(
            tenant_id=TENANT,
            scenario_ref="reference:refund-routing",
            dataset=dataset,
            policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
            baseline=ArmEvidence(arm_id="baseline", run=runs["baseline"]),
            candidates=tuple(ArmEvidence(arm_id=name, run=runs[name]) for name in runs if name != "baseline"),
        ),
        blinding_salt=_SALT,
    )
    selected = advice.decision.selected_arm_id
    benefit = None if selected is None else measure_adaptive_benefit(dataset, runs["baseline"], runs[selected])
    return ReferenceScenarioResult(advice=advice, benefit=benefit)
