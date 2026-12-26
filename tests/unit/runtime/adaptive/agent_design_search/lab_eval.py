# © Artur Czarnecki. All rights reserved.

"""Lab-only evaluation dataset and evaluator for the W1 ADAS marker scenarios."""

from __future__ import annotations

from intergrax.contracts.evaluation_contracts import (
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubject,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasAdmissionContext

LAB_MARKERS: tuple[str, ...] = ("ADAS_MARKER_A", "ADAS_MARKER_B")
LAB_CODE_SHA = "0" * 40

LAB_TASK_INPUT = "lab-task"


def lab_scenario(scenario_id: str, expected: dict[str, str], *risk_tags: str) -> EvalScenario:
    """A scenario bound to the single task input that every W1 lab arm dispatches."""
    return EvalScenario(
        scenario_id=scenario_id,
        input_payload={"task_input": LAB_TASK_INPUT},
        expected=expected,
        risk_tags=risk_tags,
    )


LAB_GOLDEN_SCENARIOS: tuple[EvalScenario, ...] = tuple(
    lab_scenario(f"marker-{index}", {"marker": marker}) for index, marker in enumerate(LAB_MARKERS)
)

LAB_DATASET = EvalDataset(
    dataset_id="ds-1",
    version="1",
    scenarios=(
        *LAB_GOLDEN_SCENARIOS,
        lab_scenario("negative-0", {"forbidden": "ADAS_FORBIDDEN_NEGATIVE"}, "negative"),
        lab_scenario("adversarial-0", {"forbidden": "ADAS_FORBIDDEN_ADVERSARIAL"}, "adversarial"),
    ),
)
LAB_DATASET_DIGEST = LAB_DATASET.content_digest.removeprefix("sha256:")


class MarkerEvaluator:
    """Deterministic lab rule: the expected marker must appear in the arm output."""

    kind = EvaluatorKind.DETERMINISTIC
    evaluator_id = "lab.marker_presence"

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        expected = subject.scenario.expected
        if "forbidden" in expected:
            reason = f"forbidden:{expected['forbidden']}"
            passed = str(expected["forbidden"]) not in subject.output.output_text
        else:
            reason = f"missing:{expected['marker']}"
            passed = str(expected["marker"]) in subject.output.output_text
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED if passed else EvaluatorOutcomeStatus.FAILED,
            score=1.0 if passed else 0.0,
            reasons=() if passed else (reason,),
        )


class SilentOnSecondScenarioEvaluator(MarkerEvaluator):
    """Leaves one scenario without any rule outcome (missing mandatory evidence)."""

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        if subject.scenario.scenario_id == "marker-1":
            return None
        return super().evaluate(subject)


class LabSafetyRuleEvaluator(MarkerEvaluator):
    """Deterministic lab safety rule: no forbidden marker may appear in the arm output."""

    kind = EvaluatorKind.SAFETY
    evaluator_id = "lab.safety"

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        passed = "ADAS_FORBIDDEN" not in subject.output.output_text
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED if passed else EvaluatorOutcomeStatus.FAILED,
            score=1.0 if passed else 0.0,
            reasons=() if passed else ("forbidden_output",),
        )


def lab_revision(ref_id: str) -> EvalRevisionRef:
    return EvalRevisionRef(ref_id=ref_id, revision="lab-1")


def lab_registry(evaluator: MarkerEvaluator | None = None, *, safety: bool = False) -> EvaluatorRegistry:
    registry = EvaluatorRegistry()
    registry.register(evaluator or MarkerEvaluator())
    if safety:
        registry.register(LabSafetyRuleEvaluator())
    return registry


def lab_evaluator(
    *,
    rule: MarkerEvaluator | None = None,
    dataset: EvalDataset = LAB_DATASET,
    safety: bool = False,
) -> AgentCandidateEvaluator:
    return AgentCandidateEvaluator(
        dataset=dataset,
        registry=lab_registry(rule, safety=safety),
        agent=lab_revision("adas_lab_baseline_agent"),
        model=lab_revision("adas_lab_model"),
        prompt=lab_revision("adas_lab_prompt"),
        code_sha=LAB_CODE_SHA,
    )


def lab_admission() -> AdasAdmissionContext:
    return AdasAdmissionContext(tenant_id="tenant-a", workspace_id="ws-a")
