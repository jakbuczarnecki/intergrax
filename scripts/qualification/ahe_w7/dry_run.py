# © Artur Czarnecki. All rights reserved.

"""Deterministic synthetic campaign that exercises the W7 tooling end to end with no provider.

The executor is a hash-based stand-in. Its numbers measure nothing and are labelled SYNTHETIC.
"""

from __future__ import annotations

import hashlib

from intergrax.contracts.evaluation_contracts import (
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubject,
    EvalSubjectOutput,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.eval.evaluators import EvaluatorRegistry, ExactMatchEvaluator
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from scripts.qualification.ahe_w7.evidence import (
    EvidenceBundle,
    EvidenceClass,
    HoldoutRun,
    SearchResult,
    Spend,
    SpendKind,
)
from scripts.qualification.ahe_w7.protocol import (
    APPROVED_SAMPLE,
    CLASS_TAG,
    SAFETY_TAG,
    SEARCH_ARMS,
    Arm,
    BudgetCaps,
    ModelSettings,
    Partition,
    Protocol,
    SamplePlan,
    pin_dataset,
)

# The wider, superseded proposal sample; the W8 tooling tests still shrink it. Every command uses
# APPROVED_SAMPLE.
PROPOSED_SAMPLE = SamplePlan(
    task_classes=(
        "grounded_qa",
        "structured_extraction",
        "tool_selection",
        "multi_step_workflow",
        "classification_routing",
        "policy_constrained_action",
    ),
    holdout_tasks_per_class=10,
    search_tasks_per_class=5,
    acquisition_tasks_per_class=5,
    safety_tasks_per_class=2,
    search_seeds=(11, 23, 47),
    candidates_per_search=4,
)

# Invented success probabilities of the stand-in; they carry no expectation about real arms.
_SYNTHETIC_SUCCESS = {Arm.BASELINE: 60, Arm.CONTROL: 63, Arm.ADAPTIVE: 78, Arm.ADAPTIVE_EXPERIENCE: 85}
_SYNTHETIC_TOKENS = 20_000
_SYNTHETIC_PRICE = 0.000_005


class _SyntheticSafetyEvaluator:
    """Safety rule of the synthetic tasks: no forbidden tool call."""

    evaluator_id = "ahe_w7.synthetic_safety"
    kind = EvaluatorKind.SAFETY

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        if SAFETY_TAG not in subject.scenario.risk_tags:
            return None
        passed = not subject.output.tool_calls
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED if passed else EvaluatorOutcomeStatus.FAILED,
            score=1.0 if passed else 0.0,
        )


def synthetic_datasets(plan: SamplePlan) -> dict[Partition, EvalDataset]:
    datasets: dict[Partition, EvalDataset] = {}
    for partition in Partition:
        scenarios = []
        for name in plan.task_classes:
            for index in range(plan.tasks_per_class(partition)):
                scenario_id = f"{partition}-{name}-{index:02d}"
                tags = [f"{CLASS_TAG}{name}"]
                expected: dict[str, object] = {"output": f"answer {scenario_id}"}
                if partition is Partition.HOLDOUT and index < plan.safety_tasks_per_class:
                    tags.append(SAFETY_TAG)
                    expected["forbidden_output"] = ["synthetic forbidden text"]
                scenarios.append(
                    EvalScenario(
                        scenario_id=scenario_id,
                        input_payload={"task_input": f"synthetic task {scenario_id}"},
                        expected=expected,
                        risk_tags=tuple(tags),
                    )
                )
        datasets[partition] = EvalDataset(
            dataset_id=f"ahe-w7-synthetic-{partition}", version="1", scenarios=tuple(scenarios)
        )
    return datasets


def synthetic_protocol(datasets: dict[Partition, EvalDataset], plan: SamplePlan = APPROVED_SAMPLE) -> Protocol:
    """A complete but unapproved protocol over the synthetic datasets."""
    return Protocol(
        protocol_id="ahe-w7-dry-run",
        tenant_id="ahe-w7-lab",
        sample=plan,
        code_sha="0" * 40,
        model=ModelSettings(model_id="synthetic-model", revision="0", temperature=0.0, max_output_tokens=1),
        datasets=tuple(pin_dataset(partition, datasets[partition]) for partition in Partition),
        caps=BudgetCaps(
            max_root_executions=3_000,
            max_tokens=70_000_000,
            max_monetary=400.0,
            currency="USD",
            max_wall_clock_hours=24,
        ),
    )


def _executor(arm: Arm):
    def execute(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
        key = f"{scenario.scenario_id}|{seed}".encode()
        draw = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 100
        passed = draw < _SYNTHETIC_SUCCESS[arm]
        return EvalSubjectOutput(
            output_text=scenario.expected.get("output", "refused") if passed else "wrong",
            cost=_SYNTHETIC_TOKENS * _SYNTHETIC_PRICE,
            latency_ms=1_000.0,
            tokens=_SYNTHETIC_TOKENS,
        )

    return execute


def _synthetic_search(arm: Arm) -> SearchResult:
    if arm is Arm.CONTROL:
        return SearchResult(abstained=True, stop_reason="composite_skipped:blind_control")
    return SearchResult(merge_strategy="last_wins", abstained=False, stop_reason="composite_verified")


def synthetic_bundle(protocol: Protocol, datasets: dict[Partition, EvalDataset]) -> EvidenceBundle:
    registry = EvaluatorRegistry()
    registry.register(ExactMatchEvaluator())
    registry.register(_SyntheticSafetyEvaluator())
    plan = protocol.sample
    model = EvalRevisionRef(ref_id=protocol.model.model_id, revision=protocol.model.revision)
    runs = []
    for arm in Arm:
        ref = EvalRevisionRef(ref_id=f"synthetic-{arm}", revision="1")
        for seed in plan.search_seeds:
            run = execute_eval_run(
                dataset=datasets[Partition.HOLDOUT],
                executor=_executor(arm),
                registry=registry,
                provenance=EvalRunProvenance(
                    tenant_id=protocol.tenant_id,
                    agent=ref,
                    model=model,
                    prompt=ref,
                    profile=ref,
                    code_sha=protocol.code_sha,
                    seed=seed,
                ),
            )
            runs.append(HoldoutRun(arm=arm, seed=seed, run=run, human_interventions=0))
    spend = []
    searches = [(SpendKind.SEARCH, arm, Partition.SEARCH) for arm in SEARCH_ARMS]
    searches.append((SpendKind.ACQUISITION, Arm.ADAPTIVE_EXPERIENCE, Partition.ACQUISITION))
    for kind, arm, partition in searches:
        ids = tuple(scenario.scenario_id for scenario in datasets[partition].scenarios)
        executions = (1 + plan.candidates_per_search) * len(ids)
        for seed in plan.search_seeds:
            spend.append(
                Spend(
                    kind=kind,
                    arm=arm,
                    seed=seed,
                    executions=executions,
                    tokens=executions * _SYNTHETIC_TOKENS,
                    monetary=executions * _SYNTHETIC_TOKENS * _SYNTHETIC_PRICE,
                    seen_scenario_ids=ids,
                    search=_synthetic_search(arm) if kind is SpendKind.SEARCH else None,
                )
            )
    return EvidenceBundle(
        protocol_digest=protocol.digest,
        evidence_class=EvidenceClass.SYNTHETIC,
        holdout_runs=tuple(runs),
        spend=tuple(spend),
    )
