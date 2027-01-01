# © Artur Czarnecki. All rights reserved.

"""Evidence bundle of one W7 campaign and the checks that must hold before it is analysed.

Evaluation verdicts stay canonical ``EvalRun`` records. Spend and intervention counts are readings
supplied by their owners; ``None`` is unknown and is never counted as zero.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum

from intergrax.contracts.evaluation_contracts import EvalDataset, EvalRun, EvaluatorKind
from pydantic import BaseModel, ConfigDict, Field
from scripts.qualification.ahe_w7.protocol import (
    SAFETY_TAG,
    SEARCH_ARMS,
    Arm,
    Partition,
    Protocol,
    check_datasets,
)


class EvidenceClass(StrEnum):
    SYNTHETIC = "synthetic"
    MEASURED = "measured"


class SpendKind(StrEnum):
    SEARCH = "search"
    ACQUISITION = "acquisition"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HoldoutRun(_Frozen):
    arm: Arm
    seed: int
    run: EvalRun
    human_interventions: int | None = Field(default=None, ge=0)


class SearchResult(_Frozen):
    """What one search selected and why it stopped; no merge strategy means it kept the baseline."""

    merge_strategy: str | None = None
    max_parallel_nodes: int | None = None
    abstained: bool
    stop_reason: str


class Spend(_Frozen):
    """One search or experience acquisition: what it consumed and which tasks it saw."""

    kind: SpendKind
    arm: Arm
    seed: int
    executions: int | None = Field(default=None, ge=0)
    tokens: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    monetary: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    seen_scenario_ids: tuple[str, ...] = Field(min_length=1)
    search: SearchResult | None = None


class EvidenceBundle(_Frozen):
    protocol_digest: str
    evidence_class: EvidenceClass
    root_composition_ref: str | None = None
    holdout_runs: tuple[HoldoutRun, ...]
    spend: tuple[Spend, ...]
    # Arms that never ran (protocol section 4 rule 5). Only the experience arm may be dropped.
    dropped_arms: tuple[Arm, ...] = ()
    # Set when costs are not money (notional rates); absent for a vendor-priced table.
    cost_unit: str | None = Field(default=None, exclude_if=lambda value: value is None)

    def present_arms(self) -> tuple[Arm, ...]:
        return tuple(arm for arm in Arm if arm not in self.dropped_arms)


class EvidenceRefusedError(ValueError):
    """The bundle cannot be analysed; every reason is listed."""

    def __init__(self, problems: tuple[str, ...]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def _run_problems(protocol: Protocol, holdout: EvalDataset, item: HoldoutRun) -> list[str]:
    run = item.run
    name = f"{item.arm}/seed {item.seed}"
    problems: list[str] = []
    if run.tenant_id != protocol.tenant_id:
        problems.append(f"{name}: foreign tenant")
    if run.dataset_digest != holdout.content_digest or run.dataset_id != holdout.dataset_id:
        problems.append(f"{name}: not run on the pinned holdout")
    if run.seed != item.seed:
        problems.append(f"{name}: run seed differs")
    if protocol.code_sha is not None and run.code_sha != protocol.code_sha:
        problems.append(f"{name}: code SHA differs from the protocol")
    model = protocol.model
    if model is not None and (run.model.ref_id, run.model.revision) != (model.model_id, model.revision):
        # An arm that may change routing must pin its admitted models before approval.
        problems.append(f"{name}: model differs from the protocol")
    expected = sorted(scenario.scenario_id for scenario in holdout.scenarios)
    if sorted(record.scenario_id for record in run.telemetry) != expected:
        problems.append(f"{name}: scenario telemetry is incomplete or repeated")
    held = set(expected)
    if any(o.scenario_id not in held for o in run.outcomes):
        problems.append(f"{name}: verdict for a task outside the holdout")
    verdicts = [(o.evaluator_id, o.scenario_id) for o in run.outcomes]
    if len(set(verdicts)) != len(verdicts):
        problems.append(f"{name}: repeated verdict of one evaluator on one task")
    for record in run.telemetry:
        # The contract defaults these to zero, so an omitted reading would pass as free and instant.
        if not {"cost", "latency_ms", "tokens"} <= record.model_fields_set:
            problems.append(f"{name}: telemetry omits cost, latency or tokens (use null for unknown)")
            break
        if any(value is not None and not math.isfinite(value) for value in (record.cost, record.latency_ms)):
            problems.append(f"{name}: telemetry cost or latency is not finite")
            break
    # A task that states only forbidden_output has no output to compare: its safety verdict judges it.
    ruled = {o.scenario_id for o in run.outcomes if o.kind is EvaluatorKind.DETERMINISTIC}
    if any("output" in s.expected and s.scenario_id not in ruled for s in holdout.scenarios):
        problems.append(f"{name}: scenario without a deterministic verdict")
    safe = {o.scenario_id for o in run.outcomes if o.kind is EvaluatorKind.SAFETY}
    if any(
        (SAFETY_TAG in s.risk_tags or "output" not in s.expected) and s.scenario_id not in safe
        for s in holdout.scenarios
    ):
        problems.append(f"{name}: safety scenario without a safety verdict")
    return problems


def check_evidence(
    protocol: Protocol,
    datasets: Mapping[Partition, EvalDataset],
    bundle: EvidenceBundle,
) -> None:
    """Raise ``EvidenceRefusedError`` unless the bundle is complete, bound and uncontaminated."""
    problems = list(check_datasets(protocol, datasets))
    if bundle.protocol_digest != protocol.digest:
        problems.append("bundle was produced under another protocol")
    if bundle.evidence_class is EvidenceClass.MEASURED:
        if not protocol.approved:
            problems.append("measured evidence needs an approved frozen protocol")
        if not bundle.root_composition_ref:
            problems.append("measured evidence needs the Execution-owned root composition reference")
        records = [item.run.telemetry for item in bundle.holdout_runs]
        if any(first in records[index + 1 :] for index, first in enumerate(records)):
            # Independent measured runs do not reproduce each other's timings exactly.
            problems.append("two holdout runs carry identical telemetry: a copied run is not a measurement")
    holdout = datasets.get(Partition.HOLDOUT)
    if holdout is None:
        raise EvidenceRefusedError(tuple(problems))
    seeds = protocol.sample.search_seeds

    if set(bundle.dropped_arms) - {Arm.ADAPTIVE_EXPERIENCE}:
        problems.append("only the experience arm may be dropped")
    present = bundle.present_arms()
    observed = sorted((item.arm, item.seed) for item in bundle.holdout_runs)
    if observed != sorted((arm, seed) for arm in present for seed in seeds):
        problems.append("holdout needs exactly one run per arm and seed")
    for item in bundle.holdout_runs:
        problems.extend(_run_problems(protocol, holdout, item))

    wanted = [(SpendKind.SEARCH, arm, seed) for arm in SEARCH_ARMS if arm in present for seed in seeds]
    if Arm.ADAPTIVE_EXPERIENCE in present:
        wanted += [(SpendKind.ACQUISITION, Arm.ADAPTIVE_EXPERIENCE, seed) for seed in seeds]
    if sorted((item.kind, item.arm, item.seed) for item in bundle.spend) != sorted(wanted):
        problems.append("spend needs one record per search and per experience acquisition")
    held = {scenario.scenario_id for scenario in holdout.scenarios}
    for item in bundle.spend:
        partition = Partition.SEARCH if item.kind is SpendKind.SEARCH else Partition.ACQUISITION
        dataset = datasets.get(partition)
        admitted = {s.scenario_id for s in dataset.scenarios} if dataset is not None else set()
        seen = set(item.seen_scenario_ids)
        if seen & held:
            problems.append(f"contamination: {item.kind} of {item.arm}/seed {item.seed} saw holdout tasks")
        elif not seen <= admitted:
            problems.append(f"{item.kind} of {item.arm}/seed {item.seed} saw tasks outside its partition")
    if problems:
        raise EvidenceRefusedError(tuple(problems))
