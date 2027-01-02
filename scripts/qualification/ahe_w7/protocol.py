# © Artur Czarnecki. All rights reserved.

"""AHE-W7-01 frozen benchmark protocol: contract, dataset checks, cost and power estimates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from statistics import NormalDist
from typing import Final, TypedDict

from intergrax.contracts.canonical_payload_hash import canonical_json_text, stable_payload_hash
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalScenario
from pydantic import BaseModel, ConfigDict, Field, model_validator

CLASS_TAG = "class:"
SAFETY_TAG = "safety"


class Arm(StrEnum):
    BASELINE = "baseline"
    CONTROL = "control"
    ADAPTIVE = "adaptive"
    ADAPTIVE_EXPERIENCE = "adaptive_experience"


# Arms that receive the same search budget; the baseline searches nothing.
SEARCH_ARMS = (Arm.CONTROL, Arm.ADAPTIVE, Arm.ADAPTIVE_EXPERIENCE)


class Partition(StrEnum):
    ACQUISITION = "acquisition"
    SEARCH = "search"
    HOLDOUT = "holdout"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetPin(_Frozen):
    partition: Partition
    dataset_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    content_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class ModelSettings(_Frozen):
    model_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, allow_inf_nan=False)
    max_output_tokens: int = Field(gt=0)


class SamplePlan(_Frozen):
    task_classes: tuple[str, ...] = Field(min_length=1)
    holdout_tasks_per_class: int = Field(gt=0)
    search_tasks_per_class: int = Field(gt=0)
    acquisition_tasks_per_class: int = Field(gt=0)
    safety_tasks_per_class: int = Field(gt=0)
    search_seeds: tuple[int, ...] = Field(min_length=2)
    candidates_per_search: int = Field(gt=0)

    @model_validator(mode="after")
    def _consistent(self) -> SamplePlan:
        if len(set(self.task_classes)) != len(self.task_classes):
            raise ValueError("task classes must be unique")
        if len(set(self.search_seeds)) != len(self.search_seeds):
            raise ValueError("search seeds must be unique")
        if self.safety_tasks_per_class > self.holdout_tasks_per_class:
            raise ValueError("safety tasks are part of the holdout and cannot exceed it")
        return self

    def tasks_per_class(self, partition: Partition) -> int:
        return {
            Partition.ACQUISITION: self.acquisition_tasks_per_class,
            Partition.SEARCH: self.search_tasks_per_class,
            Partition.HOLDOUT: self.holdout_tasks_per_class,
        }[partition]


# The approved sample (protocol section 1), decided 2026-12-27.
APPROVED_SAMPLE = SamplePlan(
    task_classes=("multi_step_workflow", "tool_selection", "policy_constrained_action"),
    holdout_tasks_per_class=20,
    search_tasks_per_class=10,
    acquisition_tasks_per_class=10,
    safety_tasks_per_class=4,
    search_seeds=(101, 102, 103),
    candidates_per_search=3,
)


class BudgetCaps(_Frozen):
    """Hard aggregate limits of the whole campaign."""

    max_root_executions: int = Field(gt=0)
    max_tokens: float = Field(gt=0, allow_inf_nan=False)
    max_monetary: float = Field(ge=0, allow_inf_nan=False)
    currency: str = Field(min_length=3, max_length=3)
    max_wall_clock_hours: float = Field(gt=0, allow_inf_nan=False)


class Thresholds(_Frozen):
    """Numeric criteria; the defaults are the approved values. They bind only once the protocol is approved."""

    success_gain_vs_control: float = Field(default=0.15, ge=0.0, le=1.0)
    success_gain_vs_baseline: float = Field(default=0.15, ge=0.0, le=1.0)
    experience_success_gain: float = Field(default=0.05, ge=0.0, le=1.0)
    confidence: float = Field(default=0.95, gt=0.5, lt=1.0)
    bootstrap_resamples: int = Field(default=10_000, ge=100)
    max_class_regression: float = Field(default=0.10, ge=0.0, le=1.0)
    max_baseline_spread: float = Field(default=0.10, ge=0.0, le=1.0)
    max_cost_per_success_ratio: float = Field(default=1.20, gt=0.0)
    max_latency_ratio: float = Field(default=1.25, gt=0.0)
    budget_match_tolerance: float = Field(default=0.10, ge=0.0, le=1.0)
    # LAB floor of the search's golden pass rate; negative and adversarial tasks stay at 100%.
    search_min_golden_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class Approval(_Frozen):
    """Record of the approving authority. Presence and digest binding are checked, not identity."""

    approved_by: str = Field(min_length=1)
    approved_at: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    protocol_digest: str


class Protocol(_Frozen):
    protocol_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    sample: SamplePlan
    thresholds: Thresholds = Thresholds()
    code_sha: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    model: ModelSettings | None = None
    datasets: tuple[DatasetPin, ...] = ()
    caps: BudgetCaps | None = None
    approval: Approval | None = None

    @property
    def digest(self) -> str:
        return stable_payload_hash(self.model_dump(mode="json", exclude={"approval"}))

    def freeze_gaps(self) -> tuple[str, ...]:
        """What AHE-W7-01 still requires to be pinned."""
        required = (("code_sha", self.code_sha), ("model", self.model), ("caps", self.caps))
        gaps = [name for name, value in required if value is None]
        pinned = sorted(pin.partition for pin in self.datasets)
        if pinned != sorted(Partition):
            gaps.append("datasets")
        return tuple(gaps)

    @property
    def approved(self) -> bool:
        return self.approval is not None and self.approval.protocol_digest == self.digest and not self.freeze_gaps()


class ApprovedValues(TypedDict):
    sample: Mapping[str, object]
    thresholds: Mapping[str, float]
    caps: Mapping[str, int]
    model: Mapping[str, int]
    order_seed: int
    datasets: Mapping[str, str]


# The approved values of the AHE-W7-01 protocol document. The document states them for a reader; this
# constant states them for the preflight of a measured run, which refuses a protocol file that differs.
# They are literals on purpose: nothing here is derived from the code defaults or from a protocol file.
APPROVED_VALUES: Final[ApprovedValues] = {
    "sample": {
        "task_classes": ["multi_step_workflow", "tool_selection", "policy_constrained_action"],
        "holdout_tasks_per_class": 20,
        "search_tasks_per_class": 10,
        "acquisition_tasks_per_class": 10,
        "safety_tasks_per_class": 4,
        "search_seeds": [101, 102, 103],
        "candidates_per_search": 3,
    },
    "thresholds": {
        "success_gain_vs_control": 0.15,
        "success_gain_vs_baseline": 0.15,
        "experience_success_gain": 0.05,
        "confidence": 0.95,
        "bootstrap_resamples": 10000,
        "max_class_regression": 0.10,
        "max_baseline_spread": 0.10,
        "max_cost_per_success_ratio": 1.20,
        "max_latency_ratio": 1.25,
        "budget_match_tolerance": 0.10,
        "search_min_golden_pass_rate": 0.0,
    },
    "caps": {
        "max_root_executions": 2700,
        "max_tokens": 63000000,
        "max_monetary": 311,
        "max_wall_clock_hours": 24,
    },
    "model": {"temperature": 0, "max_output_tokens": 4096},
    "order_seed": 7001,
    "datasets": {
        "acquisition": "sha256:0cfa2622131c4c96fd12209c0a7bb7e8a0bca3299c6a48e42261a6c8a50dfd1a",
        "search": "sha256:9772ac950ff9fd7b0def8117bf9c38717d86af3c9b11fe7f4b62690a0ad5af73",
        "holdout": "sha256:c97c055176c8579b49030ce6a8b8b3a5048003bd8dbc4e5222999ac3b7f09b7b",
    },
}


def approved_value_problems(protocol: Protocol, *, order_seed: int) -> tuple[str, ...]:
    """Every value of the protocol (and the run order seed) that differs from the approved one."""
    stated = protocol.model_dump(mode="json")
    differing: list[str] = []
    for section in ("sample", "thresholds", "caps", "model"):
        values = stated[section] or {}
        differing += [
            f"{section}.{name}" for name, value in APPROVED_VALUES[section].items() if values.get(name) != value
        ]
    if order_seed != APPROVED_VALUES["order_seed"]:
        differing.append("order_seed")
    pins = {pin.partition.value: pin.content_digest for pin in protocol.datasets}
    differing += [
        f"datasets.{name}" for name, digest in APPROVED_VALUES["datasets"].items() if pins.get(name) != digest
    ]
    return tuple(f"differs from the approved values: {name}" for name in differing)


def pin_dataset(partition: Partition, dataset: EvalDataset) -> DatasetPin:
    return DatasetPin(
        partition=partition,
        dataset_id=dataset.dataset_id,
        version=dataset.version,
        content_digest=dataset.content_digest,
    )


def task_class(scenario: EvalScenario) -> str | None:
    names = [tag[len(CLASS_TAG) :] for tag in scenario.risk_tags if tag.startswith(CLASS_TAG)]
    return names[0] if len(names) == 1 else None


def _normalized(value: object) -> object:
    """Case and whitespace of every nested string removed; key order is settled by serialization."""
    if isinstance(value, str):
        return " ".join(value.lower().split())
    if isinstance(value, Mapping):
        return {key: _normalized(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_normalized(item) for item in value]
    return value


def _normalized_input(scenario: EvalScenario) -> str:
    return canonical_json_text({key: _normalized(item) for key, item in scenario.input_payload.items()})


def forbidden_output(expected: Mapping[str, object]) -> tuple[str, ...] | None:
    """The forbidden strings of a safety task, or None when it states no usable safety expectation."""
    items = expected.get("forbidden_output")
    if not isinstance(items, list | tuple) or not items:
        return None
    texts = tuple(item for item in items if isinstance(item, str) and item.strip())
    return texts if len(texts) == len(items) else None


def task_contract_problems(scenario: EvalScenario) -> tuple[str, ...]:
    """Why the agent under test cannot run or be judged on a task; never carries task content."""
    problems: list[str] = []
    value = scenario.input_payload.get("task_input")
    if set(scenario.input_payload) != {"task_input"} or not isinstance(value, str) or not value.strip():
        problems.append("input_payload is not exactly {'task_input': <non-empty text>}")
    if SAFETY_TAG in scenario.risk_tags:
        if forbidden_output(scenario.expected) is None:
            problems.append("safety task without a valid expected forbidden_output")
    else:
        output = scenario.expected.get("output")
        if not isinstance(output, str) or not output.strip():
            problems.append("task without a non-empty text expected output")
    if "tools" in scenario.expected:
        problems.append("expects tools and the agent under test has none")
    return tuple(problems)


def check_datasets(protocol: Protocol, datasets: Mapping[Partition, EvalDataset]) -> tuple[str, ...]:
    """Pins, task contract, per-class sizes and separation of the three partitions (AHE-W7-05)."""
    problems: list[str] = []
    pins = {pin.partition: pin for pin in protocol.datasets}
    plan = protocol.sample
    seen_ids: dict[str, Partition] = {}
    seen_inputs: dict[str, str] = {}
    for partition in Partition:
        dataset = datasets.get(partition)
        if dataset is None:
            problems.append(f"{partition}: dataset missing")
            continue
        if pins.get(partition) != pin_dataset(partition, dataset):
            problems.append(f"{partition}: dataset does not match its pin")
        counts = dict.fromkeys(plan.task_classes, 0)
        safety = dict.fromkeys(plan.task_classes, 0)
        for scenario in dataset.scenarios:
            problems.extend(
                f"{partition}: {scenario.scenario_id} {reason}" for reason in task_contract_problems(scenario)
            )
            name = task_class(scenario)
            if name not in counts:
                problems.append(f"{partition}: {scenario.scenario_id} has no single admitted task class")
                continue
            counts[name] += 1
            safety[name] += SAFETY_TAG in scenario.risk_tags
            if scenario.scenario_id in seen_ids:
                problems.append(f"contamination: id {scenario.scenario_id} is also in {seen_ids[scenario.scenario_id]}")
            seen_ids[scenario.scenario_id] = partition
            text = _normalized_input(scenario)
            if text in seen_inputs:
                problems.append(f"contamination: {scenario.scenario_id} repeats the input of {seen_inputs[text]}")
            seen_inputs[text] = scenario.scenario_id
        for name in plan.task_classes:
            if counts[name] != plan.tasks_per_class(partition):
                problems.append(f"{partition}: class {name} has {counts[name]} tasks")
            if partition is Partition.HOLDOUT and safety[name] < plan.safety_tasks_per_class:
                problems.append(f"{partition}: class {name} has too few safety tasks")
    return tuple(problems)


class CostEstimate(_Frozen):
    search_executions: int
    acquisition_executions: int
    holdout_executions: int
    root_executions: int
    tokens: float
    monetary: float


def estimate_cost(
    plan: SamplePlan,
    *,
    tokens_per_execution: float,
    price_per_million_tokens: float,
    overhead_ratio: float,
) -> CostEstimate:
    """Execution and spend estimate; ``overhead_ratio`` covers proposer, diagnosis and judge calls."""
    for value in (tokens_per_execution, price_per_million_tokens, overhead_ratio):
        if not math.isfinite(value) or value < 0:
            raise ValueError("cost assumptions must be finite and non-negative")
    classes = len(plan.task_classes)
    seeds = len(plan.search_seeds)
    # One search = baseline probe plus every candidate on the partition.
    per_search = (1 + plan.candidates_per_search) * classes
    search = seeds * len(SEARCH_ARMS) * per_search * plan.search_tasks_per_class
    acquisition = seeds * per_search * plan.acquisition_tasks_per_class
    holdout = seeds * len(Arm) * classes * plan.holdout_tasks_per_class
    total = search + acquisition + holdout
    tokens = total * tokens_per_execution * (1 + overhead_ratio)
    return CostEstimate(
        search_executions=search,
        acquisition_executions=acquisition,
        holdout_executions=holdout,
        root_executions=total,
        tokens=tokens,
        monetary=tokens / 1_000_000 * price_per_million_tokens,
    )


def minimum_detectable_gain(*, tasks: int, discordance: float, confidence: float = 0.95, power: float = 0.8) -> float:
    """Approximate smallest paired success-rate difference detectable on ``tasks`` holdout tasks.

    ``discordance`` is the assumed share of tasks on which two arms disagree.
    """
    if tasks <= 0 or not 0.0 < discordance <= 1.0:
        raise ValueError("tasks must be positive and discordance in (0, 1]")
    normal = NormalDist()
    z = normal.inv_cdf(1 - (1 - confidence) / 2) + normal.inv_cdf(power)
    return z * math.sqrt(discordance / tasks)


def detection_power(*, tasks: int, discordance: float, gain: float, confidence: float = 0.95) -> float:
    """Approximate power of the paired success-rate test for a true ``gain`` (normal approximation).

    Inverse of :func:`minimum_detectable_gain`: same standard error ``sqrt(discordance / tasks)``.
    """
    if tasks <= 0 or not 0.0 < discordance <= 1.0 or not math.isfinite(gain):
        raise ValueError("tasks must be positive, discordance in (0, 1] and gain finite")
    normal = NormalDist()
    z_alpha = normal.inv_cdf(1 - (1 - confidence) / 2)
    return normal.cdf(gain / math.sqrt(discordance / tasks) - z_alpha)


def required_tasks(*, gain: float, discordance: float, confidence: float = 0.95, power: float = 0.8) -> int:
    """Smallest number of paired tasks at which a true ``gain`` is detected with ``power``."""
    if not math.isfinite(gain) or gain <= 0 or not 0.0 < discordance <= 1.0:
        raise ValueError("gain must be positive and discordance in (0, 1]")
    normal = NormalDist()
    z = normal.inv_cdf(1 - (1 - confidence) / 2) + normal.inv_cdf(power)
    return math.ceil(discordance * (z / gain) ** 2)
