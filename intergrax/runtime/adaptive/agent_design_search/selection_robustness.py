# © Artur Czarnecki. All rights reserved.

"""Selection robustness checks: leakage, overfitting and measurement noise (AHS-W3-04).

Each check judges one candidate on its own evidence, so the verdicts do not depend on the order
candidates are given in. A check that cannot be made for lack of evidence is an explicit
``INSUFFICIENT`` finding, never a pass. An improvement is measured on the first prioritised
criterion of the selection policy, signed so that a positive value is better.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections.abc import Iterable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import EvalContractError, EvalDataset, EvalRun
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    LOWER_IS_BETTER,
    ArmEvidence,
    SelectionPolicy,
    score_arm,
)

_MIN_PAYLOAD_MARKER = 8
_MIN_ID_MARKER = 4
_SEPARATORS = re.compile(r"[\W_]+", re.UNICODE)


def _normalise(text: str) -> str:
    """Case-folded (Unicode) with every run of separators folded to one space, padded for token matching."""
    return f" {_SEPARATORS.sub(' ', unicodedata.normalize('NFKC', text).casefold()).strip()} "


def _strings(value: Any) -> Iterable[str]:
    """Every string value inside a nested value. Mapping keys are field names, not content: skipped."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _strings(item)


class RobustnessKind(StrEnum):
    LEAKAGE = "leakage"
    OVERFITTING = "overfitting"
    NOISE = "noise"
    VALIDATION_MISSING = "validation_missing"
    VARIANCE_UNMEASURED = "variance_unmeasured"
    LEAKAGE_UNCHECKED = "leakage_unchecked"


class FindingVerdict(StrEnum):
    REJECTED = "rejected"
    INSUFFICIENT = "insufficient"


class RobustnessFinding(BaseModel):
    """One reason record. Unknown figures stay None, never 0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: RobustnessKind
    verdict: FindingVerdict
    reason: str
    tuning_delta: float | None = None
    validation_delta: float | None = None
    noise_band: float | None = None


class RobustnessPolicy(BaseModel):
    """Pinned thresholds. The validation partition must be disjoint from the tuning dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    validation_dataset: EvalDataset | None = None
    held_out_markers: tuple[str, ...] = ()
    require_validation: bool = True
    require_variance: bool = True
    # A leakage check that had nothing to look at is "unchecked", never "clean".
    require_leakage_check: bool = True
    reproduction_ratio: float = Field(default=0.5, gt=0.0, le=1.0, allow_inf_nan=False)
    noise_multiplier: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _consistent(self) -> RobustnessPolicy:
        if self.require_validation and self.validation_dataset is None:
            raise ValueError("require_validation needs a validation_dataset")
        if any(not marker.strip() for marker in self.held_out_markers):
            raise ValueError("held_out_markers must not be blank")
        return self

    def _scenario_references(self) -> tuple[list[str], int]:
        """Usable references of the validation scenarios and the count of scenarios with none (too short)."""
        raw: list[str] = []
        unusable = 0
        if self.validation_dataset is not None:
            for scenario in self.validation_dataset.scenarios:
                usable = []
                if len(_normalise(scenario.scenario_id).strip()) >= _MIN_ID_MARKER:
                    usable.append(scenario.scenario_id)
                usable.extend(
                    text
                    for text in _strings(scenario.input_payload)
                    if len(_normalise(text).strip()) >= _MIN_PAYLOAD_MARKER
                )
                if not usable:
                    unusable += 1
                raw.extend(usable)
        return raw, unusable

    def unusable_scenario_count(self) -> int:
        """Held-out scenarios whose id and payload are all too short to be matched reliably."""
        return self._scenario_references()[1]

    def held_out_references(self, *, include_digest: bool = True) -> frozenset[str]:
        """Normalised identities and texts of the held-out partition a candidate must never reference.

        The dataset content digest is matched (a candidate carrying it leaks) but is not a declared reference.
        """
        raw = list(self.held_out_markers) + self._scenario_references()[0]
        if include_digest and self.validation_dataset is not None:
            raw.append(self.validation_dataset.content_digest)
        return frozenset(ref for ref in (_normalise(item) for item in raw) if ref.strip())

    def covers_held_out_text(self, text: str) -> bool:
        """True when a candidate carrying ``text`` would be found as leakage."""
        return _normalise(text) in self.held_out_references()

    def record(self) -> dict[str, Any]:
        """Thresholds and partition identity for the sealed selection record; no held-out content."""
        references = sorted(self.held_out_references())
        return {
            "validation_dataset_digest": None
            if self.validation_dataset is None
            else self.validation_dataset.content_digest,
            "held_out_reference_count": len(references),
            "held_out_reference_digest": stable_payload_hash({"references": references}),
            "require_validation": self.require_validation,
            "require_variance": self.require_variance,
            "require_leakage_check": self.require_leakage_check,
            "reproduction_ratio": self.reproduction_ratio,
            "noise_multiplier": self.noise_multiplier,
        }


def require_disjoint_partitions(policy: RobustnessPolicy, tuning: EvalDataset) -> None:
    validation = policy.validation_dataset
    if validation is None:
        return
    shared = {s.scenario_id for s in tuning.scenarios} & {s.scenario_id for s in validation.scenarios}
    if shared:
        raise EvalContractError("tuning and validation partitions share scenarios")


def leakage_findings(policy: RobustnessPolicy, arm: ArmEvidence) -> tuple[RobustnessFinding, ...]:
    """Reject a candidate whose configuration or proposal input references held-out data.

    Without proposal inputs, or without any declared held-out reference, nothing was checked: that is
    an ``INSUFFICIENT`` finding when the policy requires the check, never a clean result.
    """
    references = policy.held_out_references()
    texts = [_normalise(text) for text in arm.proposal_inputs if text.strip()]
    if not texts or not policy.held_out_references(include_digest=False):
        if not policy.require_leakage_check:
            return ()
        reason = "proposal_inputs_not_supplied" if not texts else "held_out_references_not_declared"
        return (
            RobustnessFinding(
                kind=RobustnessKind.LEAKAGE_UNCHECKED, verdict=FindingVerdict.INSUFFICIENT, reason=reason
            ),
        )
    hits = sorted(ref for ref in references if any(ref in text for text in texts))
    if not hits:
        unusable = policy.unusable_scenario_count()
        if unusable and policy.require_leakage_check:
            # Short ids and payloads cannot be matched reliably: a miss is not proof of a clean candidate.
            return (
                RobustnessFinding(
                    kind=RobustnessKind.LEAKAGE_UNCHECKED,
                    verdict=FindingVerdict.INSUFFICIENT,
                    reason=f"held_out_scenarios_too_short_to_check:{unusable}",
                ),
            )
        return ()
    return (
        RobustnessFinding(
            kind=RobustnessKind.LEAKAGE,
            verdict=FindingVerdict.REJECTED,
            reason=f"references_held_out_data:{len(hits)}",
        ),
    )


def _signed(selection: SelectionPolicy, value: float | None) -> float | None:
    if value is None:
        return None
    return -value if selection.priority[0].criterion in LOWER_IS_BETTER else value


def _primary(
    *,
    tenant_id: str,
    dataset: EvalDataset,
    selection: SelectionPolicy,
    arm: ArmEvidence,
    run: EvalRun,
    errors_observed: bool,
) -> float | None:
    sample = arm.model_copy(update={"run": run})
    card = score_arm(
        tenant_id=tenant_id, dataset=dataset, arm=sample, policy=selection, errors_observed=errors_observed
    )
    return _signed(selection, card.value(selection.priority[0].criterion))


def improvement_findings(
    *,
    policy: RobustnessPolicy,
    tenant_id: str,
    dataset: EvalDataset,
    selection: SelectionPolicy,
    baseline: ArmEvidence,
    arm: ArmEvidence,
    errors_observed: bool = False,
) -> tuple[RobustnessFinding, ...]:
    """Overfitting and noise checks of a candidate that improves on the baseline on the tuning data."""
    found: list[RobustnessFinding] = []

    def measure(item: ArmEvidence, run: EvalRun, data: EvalDataset) -> float | None:
        return _primary(
            tenant_id=tenant_id,
            dataset=data,
            selection=selection,
            arm=item,
            run=run,
            errors_observed=errors_observed,
        )

    tuning_base = measure(baseline, baseline.run, dataset)
    tuning_arm = measure(arm, arm.run, dataset)
    tuning_delta = None if tuning_base is None or tuning_arm is None else tuning_arm - tuning_base

    validation = policy.validation_dataset
    both = baseline.validation_run is not None and arm.validation_run is not None
    # Supplied validation evidence is always used, whatever the policy requires.
    if validation is not None and (policy.require_validation or both):
        if baseline.validation_run is None or arm.validation_run is None:
            found.append(
                RobustnessFinding(
                    kind=RobustnessKind.VALIDATION_MISSING,
                    verdict=FindingVerdict.INSUFFICIENT,
                    reason="validation_run_missing",
                    tuning_delta=tuning_delta,
                )
            )
        else:
            val_base = measure(baseline, baseline.validation_run, validation)
            val_arm = measure(arm, arm.validation_run, validation)
            if val_base is None or val_arm is None or tuning_delta is None:
                found.append(
                    RobustnessFinding(
                        kind=RobustnessKind.VALIDATION_MISSING,
                        verdict=FindingVerdict.INSUFFICIENT,
                        reason="validation_criterion_unmeasured",
                        tuning_delta=tuning_delta,
                    )
                )
            else:
                val_delta = val_arm - val_base
                if val_delta <= 0 or val_delta < policy.reproduction_ratio * tuning_delta:
                    found.append(
                        RobustnessFinding(
                            kind=RobustnessKind.OVERFITTING,
                            verdict=FindingVerdict.REJECTED,
                            reason="tuning_improvement_not_reproduced_on_validation",
                            tuning_delta=tuning_delta,
                            validation_delta=val_delta,
                        )
                    )

    def independent(item: ArmEvidence) -> bool:
        ids = [item.run.run_id, *(run.run_id for run in item.repeat_runs)]
        return len(ids) == len(set(ids))

    def samples(item: ArmEvidence, first: float | None) -> list[float] | None:
        if not independent(item):
            return None
        values = [first, *(measure(item, run, dataset) for run in item.repeat_runs)]
        return None if any(v is None for v in values) else [v for v in values if v is not None]

    base_samples, arm_samples = samples(baseline, tuning_base), samples(arm, tuning_arm)
    enough = base_samples is not None and arm_samples is not None and len(base_samples) >= 2 and len(arm_samples) >= 2
    if base_samples is not None and arm_samples is not None and enough:
        band = policy.noise_multiplier * max(statistics.stdev(base_samples), statistics.stdev(arm_samples))
        delta = statistics.fmean(arm_samples) - statistics.fmean(base_samples)
        if delta <= band:
            found.append(
                RobustnessFinding(
                    kind=RobustnessKind.NOISE,
                    verdict=FindingVerdict.REJECTED,
                    reason="improvement_within_measured_variance",
                    tuning_delta=delta,
                    noise_band=band,
                )
            )
    elif policy.require_variance:
        found.append(
            RobustnessFinding(
                kind=RobustnessKind.VARIANCE_UNMEASURED,
                verdict=FindingVerdict.INSUFFICIENT,
                reason="repeat_runs_missing_unmeasured_or_not_independent",
                tuning_delta=tuning_delta,
            )
        )
    return tuple(found)
