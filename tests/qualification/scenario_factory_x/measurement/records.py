# © Artur Czarnecki. All rights reserved.

"""The inputs of one scenario: product contracts, plus observations no product record holds.

An observation that is ``None`` was not made. It is never replaced by a default or a derivation.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from agents.scenario_factory import contracts as c
from agents.scenario_factory.candidates.contracts import CandidateComparisonReport
from agents.scenario_factory.evaluation.contracts import ScenarioEvaluationReport, ScenarioEvaluationVerdict
from agents.scenario_factory.persistence.contracts import CandidateIteration, MissionRecord
from pydantic import BaseModel, ConfigDict, Field

from .values import MeasurementRefused

RECORD_TYPES: dict[str, Any] = {
    record.SCHEMA_ID: record
    for record in (
        c.BusinessProblemStatement,
        c.DiscoveryRecord,
        c.BusinessScenarioSpecification,
        c.CapabilityResolutionReport,
        c.ScenarioBlueprint,
        c.EngineeringHandoffRequest,
        c.EngineeringJobRecord,
        c.ScenarioRunReport,
        c.ScenarioQualificationRecord,
        c.SfxSessionState,
        c.ScenarioLifecycleRecord,
        MissionRecord,
        CandidateIteration,
        ScenarioEvaluationVerdict,
        ScenarioEvaluationReport,
        CandidateComparisonReport,
    )
}
OBSERVATIONS_SCHEMA = "sfx.measurement_observations.v1"


class _Observed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SpecValidation(_Observed):
    """Verdict of the deterministic validator on one specification version."""

    canonical_digest: str
    passed: bool


class TreeDiff(_Observed):
    """Text numstat between the generated tree and the tree at SANDBOX_CERTIFIED."""

    generated_tree_digest: str
    certified_tree_digest: str
    added_lines: int = Field(ge=0)
    deleted_lines: int = Field(ge=0)
    generated_total_lines: int = Field(gt=0)
    binary_files_changed: int = Field(ge=0)


class UsageEntry(_Observed):
    stage: str | None = None
    candidate_id: str | None = None
    run_id: str | None = None
    tokens: int = Field(ge=0)
    cost_minor: int | None = Field(default=None, ge=0)
    currency: str | None = None
    backend: str | None = None
    model: str | None = None


class QualityScore(_Observed):
    metric: str
    value_bp: int = Field(ge=0, le=10000)
    run_id: str
    evidence_ref: str


class OperationAttempts(_Observed):
    operation_id: str
    attempts: int = Field(ge=1)
    succeeded: bool


class SideEffect(_Observed):
    idempotency_key: str
    effect_digest: str


class HumanTime(_Observed):
    """Recorded human working time; wall-clock waiting is not working time."""

    kind: str = Field(pattern="^(APPROVAL|IMPLEMENTATION|ANSWERING)$")
    minutes: float = Field(ge=0)
    record_ref: str


class CrashTrial(_Observed):
    trial_id: str
    recovered: bool
    duplicate_effects: int = Field(ge=0)


class CommercialObservation(_Observed):
    """One real customer proposal. Test, simulated or forecast entries do not belong here."""

    observation_ref: str
    observed_by: str
    real_customer: bool
    converted_to_paid_poc: bool
    converted_to_production: bool


class Observations(_Observed):
    spec_validations: tuple[SpecValidation, ...] | None = None
    certified_tree_digest: str | None = None
    tree_diff: TreeDiff | None = None
    usage: tuple[UsageEntry, ...] | None = None
    quality_scores: tuple[QualityScore, ...] | None = None
    case_latencies_ms: tuple[int, ...] | None = None
    budget_cap_minor: int | None = Field(default=None, ge=0)
    operations: tuple[OperationAttempts, ...] | None = None
    side_effects: tuple[SideEffect, ...] | None = None
    escalations: int | None = Field(default=None, ge=0)
    avoided_trivial_approvals: int | None = Field(default=None, ge=0)
    human_time: tuple[HumanTime, ...] | None = None
    crash_trials: tuple[CrashTrial, ...] | None = None
    commercial: tuple[CommercialObservation, ...] | None = None


T = TypeVar("T")


@dataclass(frozen=True)
class ScenarioRecords:
    records: tuple[Any, ...]
    observations: Observations = Observations()

    def __post_init__(self) -> None:
        tenants = {record.tenant_id for record in self.records if hasattr(record, "tenant_id")}
        if len(tenants) > 1:
            raise MeasurementRefused("records of more than one tenant are never measured together")
        for record in self.records:
            record.verify_digest()

    def of(self, record_type: type[T]) -> list[T]:
        return [record for record in self.records if type(record) is record_type]

    def require_scenario(self, scenario_id: str) -> None:
        foreign = {r.scenario_id for r in self.records if getattr(r, "scenario_id", scenario_id) != scenario_id}
        if foreign:
            raise MeasurementRefused("records of another scenario are present")


def parse_records(documents: Iterable[bytes]) -> ScenarioRecords:
    """Read JSON documents; unknown schemas are ignored, an invalid known one refuses everything."""
    records: list[Any] = []
    observations: Observations | None = None
    for document in documents:
        body = json.loads(document)
        schema = body.get("schema_version") if isinstance(body, dict) else None
        if schema == OBSERVATIONS_SCHEMA:
            if observations is not None:
                raise MeasurementRefused("more than one observations document")
            body.pop("schema_version")
            observations = Observations.model_validate(body)
        elif schema in RECORD_TYPES:
            records.append(RECORD_TYPES[schema].model_validate_json(document))
    return ScenarioRecords(tuple(records), observations or Observations())


def load_records(directory: Path) -> ScenarioRecords:
    if not directory.is_dir():
        raise MeasurementRefused("the record directory does not exist")
    return parse_records(path.read_bytes() for path in sorted(directory.rglob("*.json")))
