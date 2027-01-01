# © Artur Czarnecki. All rights reserved.

"""AHS-W8-04: the typed report of one reference scenario run.

One entry per lifecycle stage and one per state. A recorded entry cites the identifier of its own
record as read from the owning store; every other entry gives the reason it has none.
"""

from __future__ import annotations

from enum import StrEnum

from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStage
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scripts.qualification.ahe_w7.evidence import EvidenceClass

REPORT_SCHEMA_VERSION = "ahe_w8_scenario_report.v1"

STATE_NAMES = (
    "experimental_evidence",
    "selected_candidate",
    "qualified_experience",
    "authorized_promotion",
    "active_production_configuration",
)


class EntryStatus(StrEnum):
    RECORDED = "recorded"
    NOT_APPLICABLE = "not_applicable"
    NOT_REACHED = "not_reached"
    # An optional stage the runner does not execute.
    NOT_RUN = "not_run"


class BenefitVerdict(StrEnum):
    DEMONSTRATED = "benefit_demonstrated"
    NOT_DEMONSTRATED = "no_demonstrated_benefit"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Entry(_Frozen):
    name: str
    status: EntryStatus
    record: str | None = None
    detail: str = ""

    @model_validator(mode="after")
    def _one_of_record_or_reason(self) -> Entry:
        recorded = self.status is EntryStatus.RECORDED
        if recorded and not self.record:
            raise ValueError("a recorded entry cites its record")
        if not recorded and (self.record is not None or not self.detail):
            raise ValueError("an entry without a record gives a reason and cites nothing")
        return self


class ActivePointerReading(_Frozen):
    before: str | None
    after: str | None
    changed: bool


class Benefit(_Frozen):
    """Paired per-case success of the selected configuration against the baseline."""

    verdict: BenefitVerdict
    reasons: tuple[str, ...]
    cases: int
    baseline_success: float
    selected_success: float
    mean: float
    low: float
    high: float
    confidence: float
    minimum_gain: float
    regressed_tasks: tuple[str, ...]
    safety_failures: int
    baseline_run: str
    selected_run: str


class Proposal(_Frozen):
    """A promotion request the product derived from sealed evidence; it is not an approval."""

    candidate_id: str
    operation_id: str
    target_version_id: str
    baseline_version_id: str
    approval_artifact_id: str
    requested_by: str


class Spending(_Frozen):
    cap: float
    # Sum of the measured cost of finished units; None when one of them is unmeasured.
    measured: float | None
    # Set when costs are not money (notional rates); absent for a vendor-priced table.
    cost_unit: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ScenarioReport(_Frozen):
    schema_version: str = REPORT_SCHEMA_VERSION
    run_id: str
    model_id: str
    seed: int
    code_sha: str
    evidence_class: EvidenceClass
    halt_reason: str | None
    lost_attempts: int
    spending: Spending
    stages: tuple[Entry, ...]
    states: tuple[Entry, ...]
    benefit: Benefit | None
    benefit_reason: str
    proposal: Proposal | None
    active_pointer: ActivePointerReading

    @model_validator(mode="after")
    def _complete(self) -> ScenarioReport:
        if tuple(item.name for item in self.stages) != tuple(stage.value for stage in AdasStage):
            raise ValueError("one entry per lifecycle stage")
        if tuple(item.name for item in self.states) != STATE_NAMES:
            raise ValueError("one entry per state")
        return self
