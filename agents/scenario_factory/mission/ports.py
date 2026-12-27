# © Artur Czarnecki. All rights reserved.

"""What the driver is given: the pinned mission order and the ports of the effect owners.

``CandidateEngineering`` is bound by the composition to delegated submit (SFS-W3-03) and the
job read-back, ``CandidateGates`` and ``CandidateRunner`` to the safety service and the L2
runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol

from ..blueprint.profile import SandboxL2Profile
from ..contracts import (
    ArtifactVersionRef,
    EngineeringHandoffRequest,
    EngineeringJobOutput,
    PrincipalRef,
    SefJobRef,
)
from ..execution.models import SandboxRunResult
from ..persistence import SfxScope
from ..testplan import AcceptanceTruth

#: The hypothesis of the first candidate, which proposes no improvement.
BASELINE_HYPOTHESIS: Final = "Baseline build of the approved blueprint."


@dataclass(frozen=True, slots=True)
class MissionOrder:
    """What one mission builds and is judged on; supplied by the composition, never derived."""

    scenario_id: str
    mission_id: str
    work_item_id: str
    blueprint_ref: ArtifactVersionRef
    test_plan_ref: ArtifactVersionRef
    acceptance_truth: AcceptanceTruth
    #: Pins the metric declaration that candidates are compared on.
    metric_declaration_digest: str
    #: The assets the effects really use; the grant must name each of them.
    asset_refs: tuple[str, ...]
    #: The driver principal that writes records and consumes the grant.
    actor: PrincipalRef


@dataclass(frozen=True, slots=True)
class CandidateWork:
    order: MissionOrder
    candidate_id: str
    improvement_hypothesis: str
    #: Idempotency key of the effect under the grant.
    use_id: str


@dataclass(frozen=True, slots=True)
class EngineeringOutcome:
    state: Literal["PENDING", "SUCCEEDED", "FAILED"]
    job_id: str
    handoff_request_ref: ArtifactVersionRef
    output: EngineeringJobOutput | None
    #: Metered cost in minor units; ``None`` when it was not measured.
    cost_minor: int | None


@dataclass(frozen=True, slots=True)
class RunMeasurement:
    result: SandboxRunResult
    runtime_ms_p50: int | None
    cost_minor: int | None


class CandidateEngineering(Protocol):
    @property
    def currency(self) -> str: ...

    def cost_bound(self, scope: SfxScope, work: CandidateWork) -> int | None:
        """Upper bound of the cost of this job; ``None`` is unknown and is refused."""
        ...

    def advance(self, scope: SfxScope, work: CandidateWork) -> EngineeringOutcome:
        """Submit or continue the one job of this candidate; a repeat never submits again.

        Before the first send it reserves one ``SEF_JOB_SANDBOX`` use of the grant with
        ``iteration_id=work.candidate_id``; the driver settles that use.
        """
        ...

    def outcome(self, scope: SfxScope, work: CandidateWork) -> EngineeringOutcome | None:
        """Read the job without any effect."""
        ...


class CandidateBuildRecords(Protocol):
    """The records an external build leaves; composed from the service layer."""

    def submitted(
        self, scope: SfxScope, request: EngineeringHandoffRequest, job: SefJobRef, actor: PrincipalRef
    ) -> None: ...

    def settled(
        self,
        scope: SfxScope,
        request: EngineeringHandoffRequest,
        job: SefJobRef,
        output: EngineeringJobOutput | None,
        actor: PrincipalRef,
    ) -> object: ...


class CandidateGates(Protocol):
    def record(self, scope: SfxScope, work: CandidateWork, output: EngineeringJobOutput) -> None:
        """Judge the built tree and record the report with ``RecordedSafetyGates.record``."""
        ...


class CandidateRunner(Protocol):
    @property
    def currency(self) -> str: ...

    def cost_bound(self, scope: SfxScope, work: CandidateWork) -> int | None: ...

    def run(self, scope: SfxScope, work: CandidateWork, output: EngineeringJobOutput) -> RunMeasurement:
        """One L2 run of the built package; the driver never calls it twice for a candidate."""
        ...


class DelegationAcceptance(Protocol):
    """The external records a delegated mission needs before it may start."""

    def missing(self, scope: SfxScope, delegation_grant_ref: str | None) -> tuple[str, ...]: ...


#: OD-SEF-R2 and OD-SFX-R2-01 are unsigned; SEF-X has not accepted grant validation.
UNSIGNED: Final = ("OD-SEF-R2", "OD-SFX-R2-01", "SEF-X grant validation")


class UnsignedDelegation:
    """The only shipped answer: nothing is accepted."""

    def missing(self, scope: SfxScope, delegation_grant_ref: str | None) -> tuple[str, ...]:
        return UNSIGNED


@dataclass(frozen=True, slots=True)
class DeliveredTree:
    """A directory holding only the delivered files of one candidate's job."""

    root: Path
    #: The files the delivery declares, relative to ``root``; never derived from the directory here.
    declared_files: tuple[str, ...]


class CandidateTrees(Protocol):
    """Supplied by the composition; ``None`` while the delivery is not materialized."""

    def tree(self, scope: SfxScope, work: CandidateWork) -> DeliveredTree | None: ...


class SandboxProfiles(Protocol):
    """The L2 profile composed for the blueprint of the order, or ``None``."""

    def profile(self, scope: SfxScope, work: CandidateWork) -> SandboxL2Profile | None: ...
