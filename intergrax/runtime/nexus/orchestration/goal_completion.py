# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Read-only progress and completion projection of an accepted goal (IIS-W2-04).

The projection is a pure function of an accepted goal revision, the identity and state of
one execution, and the Decision Verification results recorded for the goal criteria. It
stores nothing and holds no lifecycle. Step counts and agent claims can never satisfy a
criterion.

:func:`verify_goal_criteria` (IIS-W6-06) produces those results by running the existing
:class:`VerificationPipeline` once per mandatory criterion artifact. The agent result is only
the candidate under verification; the evidence is the verifier's record.

A verification result belongs to a criterion only when its Decision was made under
:func:`goal_criterion_decision_scope`. The binding is part of the decision identity, not a
claim added later by whoever collects the records.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, final

from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalCriterionId,
    GoalRevisionRef,
    GoalSuccessCriterion,
)
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    mint_decision_id,
)
from intergrax.contracts.decision_record import (
    candidate_decision,
    validate_decision_artifact_kind,
)
from intergrax.contracts.decision_verification import (
    VerificationDisposition,
    VerificationResult,
    VerificationStageOutcome,
    validate_verification_result,
)
from intergrax.contracts.structured_json_value import StructuredJsonObject, StructuredJsonValue
from intergrax.runtime.decision_verification import VerificationPipeline
from intergrax.runtime.decision_verification_stages.domain import IndependentDomainVerificationStage
from intergrax.runtime.decision_verification_stages.structural import STRUCTURAL_VERIFICATION_STAGE_KIND
from intergrax.runtime.task.task_state import TaskState

GOAL_CRITERION_SCOPE_NAMESPACE = "accepted_goal.criterion"
GOAL_COMPLETION_METADATA_KEY = "goal_completion.v1"
# Why a goal-bound run ended without a verified goal, when the run stopped before verification.
GOAL_END_REASON_METADATA_KEY = "goal_end_reason.v1"
GOAL_CRITERION_ARTIFACT_KIND = validate_decision_artifact_kind("accepted_goal.criterion_result")

_BLOCKING_STATES = frozenset(
    {
        TaskState.WAITING_FOR_RESOURCES,
        TaskState.WAITING_FOR_HUMAN,
        TaskState.NEEDS_MORE_INFORMATION,
        TaskState.FAILED,
        TaskState.CANCELLED,
        TaskState.EXPIRED,
    }
)


class GoalProjectionBindingError(ValueError):
    """The goal, its reference and the work it is projected for do not belong together."""


class CriterionStatus(StrEnum):
    SATISFIED = "satisfied"
    NOT_SATISFIED = "not_satisfied"
    UNKNOWN = "unknown"


class GoalCompletionVerdict(StrEnum):
    VERIFIED_COMPLETE = "verified_complete"
    INCOMPLETE = "incomplete"


class EvidenceRefusal(StrEnum):
    NOT_CRITERION_EVIDENCE = "not_criterion_evidence"
    FOREIGN_TENANT = "foreign_tenant"
    FOREIGN_EXECUTION = "foreign_execution"
    FOREIGN_GOAL = "foreign_goal"
    STALE_REVISION = "stale_revision"
    UNKNOWN_CRITERION = "unknown_criterion"
    SUPERSEDED = "superseded"
    CONFLICTING = "conflicting"
    STAGE_NOT_COVERED = "stage_not_covered"
    UNRESOLVED = "unresolved"
    MISSING_ARTIFACT = "missing_artifact"
    STALE_PLAN = "stale_plan"
    NO_VERIFIER = "no_verifier"
    INCOMPATIBLE_VERIFIER = "incompatible_verifier"
    SELF_VERIFICATION = "self_verification"


@final
@dataclass(frozen=True, slots=True)
class UnresolvedGoalEvidence:
    """Evidence cited for a criterion that the reader could not resolve to a record."""

    criterion_id: GoalCriterionId
    reference: str
    reason: EvidenceRefusal = EvidenceRefusal.UNRESOLVED


GoalEvidence = VerificationResult | UnresolvedGoalEvidence


class GoalEvidenceReader(Protocol):
    """Read side of the Decision Verification records of one goal revision and execution."""

    def read(
        self,
        *,
        goal_ref: GoalRevisionRef,
        execution: DecisionExecutionLineage,
    ) -> Sequence[GoalEvidence]: ...


@dataclass(frozen=True, slots=True)
class GoalProjectionRequest:
    """Explicit goal inputs of one execution.

    This is the seam for IIS-W2-02: until admission carries ``goal_ref`` on the Task, the
    caller supplies the accepted goal and the admitted reference here.
    """

    goal: AcceptedGoal
    goal_ref: GoalRevisionRef
    evidence: GoalEvidenceReader

    def require_bound_to(self, *, tenant_id: str) -> None:
        _require_binding(self.goal, self.goal_ref, tenant_id)


@dataclass(frozen=True, slots=True)
class RefusedEvidence:
    reference: str
    reason: EvidenceRefusal


@dataclass(frozen=True, slots=True)
class CriterionProjection:
    criterion_id: GoalCriterionId
    mandatory: bool
    status: CriterionStatus
    evidence_refs: tuple[str, ...]
    refused: tuple[RefusedEvidence, ...]
    remaining_work: str | None
    blocker: str | None


@dataclass(frozen=True, slots=True)
class GoalCompletionProjection:
    goal_ref: GoalRevisionRef
    tenant_id: str
    execution: DecisionExecutionLineage
    execution_state: TaskState
    verdict: GoalCompletionVerdict
    criteria: tuple[CriterionProjection, ...]
    unattributed: tuple[RefusedEvidence, ...]
    remaining_criteria: tuple[GoalCriterionId, ...]
    blocker: str | None

    @property
    def verified(self) -> bool:
        return self.verdict is GoalCompletionVerdict.VERIFIED_COMPLETE

    def to_metadata(self) -> StructuredJsonObject:
        return {
            "goal_id": self.goal_ref.goal_id,
            "goal_revision": self.goal_ref.revision,
            "goal_digest": self.goal_ref.digest,
            "tenant_id": self.tenant_id,
            "task_id": self.execution.task_id,
            "run_id": self.execution.run_id,
            "attempt_id": self.execution.attempt_id,
            "execution_id": self.execution.execution_id,
            "execution_state": self.execution_state.value,
            "verdict": self.verdict.value,
            "criteria": [
                {
                    "criterion_id": item.criterion_id,
                    "mandatory": item.mandatory,
                    "status": item.status.value,
                    "evidence_refs": list(item.evidence_refs),
                    "refused": _refused_to_metadata(item.refused),
                    "remaining_work": item.remaining_work,
                    "blocker": item.blocker,
                }
                for item in self.criteria
            ],
            "unattributed": _refused_to_metadata(self.unattributed),
            "remaining_criteria": list(self.remaining_criteria),
            "blocker": self.blocker,
        }


def goal_criterion_decision_scope(
    goal_ref: GoalRevisionRef,
    criterion_id: GoalCriterionId,
) -> DecisionScope:
    """Decision scope under which one criterion of one goal revision is verified."""

    return DecisionScope(
        namespace=GOAL_CRITERION_SCOPE_NAMESPACE,
        subject=f"{goal_ref.goal_id}/{goal_ref.revision}/{goal_ref.digest}/{criterion_id}",
    )


def project_goal_completion(
    *,
    goal: AcceptedGoal,
    goal_ref: GoalRevisionRef,
    tenant_id: str,
    execution: DecisionExecutionLineage,
    execution_state: TaskState,
    evidence: Sequence[GoalEvidence],
) -> GoalCompletionProjection:
    """Project criterion coverage from recorded facts. Anything doubtful is not satisfied."""

    _require_binding(goal, goal_ref, tenant_id)
    known = {item.criterion_id for item in goal.success_criteria}
    records: dict[GoalCriterionId, list[VerificationResult]] = {key: [] for key in known}
    refused: dict[GoalCriterionId, list[RefusedEvidence]] = {key: [] for key in known}
    unattributed: list[RefusedEvidence] = []

    for item in evidence:
        if type(item) is UnresolvedGoalEvidence:
            refusal = RefusedEvidence(item.reference, item.reason)
            if item.criterion_id in known:
                refused[item.criterion_id].append(refusal)
            else:
                unattributed.append(refusal)
            continue
        result = validate_verification_result(item)
        criterion_id, reason = _attribute(result, goal_ref, known, tenant_id, execution)
        if reason is None:
            records[criterion_id].append(result)
        elif criterion_id in known:
            refused[criterion_id].append(RefusedEvidence(_reference(result), reason))
        else:
            unattributed.append(RefusedEvidence(_reference(result), reason))

    reported = {item.criterion_id for item in evidence if type(item) is UnresolvedGoalEvidence}
    criteria = tuple(
        _project_criterion(
            item,
            records[item.criterion_id],
            refused[item.criterion_id],
            refused_by_producer=item.criterion_id in reported,
        )
        for item in goal.success_criteria
    )
    remaining = tuple(
        item.criterion_id for item in criteria if item.mandatory and item.status is not CriterionStatus.SATISFIED
    )
    state_blocker = f"execution is {execution_state.value}" if execution_state in _BLOCKING_STATES else None
    criterion_blocker = next((item.blocker for item in criteria if item.mandatory and item.blocker), None)
    verdict = (
        GoalCompletionVerdict.VERIFIED_COMPLETE
        if not remaining and state_blocker is None
        else GoalCompletionVerdict.INCOMPLETE
    )
    return GoalCompletionProjection(
        goal_ref=goal_ref,
        tenant_id=tenant_id,
        execution=execution,
        execution_state=execution_state,
        verdict=verdict,
        criteria=criteria,
        unattributed=tuple(sorted(set(unattributed), key=_refused_key)),
        remaining_criteria=remaining,
        blocker=state_blocker or criterion_blocker,
    )


@dataclass(frozen=True, slots=True)
class GoalCriterionArtifact:
    """Output one producer offers for one criterion. It is a candidate, never evidence."""

    criterion_id: GoalCriterionId
    execution: DecisionExecutionLineage
    plan_id: str
    result: AgentExecutionResult
    # Revision of ``plan_id`` under which ``result`` is current.
    plan_revision: int = 0


class GoalCriterionVerifierResolver(Protocol):
    """Host-composed lookup of the verification pipeline a criterion names."""

    def resolve(self, verification_ref: str) -> VerificationPipeline[AgentExecutionResult] | None: ...


@dataclass(frozen=True, slots=True)
class VerifiedGoalEvidence:
    """:class:`GoalEvidenceReader` over the results of one verification run; not a store."""

    records: tuple[GoalEvidence, ...]

    def read(
        self,
        *,
        goal_ref: GoalRevisionRef,
        execution: DecisionExecutionLineage,
    ) -> Sequence[GoalEvidence]:
        # Every record carries its own binding; the projection refuses foreign ones.
        return self.records


async def verify_goal_criteria(
    *,
    goal: AcceptedGoal,
    goal_ref: GoalRevisionRef,
    current_goal_ref: GoalRevisionRef,
    tenant_id: str,
    execution: DecisionExecutionLineage,
    current_plan_id: str,
    current_plan_revision: int = 0,
    artifacts: Sequence[GoalCriterionArtifact],
    verifiers: GoalCriterionVerifierResolver,
) -> VerifiedGoalEvidence:
    """Run one criterion-scoped decision through Decision Verification per mandatory artifact.

    A criterion whose work cannot be verified gets a typed refusal instead of a record. A
    changed or weakened criterion changes the goal digest, so ``goal_ref`` no longer matches.
    """

    _require_binding(goal, goal_ref, tenant_id)
    records: list[GoalEvidence] = []
    for criterion in goal.success_criteria:
        if not criterion.mandatory:
            continue
        key = criterion.criterion_id
        offered = [item for item in artifacts if item.criterion_id == key]
        pipeline = verifiers.resolve(criterion.verification_ref)
        if current_goal_ref != goal_ref:
            records.append(_refusal(key, EvidenceRefusal.STALE_REVISION))
        elif not offered:
            records.append(_refusal(key, EvidenceRefusal.MISSING_ARTIFACT))
        elif pipeline is None:
            records.append(_refusal(key, EvidenceRefusal.NO_VERIFIER))
        elif not _covers(pipeline, criterion):
            records.append(_refusal(key, EvidenceRefusal.INCOMPATIBLE_VERIFIER))
        else:
            for artifact in offered:
                reason = _artifact_refusal(artifact, execution, current_plan_id, current_plan_revision, pipeline)
                if reason is not None:
                    records.append(_refusal(key, reason))
                    continue
                candidate = candidate_decision(
                    identity=DecisionIdentity(
                        decision_id=mint_decision_id(),
                        version=initial_decision_version(),
                        scope=goal_criterion_decision_scope(goal_ref, key),
                        tenant_id=tenant_id,
                        execution=execution,
                    ),
                    artifact_kind=GOAL_CRITERION_ARTIFACT_KIND,
                    payload=artifact.result,
                )
                records.append(await pipeline.verify(candidate))
    return VerifiedGoalEvidence(tuple(records))


def _refusal(criterion_id: GoalCriterionId, reason: EvidenceRefusal) -> UnresolvedGoalEvidence:
    return UnresolvedGoalEvidence(criterion_id, f"criterion:{criterion_id}", reason)


def _covers(pipeline: VerificationPipeline[AgentExecutionResult], criterion: GoalSuccessCriterion) -> bool:
    """Artifact validity and the criterion's own stage must both be mandatory."""

    required = {item.kind for item in pipeline.registry.registrations if item.required}
    return {STRUCTURAL_VERIFICATION_STAGE_KIND, criterion.verification_stage_kind} <= required


def _artifact_refusal(
    artifact: GoalCriterionArtifact,
    execution: DecisionExecutionLineage,
    current_plan_id: str,
    current_plan_revision: int,
    pipeline: VerificationPipeline[AgentExecutionResult],
) -> EvidenceRefusal | None:
    if artifact.execution != execution or artifact.result.run_id != execution.run_id:
        return EvidenceRefusal.FOREIGN_EXECUTION
    if artifact.plan_id != current_plan_id or artifact.plan_revision != current_plan_revision:
        return EvidenceRefusal.STALE_PLAN
    for registration in pipeline.registry.registrations:
        stage = registration.stage
        if isinstance(stage, IndependentDomainVerificationStage):
            if stage.verifier.verifier_id == artifact.result.agent_id:
                return EvidenceRefusal.SELF_VERIFICATION
    return None


def _require_binding(goal: AcceptedGoal, goal_ref: GoalRevisionRef, tenant_id: str) -> None:
    if goal_ref != goal.revision_ref:
        raise GoalProjectionBindingError("goal reference does not match the accepted goal revision")
    if goal.tenant_id != tenant_id:
        raise GoalProjectionBindingError("accepted goal belongs to another tenant")


def _attribute(
    result: VerificationResult,
    goal_ref: GoalRevisionRef,
    known: set[GoalCriterionId],
    tenant_id: str,
    execution: DecisionExecutionLineage,
) -> tuple[GoalCriterionId, EvidenceRefusal | None]:
    """Name the criterion a result speaks about and why it may not count, if it may not."""

    identity = result.proposal_ref.identity
    parts = identity.scope.subject.split("/")
    if identity.scope.namespace != GOAL_CRITERION_SCOPE_NAMESPACE or len(parts) != 4:
        return GoalCriterionId(""), EvidenceRefusal.NOT_CRITERION_EVIDENCE
    goal_id, revision, digest, raw_criterion = parts
    criterion_id = GoalCriterionId(raw_criterion)
    # A foreign record is never listed under a criterion of this goal.
    if identity.tenant_id != tenant_id:
        return GoalCriterionId(""), EvidenceRefusal.FOREIGN_TENANT
    if goal_id != goal_ref.goal_id:
        return GoalCriterionId(""), EvidenceRefusal.FOREIGN_GOAL
    if revision != str(goal_ref.revision) or digest != goal_ref.digest:
        return criterion_id, EvidenceRefusal.STALE_REVISION
    if criterion_id not in known:
        return criterion_id, EvidenceRefusal.UNKNOWN_CRITERION
    if identity.execution != execution:
        return criterion_id, EvidenceRefusal.FOREIGN_EXECUTION
    return criterion_id, None


def _project_criterion(
    criterion: GoalSuccessCriterion,
    records: list[VerificationResult],
    refused: list[RefusedEvidence],
    *,
    refused_by_producer: bool,
) -> CriterionProjection:
    latest: dict[str, int] = {}
    for result in records:
        identity = result.proposal_ref.identity
        latest[identity.decision_id] = max(latest.get(identity.decision_id, 0), identity.version.value)

    current: dict[str, list[VerificationResult]] = {}
    for result in records:
        identity = result.proposal_ref.identity
        if identity.version.value < latest[identity.decision_id]:
            refused.append(RefusedEvidence(_reference(result), EvidenceRefusal.SUPERSEDED))
            continue
        same = current.setdefault(identity.decision_id, [])
        if result not in same:
            same.append(result)

    used: list[str] = []
    challenges: list[str] = []
    doubtful = refused_by_producer
    for decision_id in sorted(current):
        results = current[decision_id]
        reference = _reference(results[0])
        if len(results) > 1:
            refused.append(RefusedEvidence(reference, EvidenceRefusal.CONFLICTING))
            doubtful = True
            continue
        (result,) = results
        if result.disposition is VerificationDisposition.CHALLENGED:
            used.append(reference)
            challenges.extend(
                record.challenge.finding.message for record in result.stage_records if record.challenge is not None
            )
            continue
        if not any(
            record.stage == criterion.verification_stage_kind and record.outcome is VerificationStageOutcome.PASSED
            for record in result.stage_records
        ):
            refused.append(RefusedEvidence(reference, EvidenceRefusal.STAGE_NOT_COVERED))
            continue
        used.append(reference)

    if challenges:
        status, blocker = CriterionStatus.NOT_SATISFIED, "; ".join(sorted(set(challenges)))
    elif doubtful:
        status, blocker = CriterionStatus.UNKNOWN, "cited evidence is refused or conflicting"
    elif used:
        status, blocker = CriterionStatus.SATISFIED, None
    else:
        status, blocker = CriterionStatus.UNKNOWN, "no current verification record"
    return CriterionProjection(
        criterion_id=criterion.criterion_id,
        mandatory=criterion.mandatory,
        status=status,
        evidence_refs=tuple(used),
        refused=tuple(sorted(set(refused), key=_refused_key)),
        remaining_work=None if status is CriterionStatus.SATISFIED else criterion.evidence_expectation,
        blocker=blocker,
    )


def _reference(result: VerificationResult) -> str:
    identity = result.proposal_ref.identity
    return f"{identity.decision_id}@{identity.version.value}"


def _refused_key(item: RefusedEvidence) -> tuple[str, str]:
    return item.reference, item.reason.value


def _refused_to_metadata(items: tuple[RefusedEvidence, ...]) -> list[StructuredJsonValue]:
    return [{"reference": item.reference, "reason": item.reason.value} for item in items]


__all__ = [
    "GOAL_COMPLETION_METADATA_KEY",
    "GOAL_CRITERION_ARTIFACT_KIND",
    "GOAL_CRITERION_SCOPE_NAMESPACE",
    "CriterionProjection",
    "CriterionStatus",
    "GoalCriterionArtifact",
    "GoalCriterionVerifierResolver",
    "VerifiedGoalEvidence",
    "verify_goal_criteria",
    "EvidenceRefusal",
    "GoalCompletionProjection",
    "GoalCompletionVerdict",
    "GoalEvidence",
    "GoalEvidenceReader",
    "GoalProjectionBindingError",
    "GoalProjectionRequest",
    "RefusedEvidence",
    "UnresolvedGoalEvidence",
    "goal_criterion_decision_scope",
    "project_goal_completion",
]
