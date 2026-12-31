# © Artur Czarnecki. All rights reserved.

"""IIS-W4-05: competing positions resolve on admitted evidence or escalate."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import pytest
from intergrax.applications._shared.decision_wiring import (
    ApplicationDecisionWiring,
    compose_application_council,
)
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.concurrent_execution_work import ConcurrentExecutionWorkPolicy
from intergrax.contracts.council_strategy import (
    CouncilDeadlockReasonCode,
    CouncilParticipantProposal,
    CouncilResolutionDisposition,
    CouncilRoundState,
    CouncilSynthesisAttempt,
    CouncilSynthesisDisposition,
)
from intergrax.contracts.decision_disagreement import (
    DecisionDisagreementArtifact,
    decision_disagreement_artifact,
    disagreement_conflict,
    disagreement_position,
)
from intergrax.contracts.decision_identity import DecisionIdentity
from intergrax.contracts.evidence_claims import EvidenceReferenceId
from intergrax.runtime.execution.budget.ledger import InMemoryExecutionBudgetLedger
from intergrax.runtime.execution.council_deliberation import (
    execute_council_deliberation,
    synthesis_candidate_from_proposals,
)
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from tests.unit.runtime.execution.test_council_deliberation import (
    CouncilPayload,
    RecordingWorkPort,
    _deliberation_input,
    _three_participant_strategy,
    _two_participant_strategy,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_POLICY = ConcurrentExecutionWorkPolicy(max_concurrency=3)
_AUTHORITY = "incident commander"


class _Analyzer:
    """Cites ``evidence[recommendation]`` for every position holding that recommendation."""

    def __init__(self, evidence: dict[str, str]) -> None:
        self._evidence = evidence

    def analyze(
        self,
        *,
        proposals: tuple[CouncilParticipantProposal[CouncilPayload], ...],
    ) -> DecisionDisagreementArtifact:
        positions = tuple(
            disagreement_position(
                proposal_ref=proposal.proposal_ref,
                summary=proposal.candidate.artifact.content.recommendation,
                evidence_refs=tuple(
                    EvidenceReferenceId(ref)
                    for name, ref in self._evidence.items()
                    if name == proposal.candidate.artifact.content.recommendation
                ),
            )
            for proposal in proposals
        )
        refs = tuple(proposal.proposal_ref for proposal in proposals)
        return decision_disagreement_artifact(
            proposal_refs=refs,
            positions=positions,
            conflicts=(disagreement_conflict(dimension="action", proposal_refs=refs, summary="action differs"),),
        )


@dataclass(frozen=True, slots=True)
class _Synthesizer:
    choice: str

    def synthesize(
        self,
        *,
        proposals: tuple[CouncilParticipantProposal[CouncilPayload], ...],
        disagreement: DecisionDisagreementArtifact,
        round_state: CouncilRoundState,
        synthesis_instruction: str,
    ) -> CouncilSynthesisAttempt[CouncilPayload]:
        return CouncilSynthesisAttempt(
            disposition=CouncilSynthesisDisposition.RESOLVED,
            candidate=synthesis_candidate_from_proposals(
                identity=proposals[0].candidate.identity,
                artifact_kind=proposals[0].candidate.artifact.kind,
                payload=CouncilPayload(recommendation=self.choice),
                parent_proposals=proposals,
            ),
        )


def _port(a: str, b: str, c: str | None = None, *, fail: frozenset[str] = frozenset()) -> RecordingWorkPort:
    responses = {"participant-a": CouncilPayload(a), "participant-b": CouncilPayload(b)}
    if c is not None:
        responses["participant-c"] = CouncilPayload(c)
    return RecordingWorkPort(responses=responses, fail_participants=fail)


def _admit_all(identity: DecisionIdentity, evidence_ref: EvidenceReferenceId) -> str | None:
    return None


def _reject_foreign(identity: DecisionIdentity, evidence_ref: EvidenceReferenceId) -> str | None:
    return "wrong_tenant" if str(evidence_ref).startswith("foreign") else None


async def _run(
    *,
    port: RecordingWorkPort,
    evidence: dict[str, str],
    choice: str,
    strategy=None,
    admit_evidence=_admit_all,
    **kwargs,
):
    return await execute_council_deliberation(
        strategy=strategy or _two_participant_strategy(),
        deliberation_input=_deliberation_input(),
        work_port=port,
        concurrent_work_policy=_POLICY,
        disagreement_analyzer=_Analyzer(evidence),
        synthesizer=_Synthesizer(choice),
        admit_evidence=admit_evidence,
        escalation_authority=_AUTHORITY,
        **kwargs,
    )


def _questions(artifact: DecisionDisagreementArtifact) -> str:
    return "\n".join(question.question for question in artifact.unresolved_questions)


@pytest.mark.asyncio
async def test_one_evidenced_position_resolves_and_keeps_the_dissent() -> None:
    result = await _run(port=_port("contain", "escalate"), evidence={"contain": "ev-1"}, choice="contain")

    assert result.disposition == CouncilResolutionDisposition.SYNTHESIZED
    assert result.disagreement is not None
    assert result.disagreement.justifying_evidence_refs == ("ev-1",)
    assert {position.summary for position in result.disagreement.positions} == {"contain", "escalate"}


@pytest.mark.asyncio
async def test_majority_without_evidence_escalates() -> None:
    result = await _run(
        port=_port("contain", "contain", "escalate"),
        evidence={},
        choice="contain",
        strategy=_three_participant_strategy(),
    )

    assert result.disposition == CouncilResolutionDisposition.DEADLOCK
    assert result.deadlock_reason == CouncilDeadlockReasonCode.PERSISTENT_DISAGREEMENT
    assert result.disagreement is not None
    assert len(result.disagreement.positions) == 3
    assert _AUTHORITY in _questions(result.disagreement)
    assert "admissible evidence" in _questions(result.disagreement)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("evidence", "choice"),
    [
        ({"contain": "ev-1", "escalate": "ev-2"}, "contain"),
        ({"escalate": "ev-2"}, "contain"),
        ({"contain": "ev-1"}, "something-else"),
    ],
)
async def test_synthesis_cannot_outrank_the_evidence(evidence: dict[str, str], choice: str) -> None:
    result = await _run(port=_port("contain", "escalate"), evidence=evidence, choice=choice)

    assert result.disposition == CouncilResolutionDisposition.DEADLOCK
    assert result.candidate is None


@pytest.mark.asyncio
async def test_synthesis_cannot_depart_from_the_only_position() -> None:
    result = await _run(port=_port("contain", "contain"), evidence={}, choice="escalate")

    assert result.disposition == CouncilResolutionDisposition.DEADLOCK


@pytest.mark.asyncio
async def test_without_an_admission_check_no_evidence_counts() -> None:
    result = await _run(
        port=_port("contain", "escalate"),
        evidence={"contain": "ev-1"},
        choice="contain",
        admit_evidence=None,
    )

    assert result.disposition == CouncilResolutionDisposition.DEADLOCK
    assert result.disagreement is not None
    assert [(str(ref), reason) for _, ref, reason in result.disagreement.excluded_evidence] == [
        ("ev-1", "admissibility_not_checked"),
    ]


@pytest.mark.asyncio
async def test_inadmissible_evidence_is_not_a_side_and_is_recorded() -> None:
    result = await _run(
        port=_port("contain", "escalate"),
        evidence={"contain": "ev-1", "escalate": "foreign-2"},
        choice="contain",
        admit_evidence=_reject_foreign,
    )

    assert result.disposition == CouncilResolutionDisposition.SYNTHESIZED
    assert result.disagreement is not None
    assert [(str(ref), reason) for _, ref, reason in result.disagreement.excluded_evidence] == [
        ("foreign-2", "wrong_tenant"),
    ]


@pytest.mark.asyncio
async def test_failed_participant_is_absent_not_agreeing() -> None:
    result = await _run(
        port=_port("contain", "contain", "escalate", fail=frozenset({"participant-c"})),
        evidence={},
        choice="contain",
        strategy=_three_participant_strategy(),
        resilient_participant_failures=True,
    )

    assert result.disagreement is not None
    assert result.disagreement.absent_participants == (("participant-c", "failed_or_timed_out"),)
    assert len(result.disagreement.positions) == 2


@pytest.mark.asyncio
async def test_exhausted_cost_budget_stops_the_council() -> None:
    result = await _run(
        port=_port("contain", "escalate"),
        evidence={},
        choice="contain",
        budget_ledger=InMemoryExecutionBudgetLedger(root_limits=RunBudget(max_cost_micros=0)),
    )

    assert result.deadlock_reason == CouncilDeadlockReasonCode.EXECUTION_BUDGET_EXHAUSTED


@pytest.mark.asyncio
async def test_composed_council_is_requested_by_the_host() -> None:
    council = compose_application_council(
        strategy=_two_participant_strategy(),
        work_port=_AgentPort("contain", "escalate"),
        concurrent_work_policy=_POLICY,
        disagreement_analyzer=_AgentAnalyzer(None),
        synthesizer=_AgentSynthesizer("contain"),
    )

    # The application Council deliberates agent results; its position key reads their answer.
    result = await council(deliberation_input=replace(_deliberation_input(), output_type=AgentExecutionResult))

    assert result.disposition == CouncilResolutionDisposition.DEADLOCK


def test_council_is_off_unless_declared() -> None:
    declared = {field.name: field.default for field in fields(ApplicationDecisionWiring)}

    assert declared["council"] is None


class _AgentPort:
    """Each participant answers as its own agent run with its own cost and confidence."""

    def __init__(self, a: str, b: str) -> None:
        self._answers = {"profile-a": ("agent-a", a, 0.1), "profile-b": ("agent-b", b, 0.9)}

    async def execute(self, request: ExecutionRequest) -> AgentExecutionResult:
        return _agent_result(*self._answers[str(request.inference_profile_id)])


def _agent_result(agent_id: str, answer: str, cost: float) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id=agent_id,
        run_id=f"run-{agent_id}",
        status=AgentExecutionStatus.COMPLETED,
        summary=answer,
        confidence=cost,
        cost=cost,
        duration_seconds=cost,
        used_tools=[agent_id],
    )


class _AgentAnalyzer:
    def __init__(self, evidenced: str | None) -> None:
        self._evidenced = evidenced

    def analyze(self, *, proposals) -> DecisionDisagreementArtifact:
        refs = tuple(proposal.proposal_ref for proposal in proposals)
        return decision_disagreement_artifact(
            proposal_refs=refs,
            positions=tuple(
                disagreement_position(
                    proposal_ref=proposal.proposal_ref,
                    summary=proposal.candidate.artifact.content.summary or "no answer",
                    evidence_refs=(
                        (EvidenceReferenceId("ev-agent"),)
                        if proposal.candidate.artifact.content.summary == self._evidenced
                        else ()
                    ),
                )
                for proposal in proposals
            ),
            conflicts=(disagreement_conflict(dimension="answer", proposal_refs=refs, summary="answers"),),
        )


class _AgentSynthesizer:
    def __init__(self, answer: str) -> None:
        self._answer = answer

    def synthesize(self, *, proposals, disagreement, round_state, synthesis_instruction):
        return CouncilSynthesisAttempt(
            disposition=CouncilSynthesisDisposition.RESOLVED,
            candidate=synthesis_candidate_from_proposals(
                identity=proposals[0].candidate.identity,
                artifact_kind=proposals[0].candidate.artifact.kind,
                payload=_agent_result("council", self._answer, 0.5),
                parent_proposals=proposals,
            ),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answers", "evidenced", "choice", "expected"),
    [
        (("contain", "contain"), None, "contain", CouncilResolutionDisposition.SYNTHESIZED),
        (("contain", "escalate"), "contain", "contain", CouncilResolutionDisposition.SYNTHESIZED),
        (("contain", "escalate"), None, "contain", CouncilResolutionDisposition.DEADLOCK),
        (("contain", "contain"), None, "escalate", CouncilResolutionDisposition.DEADLOCK),
        (("contain", "escalate"), "contain", "contain it later", CouncilResolutionDisposition.DEADLOCK),
        (("", ""), None, "", CouncilResolutionDisposition.DEADLOCK),
    ],
)
async def test_composed_council_compares_agent_answers_not_runs(
    answers: tuple[str, str],
    evidenced: str | None,
    choice: str,
    expected: CouncilResolutionDisposition,
) -> None:
    council = compose_application_council(
        strategy=_two_participant_strategy(),
        work_port=_AgentPort(*answers),
        concurrent_work_policy=_POLICY,
        disagreement_analyzer=_AgentAnalyzer(evidenced),
        synthesizer=_AgentSynthesizer(choice),
        admit_evidence=_admit_all,
    )

    result = await council(deliberation_input=replace(_deliberation_input(), output_type=AgentExecutionResult))

    assert result.disposition == expected
