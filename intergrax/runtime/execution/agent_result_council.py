# © Artur Czarnecki. All rights reserved.

"""Bind the existing Council to host ports for agent answers.

Also holds the deterministic analyzer and synthesizer for ``AgentExecutionResult`` and the participant
work port over the canonical structured inference path (IIS-W4-05). None of them judges who is right.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from functools import partial

from pydantic import BaseModel, ConfigDict

from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.concurrent_execution_work import ConcurrentExecutionWorkPolicy
from intergrax.contracts.council_strategy import (
    CouncilDeliberationResult,
    CouncilDisagreementAnalyzer,
    CouncilParticipantProposal,
    CouncilRoundState,
    CouncilStrategy,
    CouncilSynthesisAttempt,
    CouncilSynthesisDisposition,
    CouncilSynthesizer,
)
from intergrax.contracts.decision_disagreement import (
    DecisionDisagreementArtifact,
    decision_disagreement_artifact,
    disagreement_conflict,
    disagreement_position,
)
from intergrax.contracts.execution_identity import require_active_execution_identity
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.execution.council_deliberation import (
    EvidenceAdmission,
    execute_council_deliberation,
    same_position,
    synthesis_candidate_from_proposals,
)
from intergrax.runtime.execution.execution_work_port import ExecutionWorkPort
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.result import ExecutionResult
from intergrax.runtime.nexus.orchestration.graph_runner import (
    agent_result_evidence_refs,
    agent_result_position_key,
)

PositionKey = Callable[[AgentExecutionResult], object]

PARTICIPANT_AGENT_ID = "council.participant"
_CITATION_INSTRUCTION = (
    "State your conclusion in `answer` as briefly and directly as possible. In `cited_evidence` list only "
    "evidence references that appear in these messages and support the answer; leave it empty if none does."
)
_REFERENCE_TOKEN = re.compile(r"[^\s,;()\[\]{}<>\"'`]+")


class _ParticipantAnswer(BaseModel):
    """Structured output asked from the model; anything else fails the participant."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    cited_evidence: list[str]


def _given_references(messages: tuple[ChatMessage, ...]) -> set[str]:
    return {token.rstrip(".:") for message in messages for token in _REFERENCE_TOKEN.findall(message.content or "")}


class _InferenceParticipantPort:
    """One participant answer: a child Execution on the structured inference path, without tools."""

    def __init__(
        self,
        work_port: ExecutionWorkPort[tuple[ChatMessage, ...], _ParticipantAnswer, ExecutionResult[_ParticipantAnswer]],
    ) -> None:
        self._work_port = work_port

    async def execute(
        self,
        request: ExecutionRequest[tuple[ChatMessage, ...], AgentExecutionResult],
    ) -> AgentExecutionResult:
        run_id, _ = require_active_execution_identity()
        messages = (
            *request.input[:1],
            ChatMessage(role="system", content=_CITATION_INSTRUCTION),
            *request.input[1:],
        )
        completed = await self._work_port.execute(
            ExecutionRequest(
                input=messages,
                output_type=_ParticipantAnswer,
                inference_profile_id=request.inference_profile_id,
            ),
        )
        output = completed.output
        if not isinstance(output, _ParticipantAnswer) or not output.answer.strip():
            raise ValueError("Council participant returned no usable structured answer")
        given = _given_references(request.input)
        cited = sorted({reference.strip() for reference in output.cited_evidence if reference.strip()})
        return AgentExecutionResult(
            agent_id=PARTICIPANT_AGENT_ID,
            run_id=str(run_id),
            status=AgentExecutionStatus.COMPLETED,
            summary=output.answer.strip(),
            evidence=[{"evidence_ref": reference} for reference in cited if reference in given],
            warnings=[f"excluded a reference it was not given: {ref}" for ref in cited if ref not in given],
        )


def inference_participant_work_port(
    work_port: ExecutionWorkPort[tuple[ChatMessage, ...], _ParticipantAnswer, ExecutionResult[_ParticipantAnswer]],
) -> ExecutionWorkPort[tuple[ChatMessage, ...], AgentExecutionResult, AgentExecutionResult]:
    """Participant port over a child-work port whose delegate is the governed inference executor."""
    return _InferenceParticipantPort(work_port)


def _grouped_by_position(
    proposals: tuple[CouncilParticipantProposal[AgentExecutionResult], ...],
    position_key: PositionKey,
) -> list[tuple[object, list[CouncilParticipantProposal[AgentExecutionResult]]]]:
    groups: list[tuple[object, list[CouncilParticipantProposal[AgentExecutionResult]]]] = []
    for proposal in proposals:
        key = position_key(proposal.candidate.artifact.content)
        for group_key, members in groups:
            if same_position(group_key, key):
                members.append(proposal)
                break
        else:
            groups.append((key, [proposal]))
    return groups


class _AgentResultDisagreementAnalyzer:
    def __init__(self, position_key: PositionKey) -> None:
        self._position_key = position_key

    def analyze(
        self,
        *,
        proposals: tuple[CouncilParticipantProposal[AgentExecutionResult], ...],
    ) -> DecisionDisagreementArtifact:
        refs = tuple(proposal.proposal_ref for proposal in proposals)
        groups = _grouped_by_position(proposals, self._position_key)
        agreed = len(groups) == 1 and groups[0][0] is not None
        # The artifact requires one conflict entry, so agreement is stated as such.
        conflict = disagreement_conflict(
            dimension="answer",
            proposal_refs=refs,
            summary=(
                "no difference between the positions"
                if agreed
                else "participants hold different or incomparable answers"
            ),
        )
        return decision_disagreement_artifact(
            proposal_refs=refs,
            positions=tuple(
                disagreement_position(
                    proposal_ref=proposal.proposal_ref,
                    summary=proposal.candidate.artifact.content.summary.strip() or "no answer",
                    evidence_refs=agent_result_evidence_refs(proposal.candidate.artifact.content),
                )
                for proposal in proposals
            ),
            conflicts=(conflict,),
        )


class _AgentResultSynthesizer:
    """Returns the one position everybody holds or the only evidenced one; never counts votes."""

    def __init__(self, admit_evidence: EvidenceAdmission | None, position_key: PositionKey) -> None:
        self._admit_evidence = admit_evidence
        self._position_key = position_key

    def synthesize(
        self,
        *,
        proposals: tuple[CouncilParticipantProposal[AgentExecutionResult], ...],
        disagreement: DecisionDisagreementArtifact,
        round_state: CouncilRoundState,
        synthesis_instruction: str,
    ) -> CouncilSynthesisAttempt[AgentExecutionResult]:
        identity = proposals[0].candidate.identity
        admit = self._admit_evidence

        def _evidenced(proposal: CouncilParticipantProposal[AgentExecutionResult]) -> bool:
            # The same admission the deliberation loop applies: a cited reference alone supports nothing.
            if admit is None:
                return False
            references = agent_result_evidence_refs(proposal.candidate.artifact.content)
            return any(admit(identity, reference) is None for reference in references)

        groups = _grouped_by_position(proposals, self._position_key)
        if len(groups) > 1:
            groups = [group for group in groups if any(_evidenced(member) for member in group[1])]
        if len(groups) != 1 or groups[0][0] is None:
            return CouncilSynthesisAttempt(disposition=CouncilSynthesisDisposition.UNRESOLVED_CONFLICT)
        chosen = min(groups[0][1], key=lambda member: (not _evidenced(member), str(member.participant_id)))
        return CouncilSynthesisAttempt(
            disposition=CouncilSynthesisDisposition.RESOLVED,
            candidate=synthesis_candidate_from_proposals(
                identity=identity,
                artifact_kind=chosen.candidate.artifact.kind,
                payload=chosen.candidate.artifact.content,
                parent_proposals=proposals,
            ),
        )


def bind_agent_result_council(
    *,
    strategy: CouncilStrategy,
    work_port: ExecutionWorkPort[tuple[ChatMessage, ...], AgentExecutionResult, AgentExecutionResult],
    concurrent_work_policy: ConcurrentExecutionWorkPolicy,
    disagreement_analyzer: CouncilDisagreementAnalyzer[AgentExecutionResult] | None = None,
    synthesizer: CouncilSynthesizer[AgentExecutionResult] | None = None,
    admit_evidence: EvidenceAdmission | None = None,
    escalation_authority: str | None = None,
    position_key: PositionKey | None = None,
) -> Callable[..., Awaitable[CouncilDeliberationResult[AgentExecutionResult]]]:
    """``position_key`` defaults to the agent answer key; failed participants are recorded as absent."""
    key = agent_result_position_key if position_key is None else position_key
    return partial(
        execute_council_deliberation,
        strategy=strategy,
        work_port=work_port,
        concurrent_work_policy=concurrent_work_policy,
        disagreement_analyzer=(
            _AgentResultDisagreementAnalyzer(key) if disagreement_analyzer is None else disagreement_analyzer
        ),
        synthesizer=_AgentResultSynthesizer(admit_evidence, key) if synthesizer is None else synthesizer,
        resilient_participant_failures=True,
        admit_evidence=admit_evidence,
        escalation_authority=escalation_authority,
        position_key=key,
    )
