# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Council → canonical Execution deliberation seam (DS-COUNCIL).

Hosts bounded multi-participant deliberation: parallel independent proposals,
structured disagreement, synthesis attempts, and typed deadlock outcomes.
Competing positions are resolved on admitted evidence only, never by vote count,
confidence or answer order.
Council does not finalize decisions, verify output, or import Nexus/providers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from intergrax.contracts.concurrent_execution_work import ConcurrentExecutionWorkPolicy
from intergrax.contracts.council_strategy import (
    CouncilDeadlockReasonCode,
    CouncilDeliberationInput,
    CouncilDeliberationResult,
    CouncilDisagreementAnalyzer,
    CouncilParticipantProposal,
    CouncilRoundState,
    CouncilStrategy,
    CouncilSynthesisDisposition,
    CouncilSynthesizer,
    council_deliberation_result_deadlock,
    council_deliberation_result_synthesized,
)
from intergrax.contracts.decision_context_visibility import (
    DeliberationContextId,
    ParticipantContextVisibilityPolicy,
    is_context_visible,
)
from intergrax.contracts.decision_disagreement import (
    DecisionDisagreementArtifact,
    UnresolvedQuestion,
    decision_disagreement_artifact,
    disagreement_position,
    unresolved_question,
)
from intergrax.contracts.decision_identity import DecisionIdentity, next_decision_version
from intergrax.contracts.decision_participants import (
    ParticipantBinding,
    ParticipantRoleDefinition,
)
from intergrax.contracts.decision_record import (
    CandidateDecision,
    DecisionArtifactKind,
    DecisionBranchId,
    DecisionProposalRef,
    candidate_decision,
    candidate_decision_ref,
    decision_lineage_ref,
    decision_proposal_ref_sort_key,
    decision_version_lineage,
    validate_decision_artifact_kind,
    validate_decision_branch_id,
)
from intergrax.contracts.evidence_claims import EvidenceReferenceId
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.execution.budget.ledger import ROOT_BUDGET_POOL_PARENT, ExecutionBudgetLedger
from intergrax.runtime.execution.concurrent_execution_work import (
    ConcurrentExecutionWorkDisposition,
    execute_concurrent_execution_work,
    execute_concurrent_execution_work_resilient,
)
from intergrax.runtime.execution.execution_work_port import ExecutionWorkPort
from intergrax.runtime.execution.request import ExecutionRequest

_UNTRUSTED_PEER_PROPOSAL_PREFIX = "[untrusted-participant-proposal]"
_UNTRUSTED_DISAGREEMENT_PREFIX = "[untrusted-disagreement-context]"
_UNCHECKED_EVIDENCE = "admissibility_not_checked"
_ABSENT_REASON = "failed_or_timed_out"
_UNDECLARED_AUTHORITY = "an authority the host has not declared"

# Returns why a reference is inadmissible for the Decision (scope, tenant, unknown, rejected), or None.
EvidenceAdmission = Callable[[DecisionIdentity, EvidenceReferenceId], str | None]


@dataclass(frozen=True, slots=True)
class MaterializedParticipantDeliberationInput:
    """Auditable participant input after context visibility materialization."""

    participant_id: str
    role_id: str
    trusted_instruction: str
    messages: tuple[ChatMessage, ...]
    visible_context_ids: tuple[DeliberationContextId, ...]


def participant_proposal_branch_id(participant_id: str) -> DecisionBranchId:
    """Deterministic proposal branch identity for one participant."""
    return validate_decision_branch_id(f"proposal-{participant_id}")


def _visibility_policy_for_role(
    strategy: CouncilStrategy,
    role_id: str,
) -> ParticipantContextVisibilityPolicy | None:
    for policy in strategy.visibility.policies:
        if policy.role_id == role_id:
            return policy
    return None


def _surface_messages_for_role[T](
    *,
    deliberation_input: CouncilDeliberationInput[T],
    policy: ParticipantContextVisibilityPolicy,
) -> tuple[tuple[ChatMessage, ...], tuple[DeliberationContextId, ...]]:
    visible_messages: list[ChatMessage] = []
    visible_ids: list[DeliberationContextId] = []
    for surface in deliberation_input.context_surfaces:
        if is_context_visible(policy, surface.context_id):
            visible_messages.extend(surface.messages)
            visible_ids.append(surface.context_id)
    return tuple(visible_messages), tuple(visible_ids)


def materialize_participant_deliberation_input[T](
    *,
    strategy: CouncilStrategy,
    deliberation_input: CouncilDeliberationInput[T],
    binding: ParticipantBinding,
    role_definition: ParticipantRoleDefinition,
    disagreement: DecisionDisagreementArtifact | None = None,
) -> MaterializedParticipantDeliberationInput:
    """Materialize one participant inference input honoring visibility policy."""
    policy = _visibility_policy_for_role(strategy, binding.role_id)
    if policy is None:
        raise ValueError(
            f"no visibility policy for participant role: {binding.role_id!r}",
        )
    context_messages, visible_ids = _surface_messages_for_role(
        deliberation_input=deliberation_input,
        policy=policy,
    )
    trusted_instruction = role_definition.instruction
    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=trusted_instruction),
    ]
    messages.extend(deliberation_input.task_messages)
    messages.extend(context_messages)
    if disagreement is not None:
        disagreement_summary = _format_disagreement_summary(disagreement)
        messages.append(
            ChatMessage(
                role="user",
                content=(f"{_UNTRUSTED_DISAGREEMENT_PREFIX}\n{disagreement_summary}"),
            ),
        )
    return MaterializedParticipantDeliberationInput(
        participant_id=binding.participant_id,
        role_id=binding.role_id,
        trusted_instruction=trusted_instruction,
        messages=tuple(messages),
        visible_context_ids=visible_ids,
    )


def _format_disagreement_summary(disagreement: DecisionDisagreementArtifact) -> str:
    conflict_lines = [f"{conflict.dimension}: {conflict.summary}" for conflict in disagreement.conflicts]
    question_lines = [question.question for question in disagreement.unresolved_questions]
    sections = ["conflicts:"] + conflict_lines
    if question_lines:
        sections.extend(["unresolved_questions:"] + question_lines)
    return "\n".join(sections)


def participant_inference_execution_request[T](
    *,
    materialized: MaterializedParticipantDeliberationInput,
    deliberation_input: CouncilDeliberationInput[T],
    binding: ParticipantBinding,
) -> ExecutionRequest[tuple[ChatMessage, ...], T]:
    """Build canonical inference ExecutionRequest for one Council participant."""
    return ExecutionRequest(
        input=materialized.messages,
        output_type=deliberation_input.output_type,
        inference_profile_id=binding.inference_profile_id,
    )


def _role_definition_for_binding(
    strategy: CouncilStrategy,
    binding: ParticipantBinding,
) -> ParticipantRoleDefinition:
    for role in strategy.participants.roles:
        if role.role_id == binding.role_id:
            return role
    raise ValueError(f"unknown role for participant binding: {binding.role_id!r}")


def _proposal_refs[T](
    proposals: tuple[CouncilParticipantProposal[T], ...],
) -> tuple[DecisionProposalRef, ...]:
    return tuple(proposal.proposal_ref for proposal in proposals)


def _build_participant_proposal[T](
    *,
    deliberation_input: CouncilDeliberationInput[T],
    binding: ParticipantBinding,
    payload: T,
    rationale_summary: str,
) -> CouncilParticipantProposal[T]:
    branch_id = participant_proposal_branch_id(binding.participant_id)
    lineage = decision_version_lineage(
        current=decision_lineage_ref(deliberation_input.identity.version, branch_id),
    )
    candidate = candidate_decision(
        identity=deliberation_input.identity,
        artifact_kind=deliberation_input.artifact_kind,
        payload=payload,
        lineage=lineage,
    )
    proposal_ref = candidate_decision_ref(candidate)
    return CouncilParticipantProposal(
        participant_id=binding.participant_id,
        role_id=binding.role_id,
        inference_profile_id=binding.inference_profile_id,
        proposal_ref=proposal_ref,
        candidate=candidate,
        rationale_summary=rationale_summary,
    )


@dataclass(frozen=True, slots=True)
class _Stance:
    """One participant position in one round, with its evidence already admitted or excluded."""

    round_number: int
    participant_id: str
    proposal_ref: DecisionProposalRef
    key: object  # position identity; None when the answer cannot be told apart
    summary: str
    evidence: tuple[EvidenceReferenceId, ...]
    admitted: tuple[EvidenceReferenceId, ...]
    excluded: tuple[tuple[EvidenceReferenceId, str], ...]


def _round_stances[T](
    *,
    identity: DecisionIdentity,
    round_number: int,
    proposals: tuple[CouncilParticipantProposal[T], ...],
    disagreement: DecisionDisagreementArtifact,
    admit_evidence: EvidenceAdmission | None,
    position_key: Callable[[T], object] | None,
) -> list[_Stance]:
    positions = {decision_proposal_ref_sort_key(position.proposal_ref): position for position in disagreement.positions}
    stances: list[_Stance] = []
    for proposal in proposals:
        position = positions.get(decision_proposal_ref_sort_key(proposal.proposal_ref))
        if position is None:
            raise ValueError(f"disagreement must keep a position for participant {proposal.participant_id!r}")
        admitted: list[EvidenceReferenceId] = []
        excluded: list[tuple[EvidenceReferenceId, str]] = []
        for evidence_ref in position.evidence_refs:
            reason = _UNCHECKED_EVIDENCE if admit_evidence is None else admit_evidence(identity, evidence_ref)
            if reason is None:
                admitted.append(evidence_ref)
            else:
                excluded.append((evidence_ref, reason))
        stances.append(
            _Stance(
                round_number=round_number,
                participant_id=proposal.participant_id,
                proposal_ref=proposal.proposal_ref,
                key=_position_key(proposal.candidate.artifact.content, position_key),
                summary=position.summary,
                evidence=position.evidence_refs,
                admitted=tuple(admitted),
                excluded=tuple(excluded),
            ),
        )
    return stances


def _position_key[T](payload: T, position_key: Callable[[T], object] | None) -> object:
    return payload if position_key is None else position_key(payload)


def _same_position(key: object, other: object) -> bool:
    """An answer without a key agrees with nothing, itself included."""
    return key is not None and other is not None and bool(key == other)


def _distinct_positions(stances: list[_Stance]) -> list[list[_Stance]]:
    positions: list[list[_Stance]] = []
    for stance in stances:
        for group in positions:
            if _same_position(group[0].key, stance.key):
                group.append(stance)
                break
        else:
            positions.append([stance])
    return positions


def _missing_evidence(positions: list[list[_Stance]]) -> str | None:
    """Why competing positions cannot be decided on evidence; None when exactly one is supported."""
    supported = [group for group in positions if any(stance.admitted for stance in group)]
    if not supported:
        return "admissible evidence for any of the competing positions"
    if len(supported) > 1:
        return "evidence that invalidates all but one of the evidenced positions"
    return None


def _evidence_justification(
    stances: list[_Stance],
    chosen: object,
) -> tuple[tuple[EvidenceReferenceId, ...], str | None]:
    """(justifying evidence, what is missing). The second item is None when the choice may stand.

    All rounds count, so a later convergence does not erase an earlier contrary position.
    """
    justifying = tuple(
        sorted({ref for stance in stances if _same_position(stance.key, chosen) for ref in stance.admitted}, key=str),
    )
    positions = _distinct_positions(stances)
    if len(positions) == 1:
        if not _same_position(positions[0][0].key, chosen):
            return (), "a synthesis that follows the only position taken"
        return justifying, None
    missing = _missing_evidence(positions)
    if missing is not None:
        return (), missing
    supported = next(group for group in positions if any(stance.admitted for stance in group))
    if not _same_position(supported[0].key, chosen):
        return (), "a synthesis that follows the only position with admissible evidence"
    return justifying, None


def _escalation_question[T](
    stances: list[_Stance],
    *,
    missing: str,
    escalation_authority: str | None,
) -> UnresolvedQuestion:
    conflicting = "; ".join(
        ", ".join(sorted({f"{stance.participant_id}: {stance.summary}" for stance in group}))
        for group in _distinct_positions(stances)
    )
    refs = {decision_proposal_ref_sort_key(stance.proposal_ref): stance.proposal_ref for stance in stances}
    return unresolved_question(
        question=(
            f"Escalation. Conflicting positions [{conflicting}]. Missing: {missing}. "
            f"May decide: {escalation_authority or _UNDECLARED_AUTHORITY}."
        ),
        related_proposal_refs=tuple(refs.values()),
        evidence_refs=tuple({ref for stance in stances for ref in stance.admitted}),
    )


def _recorded_disagreement[T](
    disagreement: DecisionDisagreementArtifact,
    *,
    stances: list[_Stance],
    absences: set[tuple[str, str]],
    justifying: tuple[EvidenceReferenceId, ...] = (),
    escalation: UnresolvedQuestion | None = None,
) -> DecisionDisagreementArtifact:
    """The analyzer's last artifact plus everything no later round or synthesis may drop."""
    refs = {decision_proposal_ref_sort_key(ref): ref for ref in disagreement.proposal_refs}
    latest: dict[tuple[str | int | None, ...], _Stance] = {}
    evidence: dict[tuple[str | int | None, ...], set[EvidenceReferenceId]] = {}
    for stance in stances:
        key = decision_proposal_ref_sort_key(stance.proposal_ref)
        refs.setdefault(key, stance.proposal_ref)
        latest[key] = stance
        evidence.setdefault(key, set()).update(stance.evidence)
    questions = {question.question: question for question in disagreement.unresolved_questions}
    notes: list[UnresolvedQuestion] = []
    for stance in stances:
        key = decision_proposal_ref_sort_key(stance.proposal_ref)
        if stance is not latest[key] and not _same_position(stance.key, latest[key].key):
            notes.append(
                unresolved_question(
                    question=(
                        f"Earlier position of {stance.participant_id} in round {stance.round_number}: {stance.summary}"
                    ),
                    related_proposal_refs=(stance.proposal_ref,),
                    evidence_refs=stance.evidence,
                ),
            )
        if not stance.evidence:
            notes.append(
                unresolved_question(
                    question=f"Position of {stance.participant_id} has no evidence reference.",
                    related_proposal_refs=(stance.proposal_ref,),
                ),
            )
    if escalation is not None:
        notes.append(escalation)
    for note in notes:
        questions.setdefault(note.question, note)
    artifact = decision_disagreement_artifact(
        proposal_refs=tuple(refs.values()),
        positions=tuple(
            disagreement_position(
                proposal_ref=stance.proposal_ref,
                summary=stance.summary,
                evidence_refs=tuple(evidence[key]),
            )
            for key, stance in latest.items()
        ),
        conflicts=disagreement.conflicts,
        unresolved_questions=tuple(questions.values()),
    )
    exclusions = {
        (str(stance.proposal_ref.lineage_ref.branch_id), str(ref), reason): (stance.proposal_ref, ref, reason)
        for stance in stances
        for ref, reason in stance.excluded
    }
    return replace(
        artifact,
        excluded_evidence=tuple(exclusions[key] for key in sorted(exclusions)),
        absent_participants=tuple(sorted(absences)),
        justifying_evidence_refs=justifying,
    )


def _execution_budget_allows_work(
    ledger: ExecutionBudgetLedger | None,
    identity: DecisionIdentity,
) -> bool:
    if ledger is None:
        return True
    # A decision created before its Execution exists is admitted against the Run root pool.
    execution_id = identity.execution.execution_id or ROOT_BUDGET_POOL_PARENT
    if ledger.cost_tracked() and ledger.cost_admission_error(execution_id) is not None:
        return False
    available = ledger.snapshot_root_available()
    limits = (
        available.max_input_tokens,
        available.max_output_tokens,
        available.max_total_tokens,
        available.max_llm_calls,
        available.max_tool_calls,
        available.max_rag_invocations,
        available.max_websearch_invocations,
        available.max_planner_iterations,
        available.max_replans,
    )
    for limit in limits:
        if limit is not None and limit <= 0:
            return False
    max_wall_time_seconds = available.max_wall_time_seconds
    if max_wall_time_seconds is not None and max_wall_time_seconds <= 0:
        return False
    return True


async def execute_parallel_participant_proposals[T](
    *,
    strategy: CouncilStrategy,
    deliberation_input: CouncilDeliberationInput[T],
    work_port: ExecutionWorkPort[tuple[ChatMessage, ...], T, T],
    concurrent_work_policy: ConcurrentExecutionWorkPolicy,
    disagreement: DecisionDisagreementArtifact | None = None,
) -> tuple[CouncilParticipantProposal[T], ...]:
    """Produce independent participant proposals concurrently via Execution work."""
    bindings = strategy.participants.participants
    materialized_inputs: list[MaterializedParticipantDeliberationInput] = []
    requests: list[ExecutionRequest[tuple[ChatMessage, ...], T]] = []
    for binding in bindings:
        role_definition = _role_definition_for_binding(strategy, binding)
        materialized = materialize_participant_deliberation_input(
            strategy=strategy,
            deliberation_input=deliberation_input,
            binding=binding,
            role_definition=role_definition,
            disagreement=disagreement,
        )
        materialized_inputs.append(materialized)
        requests.append(
            participant_inference_execution_request(
                materialized=materialized,
                deliberation_input=deliberation_input,
                binding=binding,
            ),
        )
    outputs = await execute_concurrent_execution_work(
        work_port,
        tuple(requests),
        policy=concurrent_work_policy,
    )
    proposals: list[CouncilParticipantProposal[T]] = []
    for binding, payload in zip(bindings, outputs, strict=True):
        proposals.append(
            _build_participant_proposal(
                deliberation_input=deliberation_input,
                binding=binding,
                payload=payload,
                rationale_summary="participant proposal produced",
            ),
        )
    return tuple(proposals)


async def execute_parallel_participant_proposals_resilient[T](
    *,
    strategy: CouncilStrategy,
    deliberation_input: CouncilDeliberationInput[T],
    work_port: ExecutionWorkPort[tuple[ChatMessage, ...], T, T],
    concurrent_work_policy: ConcurrentExecutionWorkPolicy,
    disagreement: DecisionDisagreementArtifact | None = None,
) -> tuple[CouncilParticipantProposal[T], ...]:
    """Produce proposals concurrently; omit failed participants instead of aborting."""
    bindings = strategy.participants.participants
    materialized_inputs: list[MaterializedParticipantDeliberationInput] = []
    requests: list[ExecutionRequest[tuple[ChatMessage, ...], T]] = []
    for binding in bindings:
        role_definition = _role_definition_for_binding(strategy, binding)
        materialized = materialize_participant_deliberation_input(
            strategy=strategy,
            deliberation_input=deliberation_input,
            binding=binding,
            role_definition=role_definition,
            disagreement=disagreement,
        )
        materialized_inputs.append(materialized)
        requests.append(
            participant_inference_execution_request(
                materialized=materialized,
                deliberation_input=deliberation_input,
                binding=binding,
            ),
        )
    outcomes = await execute_concurrent_execution_work_resilient(
        work_port,
        tuple(requests),
        policy=concurrent_work_policy,
    )
    proposals: list[CouncilParticipantProposal[T]] = []
    for binding, outcome in zip(bindings, outcomes, strict=True):
        if outcome.disposition is not ConcurrentExecutionWorkDisposition.SUCCEEDED:
            continue
        payload = outcome.result
        assert payload is not None
        proposals.append(
            _build_participant_proposal(
                deliberation_input=deliberation_input,
                binding=binding,
                payload=payload,
                rationale_summary="participant proposal produced",
            ),
        )
    return tuple(proposals)


def _same_decision_boundary(
    identity: DecisionIdentity,
    proposal_refs: tuple[DecisionProposalRef, ...],
) -> bool:
    for ref in proposal_refs:
        if ref.identity != identity:
            return False
    return True


async def execute_council_deliberation[T](
    *,
    strategy: CouncilStrategy,
    deliberation_input: CouncilDeliberationInput[T],
    work_port: ExecutionWorkPort[tuple[ChatMessage, ...], T, T],
    concurrent_work_policy: ConcurrentExecutionWorkPolicy,
    disagreement_analyzer: CouncilDisagreementAnalyzer[T],
    synthesizer: CouncilSynthesizer[T],
    budget_ledger: ExecutionBudgetLedger | None = None,
    resilient_participant_failures: bool = False,
    admit_evidence: EvidenceAdmission | None = None,
    escalation_authority: str | None = None,
    position_key: Callable[[T], object] | None = None,
) -> CouncilDeliberationResult[T]:
    """Run bounded Council deliberation and return one typed semantic result.

    Competing positions resolve only when admitted evidence supports exactly one of them and the
    synthesis follows it. Without ``admit_evidence`` no reference counts, so a conflict ends in a
    deadlock that carries the escalation to ``escalation_authority``.

    ``position_key`` says when two payloads are the same position (default: payload equality). It
    reads the answer only, never confidence, vote count or order; None means "cannot tell" and is
    never agreement. The synthesized payload is judged through the same key, not by its lineage.
    """
    max_rounds = strategy.round_policy.max_rounds
    minimum_successful = strategy.synthesis.failure_policy.minimum_successful_participants
    disagreement: DecisionDisagreementArtifact | None = None
    proposals: tuple[CouncilParticipantProposal[T], ...] = ()
    round_number = 0
    stances: list[_Stance] = []
    absences: set[tuple[str, str]] = set()

    def _record(
        justifying: tuple[EvidenceReferenceId, ...] = (),
        escalation: UnresolvedQuestion | None = None,
    ) -> DecisionDisagreementArtifact | None:
        if disagreement is None:
            return None
        return _recorded_disagreement(
            disagreement,
            stances=stances,
            absences=absences,
            justifying=justifying,
            escalation=escalation,
        )

    for round_index in range(max_rounds):
        round_number = round_index + 1
        if not _execution_budget_allows_work(budget_ledger, deliberation_input.identity):
            return council_deliberation_result_deadlock(
                result_payload_type=deliberation_input.output_type,
                proposal_refs=_proposal_refs(proposals),
                disagreement=_record(),
                rounds_used=round_number if round_number > 0 else 1,
                deadlock_reason=CouncilDeadlockReasonCode.EXECUTION_BUDGET_EXHAUSTED,
            )
        if resilient_participant_failures:
            proposals = await execute_parallel_participant_proposals_resilient(
                strategy=strategy,
                deliberation_input=deliberation_input,
                work_port=work_port,
                concurrent_work_policy=concurrent_work_policy,
                disagreement=disagreement if round_number > 1 else None,
            )
        else:
            proposals = await execute_parallel_participant_proposals(
                strategy=strategy,
                deliberation_input=deliberation_input,
                work_port=work_port,
                concurrent_work_policy=concurrent_work_policy,
                disagreement=disagreement if round_number > 1 else None,
            )
        present = {proposal.participant_id for proposal in proposals}
        absences.update(
            (binding.participant_id, _ABSENT_REASON)
            for binding in strategy.participants.participants
            if binding.participant_id not in present
        )
        if len(proposals) < minimum_successful:
            reason = (
                CouncilDeadlockReasonCode.INSUFFICIENT_PROPOSALS
                if len(proposals) < 2
                else CouncilDeadlockReasonCode.PARTICIPANT_FAILURE
            )
            return council_deliberation_result_deadlock(
                result_payload_type=deliberation_input.output_type,
                proposal_refs=_proposal_refs(proposals),
                disagreement=_record(),
                rounds_used=round_number,
                deadlock_reason=reason,
            )
        disagreement = disagreement_analyzer.analyze(proposals=proposals)
        if not _same_decision_boundary(deliberation_input.identity, disagreement.proposal_refs):
            raise ValueError("disagreement proposal refs must share decision boundary")
        stances.extend(
            _round_stances(
                identity=deliberation_input.identity,
                round_number=round_number,
                proposals=proposals,
                disagreement=disagreement,
                admit_evidence=admit_evidence,
                position_key=position_key,
            ),
        )
        round_state = CouncilRoundState(
            round_number=round_number,
            proposal_refs=_proposal_refs(proposals),
            disagreement=disagreement,
        )
        synthesis_attempt = synthesizer.synthesize(
            proposals=proposals,
            disagreement=disagreement,
            round_state=round_state,
            synthesis_instruction=strategy.synthesis.synthesis_instruction,
        )
        missing = "a synthesis of the positions"
        if synthesis_attempt.disposition == CouncilSynthesisDisposition.RESOLVED:
            if synthesis_attempt.candidate is None:
                raise ValueError("resolved synthesis attempt requires candidate")
            justifying, unjustified = _evidence_justification(
                stances,
                _position_key(synthesis_attempt.candidate.artifact.content, position_key),
            )
            if unjustified is None:
                resolved_record = _record(justifying=justifying)
                assert resolved_record is not None
                return council_deliberation_result_synthesized(
                    candidate=synthesis_attempt.candidate,
                    proposal_refs=_proposal_refs(proposals),
                    disagreement=resolved_record,
                    rounds_used=round_number,
                )
            missing = unjustified
        elif len(_distinct_positions(stances)) > 1:
            missing = _missing_evidence(_distinct_positions(stances)) or missing
        if round_number >= max_rounds:
            return council_deliberation_result_deadlock(
                result_payload_type=deliberation_input.output_type,
                proposal_refs=_proposal_refs(proposals),
                disagreement=_record(
                    escalation=_escalation_question(
                        stances,
                        missing=missing,
                        escalation_authority=escalation_authority,
                    ),
                ),
                rounds_used=round_number,
                deadlock_reason=CouncilDeadlockReasonCode.PERSISTENT_DISAGREEMENT,
            )

    raise ValueError("council deliberation completed without bounded outcome")


def synthesis_candidate_from_proposals[T](
    *,
    identity: DecisionIdentity,
    artifact_kind: DecisionArtifactKind,
    payload: T,
    parent_proposals: tuple[CouncilParticipantProposal[T], ...],
    branch_id: str = "synthesis",
) -> CandidateDecision[T]:
    """Build synthesis CandidateDecision with lineage parents from source proposals."""
    validate_decision_artifact_kind(artifact_kind)
    synthesis_version = next_decision_version(identity.version)
    synthesis_identity = DecisionIdentity(
        decision_id=identity.decision_id,
        version=synthesis_version,
        scope=identity.scope,
        tenant_id=identity.tenant_id,
        execution=identity.execution,
    )
    parents = tuple(proposal.candidate.lineage.current for proposal in parent_proposals)
    lineage = decision_version_lineage(
        current=decision_lineage_ref(
            synthesis_version,
            validate_decision_branch_id(branch_id),
        ),
        parents=parents,
    )
    return candidate_decision(
        identity=synthesis_identity,
        artifact_kind=artifact_kind,
        payload=payload,
        lineage=lineage,
    )


def untrusted_proposal_message_content(proposal_summary: str) -> str:
    """Format participant proposal content as untrusted deliberation data."""
    return f"{_UNTRUSTED_PEER_PROPOSAL_PREFIX}\n{proposal_summary}"
