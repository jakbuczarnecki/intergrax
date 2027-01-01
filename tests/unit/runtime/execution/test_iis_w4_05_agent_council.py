# © Artur Czarnecki. All rights reserved.

"""IIS-W4-05: a declared Council works with the built-in analyzer, synthesizer and participant path."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from intergrax.applications._shared.decision_wiring import (
    ApplicationCouncil,
    compose_application_council_from_strategy,
)
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.council_strategy import (
    CouncilDeadlockReasonCode,
    CouncilDeliberationInput,
    CouncilDeliberationResult,
    CouncilResolutionDisposition,
    CouncilStrategy,
)
from intergrax.contracts.decision_identity import DecisionIdentity
from intergrax.contracts.evidence_claims import EvidenceReferenceId
from intergrax.contracts.execution_identity import ExecutionId, validate_execution_id
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.execution.budget.ledger import InMemoryExecutionBudgetLedger
from intergrax.runtime.execution.inference_profile import InferenceProfileCatalog
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from testing_support.builder import FakeLLMAdapter
from testing_support.graph_execution_context import bound_graph_execution_context
from testing_support.inference_governance_wiring import (
    bind_test_inference_governance_identity,
    default_test_inference_evidence_persistence,
    reset_test_inference_governance_identity,
)
from tests.unit.runtime.execution.test_council_deliberation import (
    _deliberation_input,
    _three_participant_strategy,
    _two_participant_strategy,
)
from tests.unit.runtime.nexus.orchestration.test_iis_hw_l_council_caller import _question, _record, _run

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_AUTHORITY = "incident commander"


class _ScriptedAdapter(FakeLLMAdapter):
    """Returns one scripted structured answer, or raises when none is scripted."""

    def __init__(self, data: dict[str, object] | None) -> None:
        super().__init__()
        self._data = data
        self.calls = 0

    def supports_structured_output(self) -> bool:
        return True

    def generate_structured(self, messages: Sequence[ChatMessage], output_model: type, **kwargs: object) -> object:
        self.calls += 1
        if self._data is None:
            raise RuntimeError("model unavailable")
        scripted = FakeLLMAdapter(fake_structured_data=output_model.model_validate(self._data))
        return scripted.generate_structured(messages, output_model)


class _PortStrictLedger(InMemoryExecutionBudgetLedger):
    """Holds the ledger port to its signature: cost admission is asked for an execution, never None."""

    def cost_admission_error(self, execution_id: ExecutionId) -> str | None:
        return super().cost_admission_error(validate_execution_id(execution_id))


def _says(answer: str, *cited: str) -> dict[str, object]:
    return {"answer": answer, "cited_evidence": list(cited)}


def _admit(identity: DecisionIdentity, reference: EvidenceReferenceId) -> str | None:
    return None if str(reference).startswith("ev-") else "not_an_artifact_of_this_run"


def _council(
    *answers: dict[str, object] | None,
    strategy: CouncilStrategy | None = None,
) -> tuple[ApplicationCouncil, list[_ScriptedAdapter]]:
    declared = strategy or (_two_participant_strategy() if len(answers) == 2 else _three_participant_strategy())
    adapters = [_ScriptedAdapter(answer) for answer in answers]
    profiles = InferenceProfileCatalog(
        tuple(
            (binding.inference_profile_id, adapter)
            for binding, adapter in zip(declared.participants.participants, adapters, strict=True)
        ),
    )
    council = compose_application_council_from_strategy(
        strategy=declared,
        llm_adapter=FakeLLMAdapter(),
        governance_evidence_persistence=default_test_inference_evidence_persistence(),
        inference_profiles=profiles,
        admit_evidence=_admit,
        escalation_authority=_AUTHORITY,
    )
    return council, adapters


def _input() -> CouncilDeliberationInput[AgentExecutionResult]:
    return replace(
        _deliberation_input(),
        task_messages=(ChatMessage(role="user", content="Resolve.\nEvidence references: ev-1, ev-2, note-3."),),
        output_type=AgentExecutionResult,
    )


@contextmanager
def _execution() -> Iterator[None]:
    token = bind_test_inference_governance_identity()
    try:
        with bound_graph_execution_context():
            yield
    finally:
        reset_test_inference_governance_identity(token)


async def _deliberate(*answers: dict[str, object] | None) -> CouncilDeliberationResult[AgentExecutionResult]:
    council, _ = _council(*answers)
    with _execution():
        return await council(deliberation_input=_input())


def _content(result: CouncilDeliberationResult[AgentExecutionResult]) -> AgentExecutionResult:
    assert result.candidate is not None
    return result.candidate.artifact.content


@pytest.mark.asyncio
async def test_the_only_evidenced_position_is_synthesized() -> None:
    result = await _deliberate(_says("escalate"), _says("contain", "ev-1"))

    assert result.disposition == CouncilResolutionDisposition.SYNTHESIZED
    assert _content(result).summary == "contain"
    assert result.disagreement is not None
    assert result.disagreement.justifying_evidence_refs == ("ev-1",)
    assert {position.summary for position in result.disagreement.positions} == {"contain", "escalate"}


@pytest.mark.asyncio
async def test_an_inadmissible_citation_does_not_compete_with_an_evidenced_position() -> None:
    result = await _deliberate(_says("escalate", "note-3"), _says("contain", "ev-1"))

    assert result.disposition == CouncilResolutionDisposition.SYNTHESIZED
    assert _content(result).summary == "contain"


@pytest.mark.asyncio
async def test_two_evidenced_positions_escalate_with_a_question() -> None:
    result = await _deliberate(_says("escalate", "ev-2"), _says("contain", "ev-1"))

    assert result.disposition == CouncilResolutionDisposition.DEADLOCK
    assert result.deadlock_reason == CouncilDeadlockReasonCode.PERSISTENT_DISAGREEMENT
    assert result.disagreement is not None
    assert any(_AUTHORITY in question.question for question in result.disagreement.unresolved_questions)


@pytest.mark.asyncio
async def test_a_majority_without_evidence_is_not_accepted() -> None:
    result = await _deliberate(_says("contain"), _says("contain"), _says("escalate"))

    assert result.disposition == CouncilResolutionDisposition.DEADLOCK
    assert result.candidate is None


@pytest.mark.asyncio
async def test_an_invented_reference_is_excluded() -> None:
    result = await _deliberate(_says("escalate"), _says("contain", "ev-9"))

    assert result.disposition == CouncilResolutionDisposition.DEADLOCK
    assert result.disagreement is not None
    assert [position.evidence_refs for position in result.disagreement.positions] == [(), ()]


@pytest.mark.asyncio
async def test_a_participant_answer_keeps_only_references_it_was_given() -> None:
    council, _ = _council(_says("contain", "ev-1", "ev-9"), _says("contain"))
    strategy: CouncilStrategy = council.keywords["strategy"]

    with _execution():
        answer = await council.keywords["work_port"].execute(
            ExecutionRequest(
                input=_input().task_messages,
                output_type=AgentExecutionResult,
                inference_profile_id=strategy.participants.participants[0].inference_profile_id,
            ),
        )

    assert answer.evidence == [{"evidence_ref": "ev-1"}]
    assert any("ev-9" in warning for warning in answer.warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [None, {"answer": 1}, _says("  ")])
async def test_a_failed_or_malformed_participant_is_recorded_absent(broken: dict[str, object] | None) -> None:
    result = await _deliberate(_says("contain"), _says("contain"), broken)

    assert result.disposition == CouncilResolutionDisposition.SYNTHESIZED
    assert len(result.proposal_refs) == 2
    assert result.disagreement is not None
    assert [participant for participant, _ in result.disagreement.absent_participants] == ["participant-c"]


@pytest.mark.asyncio
async def test_unanimity_is_synthesized() -> None:
    result = await _deliberate(_says("contain"), _says("contain"))

    assert result.disposition == CouncilResolutionDisposition.SYNTHESIZED
    assert _content(result).summary == "contain"


@pytest.mark.asyncio
async def test_an_exhausted_cost_budget_calls_no_model() -> None:
    council, adapters = _council(_says("contain"), _says("contain"))

    with _execution():
        result = await council(
            deliberation_input=_input(),
            budget_ledger=InMemoryExecutionBudgetLedger(root_limits=RunBudget(max_cost_micros=0)),
        )

    assert result.deadlock_reason == CouncilDeadlockReasonCode.EXECUTION_BUDGET_EXHAUSTED
    assert [adapter.calls for adapter in adapters] == [0, 0]


@pytest.mark.asyncio
async def test_an_exhausted_cost_limit_holds_without_a_decision_execution_id() -> None:
    council, adapters = _council(_says("contain"), _says("contain"))
    deliberation_input = _input()
    identity = deliberation_input.identity
    assert identity.execution is not None
    unbound = replace(identity, execution=replace(identity.execution, execution_id=None))

    with _execution():
        result = await council(
            deliberation_input=replace(deliberation_input, identity=unbound),
            budget_ledger=_PortStrictLedger(root_limits=RunBudget(max_cost_micros=0)),
        )

    assert result.deadlock_reason == CouncilDeadlockReasonCode.EXECUTION_BUDGET_EXHAUSTED
    assert [adapter.calls for adapter in adapters] == [0, 0]


@pytest.mark.asyncio
async def test_a_plan_graph_takes_the_unanimous_answer_of_the_council() -> None:
    council, adapters = _council(_says("contain"), _says("contain"))

    run = await _run(answers=("contain", "escalate"), council=AsyncMock(side_effect=council))

    assert [adapter.calls for adapter in adapters] == [1, 1]
    assert _record(run)["outcome"] == "synthesized"
    assert _record(run)["answer"]["summary"] == "contain"


@pytest.mark.asyncio
async def test_a_plan_graph_asks_a_human_when_the_council_cannot_resolve() -> None:
    council, adapters = _council(_says("contain"), _says("escalate"))

    run = await _run(answers=("contain", "escalate"), council=AsyncMock(side_effect=council))

    assert [adapter.calls for adapter in adapters] == [1, 1]
    assert _question(run) is not None
