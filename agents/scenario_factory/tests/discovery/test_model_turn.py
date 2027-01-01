# © Artur Czarnecki. All rights reserved.

"""The model turn: assumptions with the model named, and an answer that no model failure loses."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

import pytest
from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.contracts import DiscoveryModelUse
from agents.scenario_factory.discovery.assumptions import assist_turn
from agents.scenario_factory.discovery.interview import next_question, start_discovery, submit_answer
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.tests.adversarial.synthetic import credential
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse

from .conftest import HUMAN, NOW, ScriptedLLM

pytestmark = pytest.mark.unit

_SCOPE = SfxScope("tenant-a", "ws-a")
_ONE = '{"assumptions":[{"statement":"Invoices are PDF files.","confidence_bp":6000}]}'


class _UnreachableLLM(ScriptedLLM):
    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        raise TimeoutError(f"no reply to {messages[-1].content}")


def _open(problem):
    record = start_discovery(_SCOPE, problem, artifact_id="discovery-1", created_by=HUMAN, created_at=NOW)
    question = next_question(_SCOPE, problem, record)
    assert question is not None
    return record, question


@pytest.mark.parametrize(
    ("reply", "outcome", "count"),
    [(_ONE, "PROPOSED", 1), ('{"assumptions":[]}', "PROPOSED", 0), ("```json\n{}\n```", "INVALID_REPLY", 0)],
)
def test_the_turn_names_the_model_and_what_came_of_it(problem, reply, outcome, count):
    _, question = _open(problem)

    turn = assist_turn(ScriptedLLM(reply), problem, question, "answer")

    assert turn.use == DiscoveryModelUse(provider="scripted", model="scripted", outcome=outcome)
    assert len(turn.assumptions) == count


def test_a_failed_call_is_named_and_neither_prompt_nor_answer_is_logged(problem, caplog):
    _, question = _open(problem)

    with caplog.at_level(logging.WARNING):
        turn = assist_turn(_UnreachableLLM(), problem, question, "the private answer")

    assert (turn.use.outcome, turn.assumptions) == ("FAILED", ())
    assert "TimeoutError" in caplog.text
    assert "the private answer" not in caplog.text


def test_a_reply_that_writes_down_a_credential_is_not_taken(problem):
    _, question = _open(problem)
    reply = json.dumps({"assumptions": [{"statement": credential(), "confidence_bp": 6000}]})

    turn = assist_turn(ScriptedLLM(reply), problem, question, "answer")

    assert (turn.use.outcome, turn.assumptions) == ("INVALID_REPLY", ())


def test_a_turn_without_a_model_keeps_the_bytes_it_had_before(problem):
    record, question = _open(problem)

    answered = submit_answer(
        _SCOPE, problem, record, question_id=question.question_id, answer="a", answered_by=HUMAN, created_at=NOW
    )

    assert b"model_use" not in canonical_json_bytes(answered)
