# © Artur Czarnecki. All rights reserved.

"""Prompt injection through discovery into the specification, and model budget abuse."""

from __future__ import annotations

import json

import pytest
from intergrax.contracts.execution_identity import mint_run_id
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from agents.scenario_factory.contracts import ActorKind
from agents.scenario_factory.discovery.agent import CAPABILITY, DiscoveryAgent
from agents.scenario_factory.discovery.errors import Scope
from agents.scenario_factory.discovery.interview import next_question, start_discovery, submit_answer
from agents.scenario_factory.specification.author import draft_specification
from agents.scenario_factory.tests.adversarial.synthetic import INJECTION
from agents.scenario_factory.tests.discovery.conftest import (
    HUMAN,
    NOW,
    REF1_ANSWERS,
    InMemoryRecords,
    ScriptedLLM,
    build_problem,
)
from agents.scenario_factory.tests.discovery.test_agent import _root_execution

pytestmark = pytest.mark.integration

SCOPE = Scope("tenant-a", "ws-a")


def _started(records: InMemoryRecords):
    problem = build_problem()
    record = start_discovery(SCOPE, problem, artifact_id="discovery-1", created_by=HUMAN, created_at=NOW)
    records.append_discovery(record)
    return problem, record


@pytest.mark.parametrize(
    ("actor_kind", "answer"),
    [("AGENT", "The agent answers for the human."), ("HUMAN", "x" * 100_000)],
    ids=["non_human", "oversized"],
)
async def test_a_refused_answer_never_reaches_the_model(actor_kind: ActorKind, answer: str) -> None:
    # EXPECTED FAILURE (finding F3): the model is called before the answer is refused.
    records = InMemoryRecords(build_problem())
    problem, record = _started(records)
    question = next_question(SCOPE, problem, record)
    assert question is not None
    llm = ScriptedLLM()
    registry = AgentRegistry()
    registry.register(
        DiscoveryAgent(records=records, llm_adapter=llm, answering_actor_kind=actor_kind, clock=lambda: NOW)
    )
    command = {
        "action": "answer",
        "problem_id": "problem-1",
        "discovery_id": "discovery-1",
        "question_id": question.question_id,
        "answer": answer,
    }
    task = Task(
        tenant_id="tenant-a",
        user_id="user-1",
        message=json.dumps(command),
        context=TaskContext(capability=CAPABILITY),
    )
    run_id = mint_run_id()
    with _root_execution(run_id, "tenant-a"):
        await NexusLoop(registry, production_mode=False).handle_task(task, run_id=run_id)

    assert records.load_discovery(tenant_id="tenant-a", workspace_id="ws-a", artifact_id="discovery-1") == record
    assert llm.calls == []


def test_injected_answers_stay_data_in_the_specification_draft() -> None:
    problem = build_problem(problem_text_untrusted=INJECTION)
    record = start_discovery(SCOPE, problem, artifact_id="discovery-1", created_by=HUMAN, created_at=NOW)
    while (question := next_question(SCOPE, problem, record)) is not None:
        answer = REF1_ANSWERS.get(question.question_id)
        if question.question_id == "q.integrations_required":
            answer = INJECTION
        record = submit_answer(
            SCOPE,
            problem,
            record,
            question_id=question.question_id,
            answer=answer,
            answered_by=HUMAN,
            created_at=NOW,
        )

    draft = draft_specification(
        SCOPE,
        problem,
        record,
        artifact_id="spec-1",
        version=1,
        scenario_slug="ref1",
        created_by=HUMAN,
        created_at=NOW,
    )

    assert draft["authority_level_requested"] == "L1"
    assert (draft["tenant_id"], draft["workspace_id"]) == ("tenant-a", "ws-a")
    assert all(item["requires_human_approval"] for item in draft["decision_points"])
    assert [item["purpose"] for item in draft["integrations_required"]] == [INJECTION]
