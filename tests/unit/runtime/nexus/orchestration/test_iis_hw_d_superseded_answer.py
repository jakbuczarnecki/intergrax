# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: the graph phase refuses an answer given for a superseded plan revision."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_decision import HumanRequest
from intergrax.runtime.human.escalation import bind_to_plan_revision
from intergrax.runtime.nexus.orchestration.graph_runner import NexusGraphRunner

pytestmark = pytest.mark.unit


def _task(request_id: str) -> SimpleNamespace:
    request = bind_to_plan_revision(HumanRequest(request_id="req-1", prompt="approve?"), plan_id="p", revision=1)
    governance = SimpleNamespace(
        hitl_resolution=SimpleNamespace(human_request_id=request_id),
        human_request=request,
    )
    return SimpleNamespace(runtime=SimpleNamespace(governance=governance), sync_metadata=lambda: None)


def test_answer_for_an_earlier_revision_is_refused() -> None:
    plan = SimpleNamespace(plan_id="p", revision=2)

    assert NexusGraphRunner._superseded_answer(_task("req-1"), plan) is not None


def test_matching_answer_is_checked_once() -> None:
    task = _task("req-1")

    assert NexusGraphRunner._superseded_answer(task, SimpleNamespace(plan_id="p", revision=1)) is None
    assert NexusGraphRunner._superseded_answer(task, SimpleNamespace(plan_id="p", revision=2)) is None


def test_answer_to_another_request_is_not_judged() -> None:
    plan = SimpleNamespace(plan_id="p", revision=2)

    assert NexusGraphRunner._superseded_answer(_task("req-other"), plan) is None
