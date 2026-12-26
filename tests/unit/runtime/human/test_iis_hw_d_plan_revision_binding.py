# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: a human answer is bound to the plan revision it was asked about."""

from __future__ import annotations

import pytest
from intergrax.contracts.agent_decision import HumanRequest
from intergrax.runtime.human.escalation import (
    bind_to_plan_revision,
    superseded_plan_violation,
    without_plan_binding,
)

pytestmark = pytest.mark.unit


def _request() -> HumanRequest:
    return HumanRequest(request_id="req-1", prompt="approve?", context_artifacts=["run:run-1"])


def test_same_revision_is_accepted() -> None:
    bound = bind_to_plan_revision(_request(), plan_id="plan-1", revision=1)

    assert superseded_plan_violation(bound, plan_id="plan-1", revision=1) is None


def test_later_revision_of_the_plan_is_refused() -> None:
    bound = bind_to_plan_revision(_request(), plan_id="plan-1", revision=1)

    assert superseded_plan_violation(bound, plan_id="plan-1", revision=2) is not None


def test_binding_is_replaced_and_removable() -> None:
    bound = bind_to_plan_revision(
        bind_to_plan_revision(_request(), plan_id="plan-1", revision=1),
        plan_id="plan-1",
        revision=2,
    )

    assert bound.context_artifacts == ["run:run-1", "plan:plan-1@2"]
    assert without_plan_binding(bound).context_artifacts == ["run:run-1"]


def test_unbound_request_is_not_refused() -> None:
    assert superseded_plan_violation(_request(), plan_id="plan-1", revision=3) is None
