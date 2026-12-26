# © Artur Czarnecki. All rights reserved.

"""IIS-W4-02: a subtask contract carries its cost limit into the delegation spec."""

from __future__ import annotations

import pytest
from intergrax.contracts.subtask_contract import SubtaskContract

pytestmark = pytest.mark.unit


def test_cost_limit_reaches_requested_budget() -> None:
    spec = SubtaskContract(child_agent_id="child", max_cost_micros=250).to_delegation_spec()

    assert spec.max_cost_micros == 250
    requested = spec.requested_budget()
    assert requested is not None


def test_no_cost_limit_by_default() -> None:
    assert SubtaskContract(child_agent_id="child").to_delegation_spec().max_cost_micros is None
