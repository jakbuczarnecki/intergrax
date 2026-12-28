# © Artur Czarnecki. All rights reserved.

"""The stable codes of a failed case: recorded, shown, and absent from records written before."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.agents.acp_budget_enforcement_bridge import AcpBudgetExceededError
from intergrax.contracts.acp_budget_enforcement import BudgetScope, HardBudgetViolation
from intergrax.runtime.task.task_state import TaskState

from agents.scenario_factory import contracts as c
from agents.scenario_factory.execution import CodedSandboxFailure, SandboxRunResult

from . import support
from .support import Runtime, World, build_world

# A run result as written before ``failure`` existed: its bytes and digest must stay.
_DIGEST = "sha256:" + "a" * 64
_OLD_DIGEST = "sha256:d2f38629a11c47e21eac7d953b7739052961081afb17a94e29467e27fa3f1b19"
_VIOLATION = HardBudgetViolation(scope=BudgetScope.AGENT, tokens_total=2, tokens_limit=1, limit_source="test")
_OLD_OBSERVATION = {"case_id": "c-1", "status": "FAILED", "output_json": None, "evidence_refs": []}


class _ChildFailed(CodedSandboxFailure, RuntimeError):
    def __init__(self, detail_code: str = "") -> None:
        super().__init__("text of the exception that no record may hold")
        self.code, self.detail_code = "sfx.sandbox.child_error", detail_code


@pytest.fixture()
def world() -> Iterator[World]:
    with tempfile.TemporaryDirectory() as directory:
        yield build_world(Path(directory).resolve())


@pytest.fixture()
def runtime(monkeypatch: pytest.MonkeyPatch) -> Runtime:
    double = Runtime()
    monkeypatch.setattr(support, "execute_scenario_task", double.execute)
    return double


@pytest.mark.parametrize(
    ("error", "failure"),
    [
        (
            _ChildFailed("context_budget_exceeded: input_too_large"),
            {"code": "sfx.sandbox.child_error", "detail_code": "context_budget_exceeded: input_too_large"},
        ),
        (_ChildFailed(), {"code": "sfx.sandbox.child_error"}),
        (_ChildFailed("Not a code: user text"), {"code": "sfx.sandbox.child_error"}),
        (RuntimeError("boom"), {"code": "sfx.execution.error"}),
    ],
)
async def test_a_failed_case_states_codes_and_nothing_else(
    world: World, runtime: Runtime, error: BaseException, failure: dict[str, str] | None
) -> None:
    first = world.order.test_plan.test_cases[0].test_id
    runtime.behaviour[first] = error
    result = await world.run()
    observed = {item.case_id: item for item in result.observations}[first]
    assert observed.status == "FAILED"
    assert observed.model_dump(mode="json").get("failure") == failure
    assert "text of the exception" not in result.model_dump_json()
    assert result.verify_digest() is result


@pytest.mark.parametrize(
    ("behaviour", "code"),
    [
        (AcpBudgetExceededError(_VIOLATION), "sfx.execution.budget_exceeded"),
        (PermissionError("egress"), "sfx.execution.policy_refused"),
        (TimeoutError("slow"), "sfx.execution.environment_timeout"),
        (ConnectionError("down"), "sfx.execution.environment_error"),
        (TaskState.WAITING_FOR_HUMAN, "sfx.execution.task_waiting_for_human"),
        (TaskState.FAILED, "sfx.execution.task_failed"),
    ],
)
async def test_every_branch_of_a_case_states_its_own_code(
    world: World, runtime: Runtime, behaviour: object, code: str
) -> None:
    first = world.order.test_plan.test_cases[0].test_id
    runtime.behaviour[first] = behaviour
    result = await world.run()
    observed = {item.case_id: item for item in result.observations}[first]
    assert observed.failure is not None
    assert observed.failure.code == code


def test_the_cause_is_the_most_specific_code() -> None:
    assert c.CaseFailure(code="sfx.sandbox.child_error").cause == "sfx.sandbox.child_error"
    detailed = c.CaseFailure(code="sfx.sandbox.child_error", detail_code="context_budget_exceeded: input_too_large")
    assert detailed.cause == "input_too_large"


def test_a_record_written_before_the_field_loads_with_its_digest() -> None:
    old = SandboxRunResult.sealed(
        run_id="run-1",
        tenant_id="t",
        workspace_id="w",
        scenario_id="s",
        blueprint_digest=_DIGEST,
        test_plan_ref={
            "schema_id": "sfx.scenario_test_plan.v1",
            "artifact_id": "plan",
            "version": 1,
            "canonical_digest": _DIGEST,
        },
        test_plan_digest=_DIGEST,
        package_tree_digest=_DIGEST,
        sandbox_profile_digest=_DIGEST,
        result_label=None,
        code_verdict="FAILED",
        blocked_reason=None,
        observations=(_OLD_OBSERVATION,),
        evidence_refs=(),
    )
    assert old.canonical_digest == _OLD_DIGEST
    loaded = SandboxRunResult.model_validate_json(json.dumps(old.model_dump(mode="json")))
    assert loaded.observations[0].failure is None
    assert loaded.verify_digest().model_dump(mode="json")["observations"] == [_OLD_OBSERVATION]


def test_a_report_test_result_without_a_failure_keeps_its_old_form() -> None:
    old = {"test_id": "c-1", "status": "FAIL", "evidence_ref": None}
    assert c.TestResult.model_validate(old).model_dump(mode="json") == old
    coded = {**old, "failure": {"code": "sfx.sandbox.child_error"}}
    assert c.TestResult.model_validate(coded).model_dump(mode="json") == coded
