# © Artur Czarnecki. All rights reserved.

"""AHS-W7-02: one Execution-owned root execution per scenario, how they are counted, and W1 refusal."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import count

import pytest
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search import canonical_execution_adapter
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    CanonicalAdasRootExecutionAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    W2_MAX_ROOT_EXECUTIONS,
    W2AggregateResourceLimits,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasRootExecutionRequest,
    AdasScenarioDispatch,
)
from intergrax.runtime.execution.identity_authority import default_execution_identity_authority
from intergrax.runtime.task.root_execution_port import (
    RootExecutionIdentity,
    RootExecutionOutcome,
    RootExecutionRequest,
    effective_configuration_digest,
    execution_id_for_run,
    run_id_bound_to_configuration,
)
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_canonical_execution_adapter import _request
from tests.unit.runtime.adaptive.agent_design_search.test_w1_audit_witnesses import run_lab
from tests.unit.runtime.adaptive.agent_design_search.test_w1_gap_closure import (
    DISTINCT_DATASET,
    ScenarioLabRootPort,
)

pytestmark = pytest.mark.unit

_SCENARIOS = tuple(AdasScenarioDispatch(f"s-{index}", f"input {index}") for index in range(3))


class _PerRequestPort:
    """Answers each request with its own bound identity; inputs in ``fail`` do not succeed."""

    def __init__(self, *, fail: tuple[str, ...] = (), unknown: tuple[str, ...] = ()) -> None:
        self.requests: list[RootExecutionRequest] = []
        self._fail = fail
        self._unknown = unknown
        self._nonces = count()

    async def execute(self, request: RootExecutionRequest) -> RootExecutionOutcome:
        self.requests.append(request)
        digest = effective_configuration_digest(request.effective_configuration)
        nonce = f"n{next(self._nonces)}"
        run_id = run_id_bound_to_configuration(digest, nonce)
        identity = RootExecutionIdentity(
            task_id=mint_task_id(),
            run_id=run_id,
            attempt_id=default_execution_identity_authority.mint_attempt_identity(),
            execution_id=execution_id_for_run(run_id),
            configuration_digest=digest,
            nonce=nonce,
        )
        failed = request.message in self._fail
        unknown = request.message in self._unknown
        return RootExecutionOutcome(
            identity=identity,
            succeeded=not failed,
            state="FAILED" if failed else "COMPLETED",
            answer=f"answer to {request.message}",
            tokens=None if unknown else 7,
            cost=None if unknown else 0.5,
            dispatched=True,
            failure_stage="run" if failed else None,
            failure_reason="boom" if failed else None,
            applied_configuration=dict(request.effective_configuration),
        )


def _scenario_request() -> AdasRootExecutionRequest:
    return replace(_request(), scenario_inputs=_SCENARIOS)


def _run(monkeypatch: pytest.MonkeyPatch, port: _PerRequestPort, request: AdasRootExecutionRequest):
    monkeypatch.setattr(canonical_execution_adapter, "is_production_root_execution_port", lambda _port: True)
    adapter = CanonicalAdasRootExecutionAdapter(port, agent_id="agent-1", user_id="user-1")  # type: ignore[arg-type]
    return asyncio.run(adapter.execute_root(request))


def test_each_scenario_is_its_own_bound_execution_with_a_share_of_the_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _PerRequestPort()
    result = _run(monkeypatch, port, _scenario_request())

    assert [item.message for item in port.requests] == [item.task_input for item in _SCENARIOS]
    assert [item.run_budget.max_total_tokens for item in port.requests] == [33, 33, 33]
    ids = [item.execution_id for item in result.scenario_outputs]
    assert len(set(ids)) == 3 and result.root_execution_ids == tuple(ids)
    assert result.execution_id not in ids
    assert [item.final_response for item in result.scenario_outputs] == [f"answer to input {i}" for i in range(3)]
    assert (result.succeeded, result.tokens_consumed, result.monetary_consumed) == (True, 21.0, 1.5)


def test_a_failed_scenario_fails_the_arm_after_every_scenario_was_dispatched(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _PerRequestPort(fail=("input 0",))
    result = _run(monkeypatch, port, _scenario_request())

    assert len(port.requests) == 3
    assert result.succeeded is False
    assert result.failure_reason is not None and "s-0" in result.failure_reason
    assert len(result.root_execution_ids) == 3


def test_one_unknown_measurement_makes_the_arm_total_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run(monkeypatch, _PerRequestPort(unknown=("input 1",)), _scenario_request())

    assert result.tokens_consumed is None
    assert result.monetary_consumed is None


def test_a_single_input_arm_is_one_execution_with_the_whole_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _PerRequestPort()
    result = _run(monkeypatch, port, _request())

    assert len(port.requests) == 1
    assert port.requests[0].run_budget.max_total_tokens == 100
    assert result.scenario_outputs == ()
    assert result.final_response == "answer to do it"
    assert result.effective_merge_strategy is MergeStrategy.LAST_WINS


class _BrokenPort(_PerRequestPort):
    """The port itself raises for the second scenario."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    async def execute(self, request):  # type: ignore[no-untyped-def]
        if request.message == "input 1":
            self.requests.append(request)
            raise self._error
        return await super().execute(request)


def test_a_scenario_that_raises_fails_the_arm_with_unknown_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _BrokenPort(ConnectionError("down"))
    result = _run(monkeypatch, port, _scenario_request())

    assert len(port.requests) == 3
    assert result.succeeded is False
    assert result.failure_reason == "s-1: ConnectionError"
    assert [item.succeeded for item in result.scenario_outputs] == [True, False, True]
    assert (result.tokens_consumed, result.monetary_consumed) == (None, None)


def test_a_cancelled_scenario_cancels_the_arm_and_dispatches_no_further_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = _BrokenPort(asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        _run(monkeypatch, port, _scenario_request())
    assert [item.message for item in port.requests] == ["input 0", "input 1"]


def _limits(executions: int) -> W2AggregateResourceLimits:
    return W2AggregateResourceLimits(
        max_root_executions=executions,
        aggregate_token_allowance=1.0,
        aggregate_monetary_allowance=1.0,
        deadline_at=datetime.now(UTC) + timedelta(hours=1),
    )


def test_the_execution_bound_holds_thirty_tasks_for_four_configurations() -> None:
    assert W2_MAX_ROOT_EXECUTIONS == 4 * 30
    assert _limits(W2_MAX_ROOT_EXECUTIONS).max_root_executions == 120
    with pytest.raises(ValueError):
        _limits(W2_MAX_ROOT_EXECUTIONS + 1)
    assert (
        W2AggregateResourceLimits(
            aggregate_token_allowance=1.0, aggregate_monetary_allowance=1.0, deadline_at=datetime.now(UTC)
        ).max_root_executions
        == 4
    )


class _PerScenarioPort(ScenarioLabRootPort):
    one_root_per_scenario = True


@pytest.mark.asyncio
async def test_a_w1_search_refuses_a_port_that_counts_more_than_one_root_per_arm() -> None:
    port = _PerScenarioPort()
    result, _, _ = await run_lab(port=port, evaluator=lab_evaluator(dataset=DISTINCT_DATASET), dataset=DISTINCT_DATASET)

    assert port.requests == []
    assert result.stop_reason is not None and "[eval_scenario_input_unbound]" in result.stop_reason
