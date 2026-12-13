# © Artur Czarnecki. All rights reserved.

"""AHS-XP-01: the ADAS adapter over the Execution-owned port maps outcomes and refuses a broken identity binding."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import pytest
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search import canonical_execution_adapter
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    CanonicalAdasRootExecutionAdapter,
    adas_effective_configuration,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionRequest
from intergrax.runtime.execution.identity_authority import default_execution_identity_authority
from intergrax.runtime.task.root_execution_port import (
    RootExecutionIdentity,
    RootExecutionOutcome,
    RootExecutionRequest,
    effective_configuration_digest,
    execution_id_for_run,
    run_id_bound_to_configuration,
)

_CONFIGURATION: dict[str, object] = {"merge_strategy": MergeStrategy.LAST_WINS.value}


class _CannedPort:
    """Collaborator of the adapter: returns one prepared outcome and records the request it was given."""

    def __init__(self, outcome: RootExecutionOutcome) -> None:
        self.outcome = outcome
        self.requests: list[RootExecutionRequest] = []

    async def execute(self, request: RootExecutionRequest) -> RootExecutionOutcome:
        self.requests.append(request)
        return self.outcome


def _identity(*, digest: str | None = None, bound_run_nonce: str = "n1", nonce: str = "n1") -> RootExecutionIdentity:
    configuration_digest = digest or effective_configuration_digest(_CONFIGURATION)
    run_id = run_id_bound_to_configuration(configuration_digest, bound_run_nonce)
    return RootExecutionIdentity(
        task_id=mint_task_id(),
        run_id=run_id,
        attempt_id=default_execution_identity_authority.mint_attempt_identity(),
        execution_id=execution_id_for_run(run_id),
        configuration_digest=configuration_digest,
        nonce=nonce,
    )


def _outcome(
    identity: RootExecutionIdentity,
    *,
    succeeded: bool = True,
    dispatched: bool = True,
    failure_stage: str | None = None,
    failure_reason: str | None = None,
    applied: Mapping[str, Any] | None = None,
) -> RootExecutionOutcome:
    return RootExecutionOutcome(
        identity=identity,
        succeeded=succeeded,
        state="COMPLETED" if succeeded else "FAILED",
        answer="the answer",
        tokens=7,
        cost=0.5,
        dispatched=dispatched,
        failure_stage=failure_stage,
        failure_reason=failure_reason,
        applied_configuration=applied or {},
    )


def _request(max_parallel_nodes: int | None = None) -> AdasRootExecutionRequest:
    return AdasRootExecutionRequest(
        tenant_id="t",
        workspace_id="w",
        task_input="do it",
        merge_strategy=MergeStrategy.LAST_WINS,
        search_run_id="s",
        objective_id="o",
        label="arm",
        admitted_run_budget=RunBudget(max_total_tokens=100),
        max_parallel_nodes=max_parallel_nodes,
    )


def _adapter(monkeypatch: pytest.MonkeyPatch, port: _CannedPort) -> CanonicalAdasRootExecutionAdapter:
    monkeypatch.setattr(canonical_execution_adapter, "is_production_root_execution_port", lambda _port: True)
    return CanonicalAdasRootExecutionAdapter(port, agent_id="agent-1", user_id="user-1")  # type: ignore[arg-type]


def test_a_port_that_is_not_minted_by_the_owner_is_refused() -> None:
    with pytest.raises(TypeError, match="minted by the Execution owner"):
        CanonicalAdasRootExecutionAdapter(object(), agent_id="a", user_id="u")  # type: ignore[arg-type]


def test_a_bound_successful_outcome_is_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    identity = _identity()
    port = _CannedPort(_outcome(identity, applied=_CONFIGURATION))
    result = asyncio.run(_adapter(monkeypatch, port).execute_root(_request()))
    assert result.succeeded is True
    assert result.final_response == "the answer"
    assert result.execution_id == identity.execution_id
    assert result.tokens_consumed == 7.0
    assert result.monetary_consumed == 0.5
    assert port.requests[0].agent_id == "agent-1"
    assert port.requests[0].effective_configuration == _CONFIGURATION


def test_a_broken_run_id_binding_is_not_a_success(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _CannedPort(_outcome(_identity(bound_run_nonce="other", nonce="n1")))
    result = asyncio.run(_adapter(monkeypatch, port).execute_root(_request()))
    assert result.succeeded is False
    assert result.final_response == ""
    assert result.failure_reason == "execution identity binding mismatch"


def test_an_outcome_bound_to_another_configuration_is_not_a_success(monkeypatch: pytest.MonkeyPatch) -> None:
    other_digest = effective_configuration_digest({"merge_strategy": MergeStrategy.CONCAT.value})
    port = _CannedPort(_outcome(_identity(digest=other_digest)))
    result = asyncio.run(_adapter(monkeypatch, port).execute_root(_request()))
    assert result.succeeded is False
    assert result.final_response == ""
    assert result.failure_reason == "execution identity binding mismatch"


def test_a_refused_admission_has_no_execution_reference_and_names_its_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    outcome = _outcome(
        _identity(), succeeded=False, dispatched=False, failure_stage="admission", failure_reason="owner_refused"
    )
    result = asyncio.run(_adapter(monkeypatch, _CannedPort(outcome)).execute_root(_request()))
    assert result.succeeded is False
    assert result.execution_id == ""
    assert result.failure_reason == "admission:owner_refused"


def test_the_applied_configuration_is_what_the_runner_attested(monkeypatch: pytest.MonkeyPatch) -> None:
    applied = {"merge_strategy": MergeStrategy.CONCAT.value, "max_parallel_nodes": 3}
    port = _CannedPort(_outcome(_identity(), applied=applied))
    result = asyncio.run(_adapter(monkeypatch, port).execute_root(_request()))
    assert result.effective_merge_strategy is MergeStrategy.CONCAT
    assert result.effective_max_parallel_nodes == 3


def test_an_unset_parallel_limit_is_not_a_configuration_field() -> None:
    assert adas_effective_configuration(_request()) == {"merge_strategy": MergeStrategy.LAST_WINS.value}
    assert adas_effective_configuration(_request(max_parallel_nodes=2)) == {
        "merge_strategy": MergeStrategy.LAST_WINS.value,
        "max_parallel_nodes": 2,
    }
