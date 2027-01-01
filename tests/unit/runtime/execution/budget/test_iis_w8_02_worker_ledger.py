# © Artur Czarnecki. All rights reserved.

"""The registry-composed worker root charges the ledger file the host charges (IIS-W8-02)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.runtime.execution import worker_host_task_execution_composition as composition
from intergrax.runtime.execution.budget.ledger import ROOT_BUDGET_POOL_PARENT, ExecutionBudgetLedgerFactory
from intergrax.runtime.execution.budget.models import BudgetUsageTotals, ExecutionBudgetError
from intergrax.runtime.execution.budget.persistence import UndeclaredRunBudgetError
from intergrax.runtime.execution.budget.run_budget_ledger_selection import (
    ENV_RUN_BUDGET_LEDGER_DB,
    compose_configured_run_budget_ledger_factory,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.worker_bootstrap import (
    build_nexus_task_execution_registry,
    create_nexus_celery_worker_app,
)
from testing_support.admitted_root_governance_identity import (
    lab_admitted_root_governance_identity_for_task,
)
from testing_support.reference_root_execution_authority_admission import (
    REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
)

pytestmark = pytest.mark.unit

_LIMIT = RunBudget(max_total_tokens=100, max_llm_calls=100)


class _Composed(Exception):
    pass


def _worker_factory(
    monkeypatch: pytest.MonkeyPatch, run_budget: RunBudget | None = _LIMIT
) -> ExecutionBudgetLedgerFactory | None:
    captured: list[ExecutionBudgetLedgerFactory | None] = []

    def _capture(registry: AgentRegistry, spec: object) -> None:
        captured.append(spec.execution_budget_ledger_factory)
        raise _Composed

    monkeypatch.setattr(composition, "materialize_host_orchestration_backend", _capture)
    with pytest.raises(_Composed):
        composition.build_worker_host_task_execution_from_registry(
            AgentRegistry(),
            run_budget=run_budget,
            production_mode=False,
            admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
            root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        )
    return captured[0]


def test_unset_setting_leaves_the_worker_without_a_durable_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_RUN_BUDGET_LEDGER_DB, raising=False)

    assert _worker_factory(monkeypatch) is None


def test_the_worker_continues_the_budget_the_host_started(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_RUN_BUDGET_LEDGER_DB, str(tmp_path / "budget.sqlite"))
    run_id, attempt_id = str(mint_run_id()), str(mint_attempt_id())
    host = compose_configured_run_budget_ledger_factory(_LIMIT)
    assert host is not None
    host_ledger = host.create_ledger(tenant_id="t1", run_id=run_id, attempt_id=attempt_id)
    participant = mint_execution_id()
    host_ledger.ensure_shared_participant(participant, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
    host_ledger.consume_budget(participant, BudgetUsageTotals(total_tokens=90))

    worker = _worker_factory(monkeypatch)
    assert worker is not None
    ledger = worker.create_ledger(tenant_id="t1", run_id=run_id, attempt_id=attempt_id)
    moved = mint_execution_id()
    ledger.ensure_shared_participant(moved, parent_execution_id=ROOT_BUDGET_POOL_PARENT)

    with pytest.raises(ExecutionBudgetError):
        ledger.consume_budget(moved, BudgetUsageTotals(total_tokens=20))


def _configure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_RUN_BUDGET_LEDGER_DB, str(tmp_path / "budget.sqlite"))


def _spend(factory: ExecutionBudgetLedgerFactory, ids: tuple[str, str], tokens: int) -> None:
    ledger = factory.create_ledger(tenant_id="t1", run_id=ids[0], attempt_id=ids[1])
    participant = mint_execution_id()
    ledger.ensure_shared_participant(participant, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
    ledger.consume_budget(participant, BudgetUsageTotals(total_tokens=tokens))


def test_a_worker_without_limits_does_not_start_an_unlimited_ledger(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure(monkeypatch, tmp_path)
    ids = (str(mint_run_id()), str(mint_attempt_id()))
    worker = _worker_factory(monkeypatch, None)
    assert worker is not None

    with pytest.raises(UndeclaredRunBudgetError):
        _spend(worker, ids, 1)

    host = compose_configured_run_budget_ledger_factory(_LIMIT)
    assert host is not None
    with pytest.raises(ExecutionBudgetError):
        _spend(host, ids, 101)


def test_a_worker_joins_a_limited_run_without_limits_of_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure(monkeypatch, tmp_path)
    ids = (str(mint_run_id()), str(mint_attempt_id()))
    host = compose_configured_run_budget_ledger_factory(_LIMIT)
    assert host is not None
    _spend(host, ids, 90)
    worker = _worker_factory(monkeypatch, None)
    assert worker is not None

    with pytest.raises(ExecutionBudgetError):
        _spend(worker, ids, 20)


def test_a_declared_unlimited_worker_starts_the_ledger(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _configure(monkeypatch, tmp_path)
    worker = _worker_factory(monkeypatch, RunBudget())
    assert worker is not None

    _spend(worker, (str(mint_run_id()), str(mint_attempt_id())), 1000)


def test_a_worker_never_raises_the_stored_limits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _configure(monkeypatch, tmp_path)
    ids = (str(mint_run_id()), str(mint_attempt_id()))
    host = compose_configured_run_budget_ledger_factory(_LIMIT)
    assert host is not None
    _spend(host, ids, 90)
    worker = _worker_factory(monkeypatch, RunBudget(max_total_tokens=1000, max_llm_calls=1000))
    assert worker is not None

    with pytest.raises(ExecutionBudgetError):
        _spend(worker, ids, 20)


def test_the_celery_worker_app_carries_the_run_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_RUN_BUDGET_LEDGER_DB, raising=False)
    captured: list[RunBudget | None] = []

    def _capture(registry: AgentRegistry, spec: object) -> None:
        captured.append(spec.run_budget)
        raise _Composed

    monkeypatch.setattr(composition, "materialize_host_orchestration_backend", _capture)
    with pytest.raises(_Composed):
        create_nexus_celery_worker_app(
            app_name="w8-02",
            broker_url="memory://",
            backend_url=None,
            agent_registry=AgentRegistry(),
            kv_store=SqliteDistributedKVStore(tmp_path / "kv.sqlite"),
            causal_evidence_persistence=MagicMock(),
            run_budget=_LIMIT,
            production_mode=False,
            host_tenant_id="t1",
            admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
            root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        )

    assert captured == [_LIMIT]


def test_a_run_budget_for_an_injected_execution_is_refused() -> None:
    with pytest.raises(ValueError, match="run_budget"):
        build_nexus_task_execution_registry(
            AgentRegistry(), host_execution=MagicMock(), run_budget=_LIMIT, production_mode=False
        )
