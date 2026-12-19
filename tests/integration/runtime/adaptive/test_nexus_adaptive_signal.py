# © Artur Czarnecki. All rights reserved.

"""W-ADAPT-1.10: Nexus adaptive signal emission integration test."""

from __future__ import annotations

import pytest
from intergrax.contracts.execution_identity import mint_run_id
from intergrax.runtime.adaptive.signal_collector import SignalCollector
from intergrax.runtime.adaptive.signal_store import InMemorySignalStore
from intergrax.runtime.execution.harness_task_execution_port import build_harness_root_task_execution_port
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from testing_support.admitted_root_governance_identity import lab_admitted_root_governance_identity_for_task

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.asyncio, pytest.mark.integration, pytest.mark.gate]


async def test_nexus_loop_emits_adaptive_outcome_signal_on_completion() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    store = InMemorySignalStore()
    collector = SignalCollector(store, application_id="integration.lab")
    loop = NexusLoop(registry, signal_collector=collector, production_mode=False)

    task = Task(
        tenant_id="t-adapt",
        user_id="u1",
        message="adaptive signal check",
        context=TaskContext(capability="echo.basic"),
    )
    run_id = mint_run_id()
    runner = UnifiedTaskRunner(
        build_harness_root_task_execution_port(
            loop,
            admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        ),
        admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task,
    )
    result = await runner.run_task(task, run_id=run_id)

    assert result.state == TaskState.COMPLETED
    signals = store.list_signals(tenant_id="t-adapt")
    assert len(signals) == 1
    signal = signals[0]
    assert result.run_id == run_id
    assert signal.run_id == result.run_id
    assert signal.agent_id == "echo"
    assert signal.application_id == "integration.lab"
    assert signal.utility is not None
