# © Artur Czarnecki. All rights reserved.
"""EDER-F-0141 leg (b): an unset sandbox manager is never defaulted in the strict posture."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.retry.retry_engine import RetryPolicy
from intergrax.runtime.nexus.uaep import UAEPExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from intergrax.runtime.sandbox.unconfigured_manager import (
    SandboxManagerNotConfiguredError,
    UnconfiguredSandboxSessionManager,
)
from intergrax.runtime.task_memory.stores.memory_task_memory_store import InMemoryTaskMemoryStore


def _strict_loop(**overrides: Any) -> NexusLoop:
    kwargs: dict[str, Any] = {
        "retry_policy": RetryPolicy(max_retries=0),
        "max_run_retries": 0,
        "disable_execution_continuation": True,
        "context_manager": ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock()),
        "runtime_event_store": InMemoryRuntimeEventStore(),
        "task_memory_store": InMemoryTaskMemoryStore(),
        "disable_human_decision_persistence": True,
    }
    kwargs.update(overrides)
    return NexusLoop(AgentRegistry(), production_mode=True, **kwargs)


def _strict_executor(**overrides: Any) -> UAEPExecutor:
    return UAEPExecutor(production_mode=True, context_engine=MagicMock(), llm_adapter=MagicMock(), **overrides)


def _assert_refuses(manager: SandboxSessionManager) -> None:
    assert isinstance(manager, UnconfiguredSandboxSessionManager)
    with pytest.raises(SandboxManagerNotConfiguredError):
        manager.open_or_create(tenant_id="t", task_id="k")
    with pytest.raises(SandboxManagerNotConfiguredError):
        manager.get("sid")


@pytest.mark.unit
@pytest.mark.gate
def test_uaep_strict_posture_does_not_default_the_sandbox_manager():
    _assert_refuses(_strict_executor().sandbox_manager)


@pytest.mark.unit
@pytest.mark.gate
def test_nexus_loop_strict_posture_does_not_default_the_sandbox_manager():
    loop = _strict_loop()
    _assert_refuses(loop.sandbox_manager)
    _assert_refuses(loop._engine.sandbox_manager)


@pytest.mark.unit
@pytest.mark.gate
def test_strict_posture_keeps_an_explicit_manager(tmp_path: Path):
    manager = SandboxSessionManager(root=tmp_path / "sbx")
    assert _strict_executor(sandbox_manager=manager).sandbox_manager is manager
    loop = _strict_loop(sandbox_manager=manager)
    assert loop.sandbox_manager is manager
    assert loop._engine.sandbox_manager is manager


@pytest.mark.unit
@pytest.mark.gate
def test_laboratory_posture_keeps_the_default_manager():
    assert type(UAEPExecutor(production_mode=False).sandbox_manager) is SandboxSessionManager
    loop = NexusLoop(AgentRegistry(), production_mode=False)
    assert type(loop.sandbox_manager) is SandboxSessionManager
    assert loop._engine.sandbox_manager is loop.sandbox_manager
