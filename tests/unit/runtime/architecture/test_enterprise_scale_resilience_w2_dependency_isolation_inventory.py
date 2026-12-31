# © Artur Czarnecki. All rights reserved.

"""W2-A — dependency isolation inventory gates (no production behavior change)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from intergrax.contracts.execution_capacity_admission import (
    ExecutionCapacityAdmissionRequest,
    ExecutionCapacityOverloadMode,
    ExecutionCapacityPermit,
    ExecutionCapacityPolicy,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id
from intergrax.runtime.execution.local_execution_capacity_admission import (
    ExecutionCapacityQueueFullError,
    LocalExecutionCapacityAdmission,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[4]
_INTEGRATIONS = _REPO_ROOT / "intergrax" / "integrations"
_RUNTIME_TOOLS = _REPO_ROOT / "intergrax" / "runtime" / "nexus" / "tools" / "invoker.py"


def _py_files_under(root: Path) -> list[Path]:
    return [p for p in root.rglob("*.py") if p.is_file()]


def test_integration_circuit_breaker_registry_not_used_as_tool_bulkhead() -> None:
    """Slug breaker is for integration health/resolve — not Nexus tool invocation."""
    invoker_source = _RUNTIME_TOOLS.read_text(encoding="utf-8")
    assert "get_breaker_for_slug" not in invoker_source
    assert "IntegrationCircuitBreaker" not in invoker_source


def test_integration_breaker_call_sites_are_bounded() -> None:
    """Production breaker.call paths: health probes, RAG vector wrapper — not generic tools."""
    allowed_fragments = (
        "circuit_breaker_registry.py",
        "circuit_breaker.py",
        "health.py",
        "vector_store_circuit_breaker.py",
        "retriever_engine.py",
    )
    for path in _py_files_under(_INTEGRATIONS):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if any(rel.endswith(fragment) for fragment in allowed_fragments):
            continue
        text = path.read_text(encoding="utf-8")
        assert "get_breaker_for_slug" not in text, f"unexpected breaker registry use: {rel}"
        assert "IntegrationCircuitBreaker(" not in text, f"unexpected breaker ctor: {rel}"

    # The factory is defined beside the breaker; the sanctioned surface (EBH-3-R2) only re-exports it.
    definition = "intergrax/integrations/_shared/circuit_breaker.py"
    surface = "intergrax/integrations/registry/circuit_breakers.py"
    consumers = sorted(
        path.relative_to(_REPO_ROOT).as_posix()
        for root in ("intergrax", "applications", "agents")
        for path in _py_files_under(_REPO_ROOT / root)
        if path.relative_to(_REPO_ROOT).as_posix() not in (definition, surface)
        and "create_integration_circuit_breaker" in path.read_text(encoding="utf-8-sig")
    )
    assert consumers == ["intergrax/rag/retrievers/resilience/vector_store_circuit_breaker.py"]


def test_runtime_tool_invoker_uses_shared_default_thread_pool() -> None:
    source = _RUNTIME_TOOLS.read_text(encoding="utf-8")
    assert "self._execution_pool = ThreadPoolExecutor()" in source
    assert "ThreadPoolExecutor(max_workers" not in source


def _request(tenant: str) -> ExecutionCapacityAdmissionRequest:
    return ExecutionCapacityAdmissionRequest(
        tenant_id=tenant,
        task_id=None,
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )


async def _until_waiting(admission: LocalExecutionCapacityAdmission, count: int) -> None:
    async with asyncio.timeout(5):
        while admission.waiting_count != count:
            await asyncio.sleep(0)


def test_local_root_capacity_admission_ignores_tenant_for_slots() -> None:
    """Slots are never partitioned by tenant; tenant fairness applies to the queue only.

    ADR_ENTERPRISE_DEPENDENCY_CONCURRENCY_ADMISSION forbids partitioning slots and keeps
    fairness a separate axis; IIS-W8-01 requires that no tenant starves.
    """

    async def scenario() -> None:
        admission = LocalExecutionCapacityAdmission(
            ExecutionCapacityPolicy(
                max_concurrent_root_executions=2,
                overload_mode=ExecutionCapacityOverloadMode.WAIT_WITH_TIMEOUT,
                wait_timeout_seconds=5.0,
            ),
            max_waiting=3,
            max_waiting_per_tenant=2,
        )
        granted: list[str] = []
        permits: dict[str, ExecutionCapacityPermit] = {}

        async def enter(name: str, tenant: str) -> None:
            permits[name] = await admission.acquire(_request(tenant))
            granted.append(name)

        # One tenant may hold every slot: none is reserved for another tenant.
        # Every acquire runs in its own task, as every root execution does.
        await asyncio.create_task(enter("a1", "a"))
        await asyncio.create_task(enter("a2", "a"))
        assert admission.active_count == 2 and admission.waiting_count == 0

        queued = [asyncio.create_task(enter("a3", "a"))]
        await _until_waiting(admission, 1)
        queued.append(asyncio.create_task(enter("a4", "a")))
        await _until_waiting(admission, 2)
        # One tenant cannot fill the shared queue.
        with pytest.raises(ExecutionCapacityQueueFullError):
            await asyncio.create_task(admission.acquire(_request("a")))
        queued.append(asyncio.create_task(enter("b1", "b")))
        await _until_waiting(admission, 3)

        # Freed slots go to the waiting tenants in turn, not in arrival order.
        for released, waiting in (("a1", 2), ("a2", 1), ("a3", 0)):
            await permits[released].release()
            await _until_waiting(admission, waiting)
        await asyncio.gather(*queued)
        assert granted == ["a1", "a2", "a3", "b1", "a4"]

    asyncio.run(scenario())


def test_llm_default_call_config_disables_provider_circuit_and_retry() -> None:
    from intergrax.llm_adapters._shared.call_config import LLMCallConfig

    cfg = LLMCallConfig()
    assert cfg.max_retries == 0
    assert cfg.circuit_breaker_threshold == 0


# 83ef4ed32: execution contract split from the runtime base that owns the seams.
_LLM_ADAPTER = _REPO_ROOT / "intergrax" / "llm_adapters" / "base" / "base_llm_adapter.py"
_LLM_PROVIDERS = _REPO_ROOT / "intergrax" / "llm_adapters" / "providers"


def test_llm_adapter_exposes_provider_dependency_seams() -> None:
    source = _LLM_ADAPTER.read_text(encoding="utf-8")
    assert "def _execute(" in source
    assert "def _execute_streaming(" in source
    assert "def _provider_dependency_attempt(" in source
    assert "LLM_PROVIDER" in source


def test_builtin_provider_network_calls_use_canonical_execute_seams() -> None:
    """Unary/stream creation must route through LLMAdapter execute seams (W2-B3)."""
    allowed_direct_sdk = (
        "gemini_adapter.py",
        "openai_responses_adapter.py",
    )
    for path in _py_files_under(_LLM_PROVIDERS):
        if path.name.startswith("_"):
            continue
        if path.name in allowed_direct_sdk:
            continue
        text = path.read_text(encoding="utf-8")
        if "stream_messages" not in text and "stream_with_tools" not in text:
            continue
        if "self._execute_streaming(" in text or "self._provider_dependency_attempt(" in text:
            continue
        if "self._execute(" not in text:
            continue
        assert False, (
            f"{path.relative_to(_REPO_ROOT).as_posix()} streaming must use "
            "_execute_streaming or _provider_dependency_attempt"
        )
