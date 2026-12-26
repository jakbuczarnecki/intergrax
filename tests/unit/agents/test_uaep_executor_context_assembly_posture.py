# © Artur Czarnecki. All rights reserved.
"""OD-031 (A4-031), OPD-134: unset context assembly is refused at construction in the strict posture."""

from typing import Any

import pytest
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.uaep import UAEPBlockedError, UAEPExecutor
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from testing_support.builder import (
    FakeLLMAdapter,
    build_runtime_request_for_tests,
    canonical_governed_execution_scope,
)
from tests.unit.agents.test_uaep_executor import _UaepStubAgent


def _request(seed: str):
    return build_runtime_request_for_tests(
        seed=seed,
        tenant_id="t1",
        user_id="u1",
        session_id="s1",
        agent_id="uaep-stub",
        message="hi",
    )


async def _run(executor: UAEPExecutor, seed: str) -> Any:
    request = _request(seed)
    with canonical_governed_execution_scope(
        seed,
        governance_tenant_id=request.tenant_id,
        governance_principal_id=str(request.user_id),
    ):
        return await executor.execute(_UaepStubAgent(), request)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("engine", "adapter", "missing"),
    [
        (None, FakeLLMAdapter(fixed_text="x"), "context_engine"),
        (object(), None, "llm_adapter"),
        (None, None, "context_engine, llm_adapter"),
    ],
)
def test_strict_posture_refuses_to_build_without_context_assembly(engine, adapter, missing):
    with pytest.raises(UAEPBlockedError, match=f"missing: {missing}$"):
        UAEPExecutor(production_mode=True, context_engine=engine, llm_adapter=adapter)


@pytest.mark.unit
def test_strict_posture_builds_with_both_context_assembly_parts():
    executor = UAEPExecutor(
        production_mode=True,
        context_engine=object(),
        llm_adapter=FakeLLMAdapter(fixed_text="x"),
    )
    assert executor.production_mode is True


@pytest.mark.unit
def test_strict_agent_engine_without_an_executor_is_refused():
    with pytest.raises(UAEPBlockedError, match="missing: context_engine, llm_adapter$"):
        AgentEngine({}, production_mode=True)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    ("lost", "missing"),
    [
        (("_context_engine",), "context_engine"),
        (("_llm_adapter",), "llm_adapter"),
        (("_context_engine", "_llm_adapter"), "context_engine, llm_adapter"),
    ],
)
async def test_strict_posture_refuses_to_run_after_a_context_assembly_part_is_lost(lost, missing, tmp_path):
    executor = UAEPExecutor(
        production_mode=True,
        context_engine=object(),
        llm_adapter=FakeLLMAdapter(fixed_text="x"),
        sandbox_manager=SandboxSessionManager(root=tmp_path / "sbx"),
    )
    # No public API can lose a part; the private state is cleared to reach the second line of defence.
    for name in lost:
        setattr(executor, name, None)
    with pytest.raises(UAEPBlockedError, match=f"missing: {missing}$"):
        await _run(executor, "od031-strict-run")


@pytest.mark.asyncio
@pytest.mark.unit
async def test_laboratory_posture_keeps_skip():
    executor = UAEPExecutor(production_mode=False)
    answer, validation, _governance = await _run(executor, "od031-lab")
    assert validation.valid
    assert answer.answer == "out:second"
