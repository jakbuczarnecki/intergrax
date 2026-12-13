# © Artur Czarnecki. All rights reserved.
"""OD-031 (A4-031): unset context assembly is fail-closed in the strict posture."""

from typing import Any

import pytest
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


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    ("engine", "adapter", "missing"),
    [
        (None, FakeLLMAdapter(fixed_text="x"), "context_engine"),
        (object(), None, "llm_adapter"),
        (None, None, "context_engine, llm_adapter"),
    ],
)
async def test_strict_posture_blocks_unset_context_assembly(engine, adapter, missing, tmp_path):
    executor = UAEPExecutor(
        production_mode=True,
        context_engine=engine,
        llm_adapter=adapter,
        sandbox_manager=SandboxSessionManager(root=tmp_path / "sbx"),
    )
    with pytest.raises(UAEPBlockedError) as info:
        await _run(executor, "od031-strict")
    assert missing in str(info.value)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_laboratory_posture_keeps_skip():
    executor = UAEPExecutor(production_mode=False)
    answer, validation, _governance = await _run(executor, "od031-lab")
    assert validation.valid
    assert answer.answer == "out:second"
