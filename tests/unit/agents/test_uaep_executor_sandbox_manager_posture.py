# © Artur Czarnecki. All rights reserved.
"""EDER-F-0141 leg (b): an unset sandbox manager is refused in the strict posture, never defaulted."""

from pathlib import Path

import pytest
from intergrax.runtime.nexus.uaep import UAEPBlockedError, UAEPExecutor
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from tests.unit.agents.test_uaep_executor_context_assembly_posture import _run


@pytest.mark.unit
@pytest.mark.gate
def test_strict_posture_does_not_default_the_sandbox_manager():
    executor = UAEPExecutor(production_mode=True)
    with pytest.raises(UAEPBlockedError) as info:
        _ = executor.sandbox_manager
    assert "sandbox_manager" in str(info.value)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.gate
async def test_strict_posture_blocks_execution_without_sandbox_manager():
    executor = UAEPExecutor(production_mode=True)
    with pytest.raises(UAEPBlockedError) as info:
        await _run(executor, "eder0141-strict")
    assert "sandbox_manager" in str(info.value)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.gate
async def test_strict_posture_with_explicit_manager_passes_the_sandbox_check(tmp_path: Path):
    manager = SandboxSessionManager(root=tmp_path / "sbx")
    executor = UAEPExecutor(production_mode=True, sandbox_manager=manager)
    assert executor.sandbox_manager is manager
    with pytest.raises(UAEPBlockedError) as info:
        await _run(executor, "eder0141-explicit")
    assert "sandbox_manager" not in str(info.value)
    assert "context assembly" in str(info.value)


@pytest.mark.unit
@pytest.mark.gate
def test_laboratory_posture_keeps_the_default_manager():
    assert isinstance(UAEPExecutor(production_mode=False).sandbox_manager, SandboxSessionManager)
