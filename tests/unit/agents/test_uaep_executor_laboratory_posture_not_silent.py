# © Artur Czarnecki. All rights reserved.
"""EDER-F-0140 / EDER-F-0141: the laboratory posture keeps its behaviour but is not silent."""

import logging

import pytest
from intergrax.runtime.nexus.uaep import UAEPExecutor
from intergrax.runtime.sandbox.manager import SandboxSessionManager
from tests.unit.agents.test_uaep_executor_context_assembly_posture import _run

_LOGGER_NAME = "intergrax.runtime.nexus.uaep.uaep_executor"


def _posture_records(caplog: pytest.LogCaptureFixture, fragment: str) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.name == _LOGGER_NAME and r.levelno >= logging.WARNING and fragment in r.getMessage()
    ]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_laboratory_context_assembly_skip_is_logged_and_still_runs(caplog):
    executor = UAEPExecutor(production_mode=False)
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        answer, validation, _governance = await _run(executor, "f0140-lab-log")
    assert validation.valid
    assert answer.answer == "out:second"
    assert _posture_records(caplog, "context assembly skipped")


@pytest.mark.unit
def test_laboratory_default_sandbox_manager_is_logged(caplog):
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        executor = UAEPExecutor(production_mode=False)
    assert type(executor.sandbox_manager) is SandboxSessionManager
    assert _posture_records(caplog, "no sandbox manager supplied")


@pytest.mark.unit
def test_explicit_sandbox_manager_is_not_logged(caplog, tmp_path):
    manager = SandboxSessionManager(root=tmp_path / "sbx")
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        executor = UAEPExecutor(production_mode=False, sandbox_manager=manager)
    assert executor.sandbox_manager is manager
    assert not _posture_records(caplog, "no sandbox manager supplied")


@pytest.mark.unit
def test_nexus_loop_laboratory_default_sandbox_manager_is_logged(caplog):
    from intergrax.runtime.nexus.nexus_loop import NexusLoop
    from intergrax.runtime.registry.agent_registry import AgentRegistry

    name = "intergrax.runtime.nexus.nexus_loop"
    with caplog.at_level(logging.WARNING, logger=name):
        loop = NexusLoop(AgentRegistry(), production_mode=False)
    assert type(loop.sandbox_manager) is SandboxSessionManager
    assert [r for r in caplog.records if r.name == name and "no sandbox manager supplied" in r.getMessage()]
