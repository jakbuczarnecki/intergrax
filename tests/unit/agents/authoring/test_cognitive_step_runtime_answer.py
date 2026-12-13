# © Artur Czarnecki. All rights reserved.

"""The cognitive step stores a typed RuntimeAnswer and never fabricates a measured cost."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.agents.authoring import cognitive_step_runtime
from intergrax.agents.authoring.step_outcome import StepOutcome
from intergrax.contracts.agent_step import AgentStep
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer
from intergrax.runtime.nexus.agents import acp_uaep_shim
from intergrax.runtime.nexus.agents.runtime_answer_mapping import (
    extract_cost_from_runtime_answer,
    runtime_answer_to_agent_result,
)
from intergrax.runtime.nexus.uaep.uaep_executor import UAEPExecutor

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TWINS = [cognitive_step_runtime, acp_uaep_shim]


class _Agent:
    async def on_next_step(self, step_ctx: object) -> StepOutcome:
        return StepOutcome.complete({"summary": "echo: hi"})


async def _run_step(module: object, monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, object]:
    exec_ctx = SimpleNamespace(run_id="run_x", metadata={})
    step_ctx = SimpleNamespace(state_snapshot={})
    monkeypatch.setattr(module, "build_step_context_from_uaep", lambda *_a, **_k: step_ctx)
    step = AgentStep(step_id="s", step_name="s", step_index=0)
    output = await module.execute_cognitive_step_via_acp(_Agent(), step, exec_ctx)  # type: ignore[attr-defined]
    return exec_ctx, output


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_typed_answer_reaches_the_built_answer(module, monkeypatch) -> None:
    exec_ctx, output = await _run_step(module, monkeypatch)
    cached = exec_ctx.metadata["runtime_answer"]
    assert isinstance(cached, RuntimeAnswer)
    assert cached.answer == "echo: hi"
    assert cached.run_id == "run_x"
    built = UAEPExecutor._build_answer(exec_ctx, output, "run_x")
    assert built is cached


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_unmeasured_usage_stays_unknown_not_zero(module, monkeypatch) -> None:
    exec_ctx, _ = await _run_step(module, monkeypatch)
    answer = exec_ctx.metadata["runtime_answer"]
    assert answer.stats.total_tokens is None
    assert "cost" not in answer.stats.extra
    assert extract_cost_from_runtime_answer(answer) is None
    assert runtime_answer_to_agent_result(answer, agent_id="a").cost is None


@pytest.mark.asyncio
@pytest.mark.parametrize("module", _TWINS)
async def test_measured_usage_on_the_answer_is_reported_not_zero(module, monkeypatch) -> None:
    exec_ctx, output = await _run_step(module, monkeypatch)
    # Usage finalization (runtime_state) records measured tokens on the cached answer object.
    exec_ctx.metadata["runtime_answer"].stats.total_tokens = 42
    built = UAEPExecutor._build_answer(exec_ctx, output, "run_x")
    assert runtime_answer_to_agent_result(built, agent_id="a").cost == 42.0
