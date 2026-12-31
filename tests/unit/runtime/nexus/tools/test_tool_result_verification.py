# © Artur Czarnecki. All rights reserved.

"""IIS-W5-03 — tool result verification and permitted alternatives."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.runtime_error_code import RuntimeErrorCode
from intergrax.runtime.nexus.tools.tool_loop import execute_planned_tool_calls
from intergrax.runtime.nexus.tools.tool_verify_hooks import (
    eligible_tool_alternatives,
    next_tool_alternative,
    review_tool_result,
)
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.core.tool_plan import PlannedToolCall
from intergrax.tools.execution_models import ToolEffectCertainty, ToolExecutionResult
from intergrax.tools.registry.runtime import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import build_runtime_state_for_tests, canonical_governed_execution_scope

pytestmark = pytest.mark.unit


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int = 0
    receipt: str = ""


def _positive(arguments: BaseModel, output: BaseModel) -> str | None:
    return None if output.model_dump()["result"] > 0 else "result_not_positive"


def _contract(tool_id: str, **overrides: object) -> ToolContract:
    contract = ToolContract(
        tool_id=tool_id,
        name=tool_id,
        description=tool_id,
        input_schema=_In,
        output_schema=_Out,
        error_mapping={},
        side_effects=False,
        category="lookup",
    )
    return replace(contract, **overrides)


def _registry(*contracts: ToolContract) -> ToolRegistry:
    registry = ToolRegistry()
    for contract in contracts:
        registry.register(contract, MagicMock())
    return registry


def _review(contract: ToolContract, output: _Out):
    state = MagicMock()
    result = review_tool_result(
        state=state,
        registry=_registry(contract),
        tool_id=contract.tool_id,
        arguments=_In(),
        result=ToolExecutionResult.ok(output),
    )
    return result, state.trace_event.call_args.kwargs["payload"]


def test_result_without_declared_check_is_recorded_as_not_verified() -> None:
    result, record = _review(_contract("a.read"), _Out(result=1))

    assert result.success
    assert (record.verdict, record.reason) == ("not_verified", "no_declared_check")


def test_declared_invariant_and_reference_make_a_result_verified() -> None:
    contract = _contract("a.read", result_invariants=(_positive,), result_reference_fields=("receipt",))

    result, record = _review(contract, _Out(result=2, receipt="r-7"))

    assert result.success
    assert record.verdict == "verified"
    assert record.receipt_reference == "receipt=r-7"


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        (_Out(result=0, receipt="r-7"), "result_not_positive"),
        (_Out(result=2), "missing_reference:receipt"),
        (_Out.model_construct(result="many", receipt="r-7"), "output_schema_violation"),
    ],
)
def test_bad_result_is_a_typed_failure(output: _Out, reason: str) -> None:
    contract = _contract("a.read", result_invariants=(_positive,), result_reference_fields=("receipt",))

    result, record = _review(contract, output)

    assert not result.success
    assert result.output is None
    assert result.error is not None
    assert result.error.error_code == RuntimeErrorCode.QUALITY_ERROR
    assert result.effect_certainty is ToolEffectCertainty.COMPLETED
    assert record.reason == reason


def test_side_effects_refusals_and_unlisted_tools_are_never_replaced() -> None:
    read = _contract("a.read")
    write = _contract("a.write", side_effects=True)
    registry = _registry(read, write, _contract("b.read"))
    rejected = ToolExecutionResult.fail(RuntimeErrorCode.QUALITY_ERROR, "rejected")
    denied = ToolExecutionResult.fail(
        RuntimeErrorCode.TOOL_ERROR, "denied", effect_certainty=ToolEffectCertainty.NOT_STARTED
    )

    def _next(tool_id: str, result: ToolExecutionResult[BaseModel]):
        return next_tool_alternative(
            registry=registry,
            failed_tool_id=tool_id,
            arguments=_In(),
            result=result,
            tried_tool_ids=(tool_id,),
        )

    assert _next("a.read", rejected) is None
    with eligible_tool_alternatives(("a.write", "b.read")):
        assert _next("a.write", rejected) is None
        assert _next("a.read", denied) is None
        chosen = _next("a.read", rejected)
        assert chosen is not None
        assert chosen[0] == "b.read"


def test_loop_recovers_with_an_admitted_eligible_alternative() -> None:
    registry = _registry(_contract("a.read"), _contract("b.read"))
    invoker = MagicMock()
    invoker.registry = registry
    invoker.invoke.side_effect = [
        ToolExecutionResult.fail(RuntimeErrorCode.QUALITY_ERROR, "Tool result rejected: bad"),
        ToolExecutionResult.ok(_Out(result=1)),
    ]
    state = build_runtime_state_for_tests(run_id="run-alt")

    with canonical_governed_execution_scope("run-alt"), eligible_tool_alternatives(("a.read", "b.read")):
        outcomes = execute_planned_tool_calls(
            state=state,
            invoker=invoker,
            calls=[PlannedToolCall(step_id="s1", tool_id="a.read", input=_In())],
            idempotency_prefix="run-alt",
        )

    assert outcomes[0].trace.tool_name == "b.read"
    assert outcomes[0].trace.success
    assert outcomes[0].trace.raw_trace["replaced_attempts"][0]["tool_id"] == "a.read"
    keys = [item.kwargs["request"].idempotency_key for item in invoker.invoke.call_args_list]
    assert len(set(keys)) == 2
