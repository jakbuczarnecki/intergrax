# © Artur Czarnecki. All rights reserved.

"""Post-tool verification hooks (TOOL-ENG-7) and tool result verification (IIS-W5-03)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from intergrax.contracts.runtime_error_code import RuntimeErrorCode
from intergrax.runtime.nexus.errors.tool_verification_required_error import (
    ToolVerificationRequiredError,
)
from intergrax.runtime.nexus.tracing.tools.tool_invocation import ToolVerifyRequiredDiagV1
from intergrax.runtime.nexus.tracing.trace_models import DiagnosticPayload, TraceComponent, TraceLevel
from intergrax.tools.core.contracts import ToolContract, ToolRiskLevel
from intergrax.tools.execution_models import ToolEffectCertainty, ToolExecutionResult

if TYPE_CHECKING:
    from intergrax.runtime.nexus.engine.runtime_state import RuntimeState, ToolCallTrace
    from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
    from intergrax.tools.registry.runtime import ToolRegistryRead

_REFERENCE_PREVIEW_LIMIT = 200

# Tool ids the current selection record marks ``eligibility: eligible``; empty means no alternatives.
_ELIGIBLE_ALTERNATIVES: ContextVar[tuple[str, ...]] = ContextVar("eligible_tool_alternatives", default=())


@dataclass(frozen=True)
class ToolResultVerificationDiagV1(DiagnosticPayload):
    """Verdict on one tool attempt, or the alternative chosen after a failed one."""

    tool_id: str
    verdict: str
    reason: str | None = None
    receipt_reference: str | None = None
    alternative_tool_id: str | None = None
    ops: str = "tool_result_verify"

    def redact(self) -> ToolResultVerificationDiagV1:
        return self

    @classmethod
    def schema_id(cls) -> str:
        return "intergrax.diag.tools.result_verification"

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


def _check_result(
    contract: ToolContract, arguments: BaseModel, output: BaseModel
) -> tuple[str, str | None, str | None]:
    """Return ``(verdict, reason, receipt_reference)``."""
    if type(output) is not contract.output_schema:
        return "rejected", "output_schema_type_mismatch", None
    try:
        checked = contract.output_schema.model_validate(output.model_dump(by_alias=True, round_trip=True))
    except (ValidationError, ValueError, TypeError):
        return "rejected", "output_schema_violation", None
    for index, invariant in enumerate(contract.result_invariants):
        try:
            violation = invariant(arguments, checked)
        except Exception:  # noqa: BLE001 - a broken check never verifies a result
            return "rejected", f"invariant_{index}_failed_to_run", None
        if violation is not None:
            return "rejected", violation, None
    values = checked.model_dump(mode="json")
    references: list[str] = []
    for name in contract.result_reference_fields:
        value = values.get(name)
        if value is None or value in ("", [], {}):
            return "rejected", f"missing_reference:{name}", None
        references.append(f"{name}={value}")
    receipt = "; ".join(references)[:_REFERENCE_PREVIEW_LIMIT] or None
    if not contract.result_invariants and not contract.result_reference_fields:
        return "not_verified", "no_declared_check", receipt
    return "verified", None, receipt


def review_tool_result(
    *,
    state: RuntimeState,
    registry: ToolRegistryRead,
    tool_id: str,
    arguments: BaseModel,
    result: ToolExecutionResult[BaseModel],
) -> ToolExecutionResult[BaseModel]:
    """
    Turn a result that fails its declared checks into a typed failure.

    The effect certainty is kept: rejecting a result does not undo what the tool did.
    """
    if not result.success or result.output is None:
        return result
    contract = registry.get(tool_id).contract
    verdict, reason, receipt = _check_result(contract, arguments, result.output)
    rejected = verdict == "rejected"
    state.trace_event(
        component=TraceComponent.TOOLS,
        step="tool_result_verification",
        message="Tool result rejected." if rejected else "Tool result checked.",
        level=TraceLevel.ERROR if rejected else TraceLevel.INFO,
        payload=ToolResultVerificationDiagV1(
            tool_id=tool_id,
            verdict=verdict,
            reason=reason,
            receipt_reference=receipt,
        ),
    )
    if not rejected:
        return result
    return ToolExecutionResult.fail(
        RuntimeErrorCode.QUALITY_ERROR,
        f"Tool result rejected: {reason}",
        effect_certainty=result.effect_certainty,
    )


@contextmanager
def eligible_tool_alternatives(tool_ids: Sequence[str]) -> Iterator[None]:
    """Offer these already selected-as-eligible tools as alternatives for calls made inside the block."""
    token = _ELIGIBLE_ALTERNATIVES.set(tuple(tool_ids))
    try:
        yield
    finally:
        _ELIGIBLE_ALTERNATIVES.reset(token)


def _is_recoverable(result: ToolExecutionResult[BaseModel]) -> bool:
    if result.success or result.error is None:
        return False
    code = result.error.error_code
    if code in (RuntimeErrorCode.QUALITY_ERROR, RuntimeErrorCode.TIMEOUT, RuntimeErrorCode.DEPENDENCY_ERROR):
        return True
    # A tool error that never started is a refusal; it is not worked around.
    return code == RuntimeErrorCode.TOOL_ERROR and result.effect_certainty is not ToolEffectCertainty.NOT_STARTED


def next_tool_alternative(
    *,
    registry: ToolRegistryRead,
    failed_tool_id: str,
    arguments: BaseModel,
    result: ToolExecutionResult[BaseModel],
    tried_tool_ids: Sequence[str],
) -> tuple[str, BaseModel] | None:
    """
    First eligible replacement for a failed read-only call, with its validated input.

    Side-effecting calls are never replaced or replaced with: their effect may be unknown.
    A replacement shares the non-empty category and accepts the same argument names.
    """
    if not _is_recoverable(result):
        return None
    failed = registry.get(failed_tool_id).contract
    if failed.side_effects or not failed.category:
        return None
    values = arguments.model_dump()
    for tool_id in _ELIGIBLE_ALTERNATIVES.get():
        if tool_id in tried_tool_ids or not registry.has(tool_id):
            continue
        contract = registry.get(tool_id).contract
        if contract.side_effects or contract.category != failed.category:
            continue
        if not values.keys() <= contract.input_schema.model_fields.keys():
            continue
        try:
            return tool_id, contract.input_schema.model_validate(values)
        except ValidationError:
            continue
    return None


def emit_high_risk_tool_verify_signal(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    trace: ToolCallTrace,
) -> bool:
    """
    Emit trace when ``risk_level >= HIGH``.

    Returns ``True`` when verification signal was emitted.
    """
    if not trace.success or not trace.tool_name:
        return False
    try:
        contract = invoker.registry.get(trace.tool_name).contract
    except KeyError:
        return False
    if contract.risk_level not in (ToolRiskLevel.HIGH, ToolRiskLevel.CRITICAL):
        return False
    state.trace_event(
        component=TraceComponent.TOOLS,
        step="tool_verify_required",
        message="High-risk tool invocation requires verification.",
        level=TraceLevel.WARNING,
        payload=ToolVerifyRequiredDiagV1(
            tool_id=contract.tool_id,
            risk_level=contract.risk_level.value,
        ),
    )
    return True


def _enforce_high_risk_tool_verify(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    trace: ToolCallTrace,
) -> None:
    if not emit_high_risk_tool_verify_signal(state=state, invoker=invoker, trace=trace):
        return

    config = state.context.config
    enforce = config.enforce_high_risk_tool_verify
    if enforce is None:
        enforce = config.production_mode
    if not enforce:
        return

    tool_id = trace.tool_name or ""
    if tool_id in state.high_risk_tool_approvals:
        return

    contract = invoker.registry.get(tool_id).contract
    raise ToolVerificationRequiredError(
        run_id=state.run_id,
        tool_id=contract.tool_id,
        risk_level=contract.risk_level.value,
    )


def run_post_tool_verify(
    *,
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    trace: ToolCallTrace,
) -> None:
    """Emit verify trace and enforce HIGH+ block when host policy requires it."""
    _enforce_high_risk_tool_verify(state=state, invoker=invoker, trace=trace)
