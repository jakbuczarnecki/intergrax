# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P8: a continuation persisted with the bare tool operation id stays blocking.

Before the per-tool enforcement operation id, a pause carried the bare canonical id.
Against the current per-tool proposal it must not be read as an unrelated pause (which
would let a fresh ALLOW proceed without the human answer) and no old grant covers the
new id, so the effect needs a new approval.
"""

from __future__ import annotations

import pytest
from intergrax.contracts.execution_continuation import ExecutionContinuationLifecycleState
from intergrax.contracts.orchestration_tool_invocation_mse_operation import (
    CANONICAL_ORCHESTRATION_TOOL_MSE_OPERATION_ID as BARE_ID,
)
from intergrax.runtime.policy.mse_hitl_effect_gate import (
    EffectContinuationClassification,
    MseHitlEffectGateDisposition,
    resolve_effect_continuation_context,
)
from tests.unit.runtime.architecture.test_gr10_r11_r2_post_hitl_approval_evidence import (
    _RESOURCE,
    _SCOPE_1,
    _SCOPE_2,
    _correlation,
    _eval_gate,
    _FakeContinuationPort,
    _grant,
)
from tests.unit.runtime.architecture.test_gr10_r11_r4_exact_proposal_correlation import (
    _side_effect,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_PER_TOOL = f"{BARE_ID}:probe.side_effect"
_PENDING = ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN
_RESUMED = ExecutionContinuationLifecycleState.RESUMED


def _port(state, *, operation_id: str, **fields) -> _FakeContinuationPort:
    port = _FakeContinuationPort()
    port.seed(state=state, governed_correlation=_correlation(operation_id=operation_id, **fields))
    return port


def _classify(port, *, resource_scope=_RESOURCE, scope_id=_SCOPE_1):
    return resolve_effect_continuation_context(
        port,
        side_effect=_side_effect(operation_id=_PER_TOOL, scope_id=scope_id),
        operation_id=_PER_TOOL,
        resource_scope=resource_scope,
    ).classification


def test_legacy_bare_id_pending_unanswered_with_fresh_allow_blocks() -> None:
    port = _port(_PENDING, operation_id=BARE_ID)
    disposition, _ = _eval_gate(port=port, operation_id=_PER_TOOL)
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_legacy_bare_id_resumed_with_old_grant_blocks() -> None:
    port = _port(_RESUMED, operation_id=BARE_ID)
    disposition, _ = _eval_gate(port=port, operation_id=_PER_TOOL, grant=_grant(operation_id=BARE_ID))
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_legacy_bare_id_resumed_without_grant_blocks() -> None:
    port = _port(_RESUMED, operation_id=BARE_ID)
    disposition, _ = _eval_gate(port=port, operation_id=_PER_TOOL)
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_legacy_bare_id_with_missing_optional_fields_blocks() -> None:
    port = _port(
        _PENDING,
        operation_id=BARE_ID,
        side_effect_scope_id=None,
        side_effect_scope_digest=None,
        resource_scope=None,
    )
    context = resolve_effect_continuation_context(
        port,
        side_effect=_side_effect(operation_id=_PER_TOOL, scope_id=_SCOPE_1),
        operation_id=_PER_TOOL,
        resource_scope=_RESOURCE,
    )
    assert context.classification is EffectContinuationClassification.POST_HITL_NOT_RESUMED
    disposition, _ = _eval_gate(port=port, operation_id=_PER_TOOL)
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_legacy_bare_id_with_different_scope_stays_unrelated() -> None:
    port = _port(_PENDING, operation_id=BARE_ID, side_effect_scope_id=_SCOPE_2)
    assert _classify(port) is EffectContinuationClassification.UNRELATED_HUMAN_CONTINUATION
    disposition, _ = _eval_gate(port=port, operation_id=_PER_TOOL)
    assert disposition is MseHitlEffectGateDisposition.PROCEED


def test_legacy_bare_id_with_different_resource_scope_stays_unrelated() -> None:
    port = _port(_PENDING, operation_id=BARE_ID, resource_scope="other-resource")
    assert _classify(port) is EffectContinuationClassification.UNRELATED_HUMAN_CONTINUATION


def test_legacy_bare_id_for_a_non_per_tool_proposal_stays_unrelated() -> None:
    port = _port(_PENDING, operation_id=BARE_ID)
    disposition, _ = _eval_gate(port=port, operation_id="orch.hitl.effect.r2")
    assert disposition is MseHitlEffectGateDisposition.PROCEED


def test_per_tool_id_pending_still_blocks_as_before() -> None:
    port = _port(_PENDING, operation_id=_PER_TOOL)
    assert _classify(port) is EffectContinuationClassification.POST_HITL_NOT_RESUMED
    disposition, _ = _eval_gate(port=port, operation_id=_PER_TOOL)
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_per_tool_id_resumed_with_matching_grant_still_proceeds() -> None:
    port = _port(_RESUMED, operation_id=_PER_TOOL)
    disposition, _ = _eval_gate(port=port, operation_id=_PER_TOOL, grant=_grant(operation_id=_PER_TOOL))
    assert disposition is MseHitlEffectGateDisposition.PROCEED


def test_other_tool_per_tool_id_stays_unrelated() -> None:
    port = _port(_PENDING, operation_id=f"{BARE_ID}:other.tool")
    assert _classify(port) is EffectContinuationClassification.UNRELATED_HUMAN_CONTINUATION
