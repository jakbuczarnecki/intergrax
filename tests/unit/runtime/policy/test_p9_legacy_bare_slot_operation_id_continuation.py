# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P9: pause state stored with the bare slot operation id stays blocking.

Before the slot enforcement request carried the slot action, continuations and grants were stored
with the bare slot operation. Against the current per-slot proposal such a pause must not be read as
an unrelated pause (a fresh ALLOW would proceed without the human answer) and no old grant covers
the new id, so the effect needs a new approval. Also covers the grant-side legacy rule and the
recovery path (carry-over notes of the PR 1858 review).
"""

from __future__ import annotations

import pytest
from intergrax.contracts.execution_continuation import ExecutionContinuationLifecycleState
from intergrax.contracts.orchestration_graph_slot_mse_operation import (
    ORCHESTRATION_GRAPH_SLOT_ACTION_PREFIX,
)
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.runtime.execution.continuation.composition import wire_execution_continuation_port
from intergrax.runtime.execution.continuation.persistence import InMemoryExecutionContinuationStateStore
from intergrax.runtime.policy.mse_hitl_effect_gate import (
    EffectContinuationClassification,
    MseHitlEffectGateDisposition,
    resolve_canonical_continuation_authority,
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

_BARE = "slot:custom.slot.a"
_PER_SLOT = f"{ORCHESTRATION_GRAPH_SLOT_ACTION_PREFIX}:{_BARE}"
_OTHER_BARE = "slot:custom.slot.b"
_PENDING = ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN
_RESUMED = ExecutionContinuationLifecycleState.RESUMED


def _port(state, *, operation_id: str, **fields) -> _FakeContinuationPort:
    port = _FakeContinuationPort()
    port.seed(state=state, governed_correlation=_correlation(operation_id=operation_id, **fields))
    return port


def _classify(port, *, resource_scope=_RESOURCE, scope_id=_SCOPE_1):
    return resolve_effect_continuation_context(
        port,
        side_effect=_side_effect(operation_id=_PER_SLOT, scope_id=scope_id),
        operation_id=_PER_SLOT,
        resource_scope=resource_scope,
    ).classification


def _gate(port, *, grant=None, action=PolicyAction.ALLOW):
    return _eval_gate(port=port, operation_id=_PER_SLOT, grant=grant, action=action)


# --- legacy pending continuation ---


def test_legacy_bare_slot_id_pending_unanswered_with_fresh_allow_blocks() -> None:
    disposition, _ = _gate(_port(_PENDING, operation_id=_BARE))
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_legacy_bare_slot_id_resumed_with_old_grant_blocks() -> None:
    port = _port(_RESUMED, operation_id=_BARE)
    disposition, task = _gate(port, grant=_grant(operation_id=_BARE))
    assert disposition is MseHitlEffectGateDisposition.BLOCK
    assert task.runtime.governance.governed_continuation_grant is None


def test_legacy_bare_slot_id_resumed_without_grant_blocks() -> None:
    disposition, _ = _gate(_port(_RESUMED, operation_id=_BARE))
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_legacy_bare_slot_id_with_missing_optional_fields_blocks() -> None:
    port = _port(
        _PENDING,
        operation_id=_BARE,
        side_effect_scope_id=None,
        side_effect_scope_digest=None,
        resource_scope=None,
    )
    assert _classify(port) is EffectContinuationClassification.POST_HITL_NOT_RESUMED
    disposition, _ = _gate(port)
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_legacy_bare_slot_id_with_different_scope_stays_unrelated() -> None:
    port = _port(_PENDING, operation_id=_BARE, side_effect_scope_id=_SCOPE_2)
    assert _classify(port) is EffectContinuationClassification.UNRELATED_HUMAN_CONTINUATION
    disposition, _ = _gate(port)
    assert disposition is MseHitlEffectGateDisposition.PROCEED


def test_legacy_bare_slot_id_with_different_resource_scope_stays_unrelated() -> None:
    port = _port(_PENDING, operation_id=_BARE, resource_scope="other-resource")
    assert _classify(port) is EffectContinuationClassification.UNRELATED_HUMAN_CONTINUATION


def test_other_slots_bare_id_stays_unrelated() -> None:
    port = _port(_PENDING, operation_id=_OTHER_BARE)
    assert _classify(port) is EffectContinuationClassification.UNRELATED_HUMAN_CONTINUATION


def test_bare_slot_id_for_a_non_slot_proposal_stays_unrelated() -> None:
    port = _port(_PENDING, operation_id=_BARE)
    disposition, _ = _eval_gate(port=port, operation_id="orch.hitl.effect.r2")
    assert disposition is MseHitlEffectGateDisposition.PROCEED


def test_per_slot_id_pending_still_blocks_as_before() -> None:
    port = _port(_PENDING, operation_id=_PER_SLOT)
    assert _classify(port) is EffectContinuationClassification.POST_HITL_NOT_RESUMED
    disposition, _ = _gate(port)
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_per_slot_id_resumed_with_matching_grant_still_proceeds() -> None:
    port = _port(_RESUMED, operation_id=_PER_SLOT)
    disposition, task = _gate(port, grant=_grant(operation_id=_PER_SLOT))
    assert disposition is MseHitlEffectGateDisposition.PROCEED
    assert task.runtime.governance.governed_continuation_grant is None


def test_legacy_grant_never_authorizes_a_resumed_per_slot_continuation() -> None:
    port = _port(_RESUMED, operation_id=_PER_SLOT)
    disposition, _ = _gate(port, grant=_grant(operation_id=_BARE))
    assert disposition is MseHitlEffectGateDisposition.BLOCK


# --- leftover grant (review note 4a) ---


def _no_continuation() -> _FakeContinuationPort:
    return _FakeContinuationPort()


@pytest.mark.parametrize("grant_operation_id", [_PER_SLOT, _BARE])
def test_leftover_grant_blocks_when_there_is_no_continuation(grant_operation_id: str) -> None:
    disposition, task = _gate(_no_continuation(), grant=_grant(operation_id=grant_operation_id))
    assert disposition is MseHitlEffectGateDisposition.BLOCK
    assert task.runtime.governance.governed_continuation_grant is None


@pytest.mark.parametrize("grant_operation_id", [_PER_SLOT, _BARE])
def test_leftover_grant_blocks_when_the_continuation_is_unrelated(grant_operation_id: str) -> None:
    port = _port(_PENDING, operation_id=_OTHER_BARE)
    assert _classify(port) is EffectContinuationClassification.UNRELATED_HUMAN_CONTINUATION
    disposition, task = _gate(port, grant=_grant(operation_id=grant_operation_id))
    assert disposition is MseHitlEffectGateDisposition.BLOCK
    assert task.runtime.governance.governed_continuation_grant is None


@pytest.mark.parametrize("grant_operation_id", [_OTHER_BARE, f"{ORCHESTRATION_GRAPH_SLOT_ACTION_PREFIX}:{_OTHER_BARE}"])
def test_leftover_grant_of_another_slot_neither_blocks_nor_is_cleared(grant_operation_id: str) -> None:
    grant = _grant(operation_id=grant_operation_id)
    disposition, task = _gate(_no_continuation(), grant=grant)
    assert disposition is MseHitlEffectGateDisposition.PROCEED
    assert task.runtime.governance.governed_continuation_grant == grant


def test_legacy_grant_with_different_scope_neither_blocks_nor_is_cleared() -> None:
    grant = _grant(operation_id=_BARE, side_effect_scope_id=_SCOPE_2)
    disposition, task = _gate(_no_continuation(), grant=grant)
    assert disposition is MseHitlEffectGateDisposition.PROCEED
    assert task.runtime.governance.governed_continuation_grant == grant


def test_legacy_grant_with_different_resource_scope_neither_blocks_nor_is_cleared() -> None:
    grant = _grant(operation_id=_BARE, resource_scope="other-resource")
    disposition, task = _gate(_no_continuation(), grant=grant)
    assert disposition is MseHitlEffectGateDisposition.PROCEED
    assert task.runtime.governance.governed_continuation_grant == grant


def test_legacy_grant_is_not_a_leftover_for_a_non_slot_proposal() -> None:
    grant = _grant(operation_id=_BARE)
    disposition, _ = _eval_gate(port=_no_continuation(), operation_id="orch.hitl.effect.r2", grant=grant)
    assert disposition is MseHitlEffectGateDisposition.PROCEED


def test_legacy_grant_without_continuation_is_cleared_on_deny() -> None:
    disposition, task = _gate(_no_continuation(), grant=_grant(operation_id=_BARE), action=PolicyAction.DENY)
    assert disposition is MseHitlEffectGateDisposition.BLOCK
    assert task.runtime.governance.governed_continuation_grant is None


# --- resolve_canonical_continuation_authority (review note 4b) ---


def test_canonical_authority_requires_the_operation_id() -> None:
    port = _port(_RESUMED, operation_id=_BARE)
    with pytest.raises(TypeError):
        resolve_canonical_continuation_authority(  # type: ignore[call-arg]
            port,
            side_effect=_side_effect(operation_id=_PER_SLOT),
            grant=_grant(operation_id=_BARE),
        )


def test_legacy_grant_does_not_match_itself_for_canonical_authority() -> None:
    port = _port(_RESUMED, operation_id=_BARE)
    view = resolve_canonical_continuation_authority(
        port,
        side_effect=_side_effect(operation_id=_PER_SLOT),
        grant=_grant(operation_id=_BARE),
        operation_id=_PER_SLOT,
    )
    assert view is None


def test_legacy_resumed_continuation_is_not_canonical_authority() -> None:
    port = _port(_RESUMED, operation_id=_BARE)
    assert (
        resolve_canonical_continuation_authority(
            port,
            side_effect=_side_effect(operation_id=_PER_SLOT),
            grant=None,
            operation_id=_PER_SLOT,
        )
        is None
    )


def test_per_slot_resumed_continuation_with_matching_grant_is_canonical_authority() -> None:
    port = _port(_RESUMED, operation_id=_PER_SLOT)
    view = resolve_canonical_continuation_authority(
        port,
        side_effect=_side_effect(operation_id=_PER_SLOT),
        grant=_grant(operation_id=_PER_SLOT),
        operation_id=_PER_SLOT,
    )
    assert view is not None


# --- recovery path (review note 4c), real continuation store ---


def _real_port_with_legacy_resumed():
    store = InMemoryExecutionContinuationStateStore()
    port = wire_execution_continuation_port(state_store=store)
    legacy = _FakeContinuationPort().seed(
        continuation_id="gcr_legacy",
        state=_RESUMED,
        governed_correlation=_correlation(continuation_id="gcr_legacy", operation_id=_BARE),
    )
    assert store.begin_current_episode_if_predecessor_allows(legacy) is True
    return store, port


def test_legacy_resume_then_policy_allow_blocks_the_execution() -> None:
    _store, port = _real_port_with_legacy_resumed()
    disposition, _ = _gate(port)
    assert disposition is MseHitlEffectGateDisposition.BLOCK
    disposition, _ = _gate(port, grant=_grant(operation_id=_BARE, continuation_request_id="gcr_legacy"))
    assert disposition is MseHitlEffectGateDisposition.BLOCK


def test_legacy_resume_then_new_per_slot_approval_lets_the_effect_proceed() -> None:
    store, port = _real_port_with_legacy_resumed()

    # Policy now requires a human: the gate asks for HITL, which opens a successor episode.
    disposition, _ = _gate(port, action=PolicyAction.REQUIRE_HUMAN)
    assert disposition is MseHitlEffectGateDisposition.REQUIRE_HITL
    waiting = _FakeContinuationPort().seed(
        continuation_id="gcr_new",
        state=_PENDING,
        governed_correlation=_correlation(continuation_id="gcr_new", operation_id=_PER_SLOT),
    )
    assert store.begin_current_episode_if_predecessor_allows(waiting) is True

    # Unanswered: still blocked even with a fresh ALLOW.
    disposition, _ = _gate(port)
    assert disposition is MseHitlEffectGateDisposition.BLOCK

    # Approved and resumed, with the new per-slot grant: the effect proceeds and the grant is consumed.
    resumed = waiting.model_copy(update={"lifecycle_state": _RESUMED, "revision": waiting.revision + 1})
    assert store.compare_and_swap(continuation_id="gcr_new", expected=waiting, updated=resumed) is True
    disposition, task = _gate(
        port,
        grant=_grant(operation_id=_PER_SLOT, continuation_request_id="gcr_new"),
    )
    assert disposition is MseHitlEffectGateDisposition.PROCEED
    assert task.runtime.governance.governed_continuation_grant is None
