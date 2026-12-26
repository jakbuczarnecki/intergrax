# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 (M-5): one LAB host composes promotion and the data lifecycle from repository parts.

LAB evidence only. Both compositions share the archive and the promotion journal.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.runtime_policy import PolicyAction
from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import AdasDataLifecycleRefused
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import PromotionStage
from intergrax.runtime.adaptive.control_plane_governance import AhiGovernanceBlockedError
from intergrax.runtime.execution.root_execution_production_composition import build_production_root_execution_port
from intergrax.runtime.governance.contracts.stage_approval import StageApprovalError
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_03_shadow_execution import (
    _compose,
    _MarkerAgent,
    _promote,
    _registry,
    _request,
    _settings,
)
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_06_data_lifecycle import (
    _compose_lifecycle,
    _Host,
    _lab_stores,
)
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _SCOPE, _world

pytestmark = pytest.mark.integration

_FOREIGN = RequestIdentity(tenant_id="tenant-b", user_id="operator-b")
_OWN = RequestIdentity(tenant_id="tenant-a", user_id="operator-a")


async def test_one_lab_host_promotes_and_keeps_its_data_behind_authorisation(tmp_path: Path) -> None:
    world = await _world(tmp_path)
    port = build_production_root_execution_port(_registry(_MarkerAgent()))
    composition = _compose(world, tmp_path, _settings(port))
    (tmp_path / "data").mkdir()
    data = _Host(tmp_path / "data")
    lifecycle = _compose_lifecycle(
        data,
        _lab_stores(
            data, tmp_path / "data", archive=composition.bridge.archive, promotion_journal=composition.bridge.journal
        ),
    )
    archive = composition.bridge.archive

    # Over-permission on promotion: the requester cannot approve their own stage.
    request = _request(composition, world, PromotionStage.SHADOW)
    scope = composition.bridge.approval_scope(request, prior_operations={})
    with pytest.raises(StageApprovalError):
        composition.stage_approvals.grant(
            scope, approver_id=request.requested_by, requested_by=request.requested_by, timeout=timedelta(hours=1)
        )
    shadow = _promote(composition, world, PromotionStage.SHADOW, {})

    assert composition.shadow is not None
    with pytest.raises(AhiGovernanceBlockedError):
        await composition.shadow.run(_FOREIGN, shadow_operation_id=shadow.operation_id, **_SCOPE)
    assert composition.bridge.journal.shadow_run(shadow.operation_id, **_SCOPE) is None
    assert (await composition.shadow.run(_OWN, shadow_operation_id=shadow.operation_id, **_SCOPE)).passed

    def purge(principal: RequestIdentity, operation: str) -> object:
        return lifecycle.purge(principal=principal, operation_id=operation, active_search_run_ids=frozenset(), **_SCOPE)

    # Cross-tenant: a foreign administrator reaches nothing.
    with pytest.raises(AdasDataLifecycleRefused):
        purge(_FOREIGN, "purge-foreign")
    with pytest.raises(AdasDataLifecycleRefused):
        lifecycle.place_legal_hold(world.candidate_id, principal=_FOREIGN, operation_id="hold-foreign", **_SCOPE)
    # Over-permission: a principal of the tenant whom the policy does not allow.
    data.policy.action = PolicyAction.DENY
    with pytest.raises(AdasDataLifecycleRefused):
        purge(_OWN, "purge-denied")
    with pytest.raises(AdasDataLifecycleRefused):
        lifecycle.compact(principal=_OWN, operation_id="compact-denied", active_search_run_ids=frozenset(), **_SCOPE)
    with pytest.raises(AdasDataLifecycleRefused):
        lifecycle.release_legal_hold(world.candidate_id, principal=_OWN, operation_id="release-denied", **_SCOPE)

    assert archive.get_latest_candidate_snapshot(world.candidate_id, **_SCOPE) is not None
    assert composition.bridge.journal.get(shadow.operation_id, **_SCOPE) is not None
