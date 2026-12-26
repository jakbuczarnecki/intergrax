# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06: the host path serves a promoted candidate only within its workspace and approval."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.adaptive_runtime_bridge import apply_adaptive_profile_to_runtime_config
from intergrax.applications._shared.adaptive_wiring import ApplicationAdaptiveWiring
from intergrax.contracts.host_profile_slices import AdaptiveProfile
from intergrax.runtime.adaptive.agent_design_search.paired_statistics import paired_t_interval
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import PromotionStage
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.profile_resolution import CanaryAuthorizationPort, ResolvedProfileVersions
from intergrax.runtime.execution.host_runtime_config import RuntimeConfig
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_03_host_canary import (
    _KEYS,
    _authority,
    _canary,
    _resolve,
)
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _activate, _World, _world

pytestmark = pytest.mark.unit

_ARTIFACT = ProfileArtifactType.ORCHESTRATION.value


def _host_resolve(
    world: _World,
    routing_key: str,
    *,
    workspace_id: str | None,
    authorization: CanaryAuthorizationPort | None,
) -> ResolvedProfileVersions:
    profile = AdaptiveProfile(
        enabled=True, mode="apply", canary_tenant_allowlist=["tenant-a"], canary_traffic_percent=100.0
    )
    wiring = ApplicationAdaptiveWiring(
        profile=profile,
        profile_version_store=world.versions,
        pointer_store=world.pointers,
        lifecycle_manager=None,
        adaptation_executor=None,
        signal_collector=None,
        governance_bridge=None,
        approval_store=None,
        domain_fragments={},
        canary_authorization=authorization,
    )
    config = apply_adaptive_profile_to_runtime_config(
        RuntimeConfig(llm_adapter=None, enable_rag=False, enable_websearch=False),
        profile,
        wiring=wiring,
        tenant_id="tenant-a",
        task_class="merge-lab",
        routing_key=routing_key,
        workspace_id=workspace_id,
    )
    assert config.resolved_profile_versions is not None
    return config.resolved_profile_versions


async def test_the_host_bridge_passes_workspace_and_authorization_to_the_canary_check() -> None:
    world, _, version_id = await _canary()
    served = {
        key
        for key in _KEYS
        if _ARTIFACT in _host_resolve(world, key, workspace_id="ws-a", authorization=_authority(world)).candidate
    }
    assert served
    key = sorted(served)[0]
    assert (
        _host_resolve(world, key, workspace_id="ws-a", authorization=_authority(world)).candidate[_ARTIFACT].version_id
        == version_id
    )
    for workspace_id, authorization in (("ws-a", None), (None, _authority(world)), ("ws-b", _authority(world))):
        resolved = _host_resolve(world, key, workspace_id=workspace_id, authorization=authorization)
        assert resolved.candidate == {}


async def test_a_workspace_override_serves_its_workspace_only_and_rollback_returns_to_the_tenant_pointer() -> None:
    world = await _world()
    activation = _activate(world)
    target = activation.request.target_version_id
    assert activation.request.stage is PromotionStage.PRODUCTION

    def active(workspace_id: str | None) -> str:
        return _resolve(world, _KEYS[0], authorization=None, workspace_id=workspace_id).active[_ARTIFACT].version_id

    assert active("ws-a") == target
    assert active("ws-b") == "baseline-v1"
    assert active(None) == "baseline-v1"
    world.rollback(activation)
    assert active("ws-a") == "baseline-v1"


def test_paired_t_interval_uses_the_student_value() -> None:
    interval = paired_t_interval([1.0, 2.0, 3.0])
    assert interval is not None
    assert interval == pytest.approx((2.0, 2.0 - 4.303 / 3**0.5, 2.0 + 4.303 / 3**0.5))
    assert paired_t_interval([1.0]) is None
