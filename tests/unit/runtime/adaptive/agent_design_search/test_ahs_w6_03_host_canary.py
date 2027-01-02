# © Artur Czarnecki. All rights reserved.

"""AHS-W6-03: host resolution gives a candidate canary traffic only within its live approval."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.host_profile_slices import AdaptiveProfile
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import PromotionStage
from intergrax.runtime.adaptive.contracts import (
    ProfileArtifactType,
    ProfileVersionDraft,
    ProfileVersionStatus,
)
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_resolution import (
    CanaryAuthorizationPort,
    ResolvedProfileVersions,
    resolve_profile_versions_for_request,
)
from intergrax.runtime.adaptive.promotion_authority import AhiCandidatePromotionAuthority
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import _World, _world

pytestmark = pytest.mark.unit

_KEYS = tuple(f"request-{number}" for number in range(60))
_ARTIFACT = ProfileArtifactType.ORCHESTRATION.value


async def _canary() -> tuple[_World, str, str]:
    """A committed 50 percent canary for tenant-a / ws-a: world, activation id, version id."""
    world = await _world()
    world.promote(PromotionStage.SHADOW)
    canary = world.promote(PromotionStage.CANARY)
    return world, canary.operation_id, canary.request.target_version_id


def _resolve(
    world: _World,
    routing_key: str,
    *,
    authorization: CanaryAuthorizationPort | None,
    workspace_id: str | None = "ws-a",
    percent: float = 100.0,
) -> ResolvedProfileVersions:
    return resolve_profile_versions_for_request(
        tenant_id="tenant-a",
        task_class="merge-lab",
        routing_key=routing_key,
        adaptive_profile=AdaptiveProfile(
            enabled=True,
            mode="apply",
            canary_tenant_allowlist=["tenant-a"],
            canary_traffic_percent=percent,
        ),
        profile_store=world.versions,
        pointer_store=world.pointers,
        workspace_id=workspace_id,
        canary_authorization=authorization,
    )


def _served(world: _World, **options: object) -> set[str]:
    """Routing keys that get the candidate."""
    return {
        key
        for key in _KEYS
        if _ARTIFACT in _resolve(world, key, **options).candidate  # type: ignore[arg-type]
    }


def _authority(world: _World, clock: Callable[[], datetime] | None = None) -> AhiCandidatePromotionAuthority:
    return AhiCandidatePromotionAuthority(
        profile_store=world.versions,
        pointer_store=world.pointers,
        mutation_store=world.bridge.mutation_store,
        approvals=world.approvals.store,
        clock=clock or world.bridge.clock,
    )


async def test_a_host_percentage_above_the_approved_one_does_not_widen_the_canary() -> None:
    world, activation_id, version_id = await _canary()
    approved = {
        key
        for key in _KEYS
        if world.bridge.route_canary(
            tenant_id="tenant-a", workspace_id="ws-a", canary_operation_id=activation_id, routing_key=key
        )
        == version_id
    }
    assert _served(world, authorization=_authority(world)) == approved
    assert 0 < len(approved) < len(_KEYS)


async def test_without_a_wired_authorization_or_workspace_the_request_keeps_the_active_version() -> None:
    world, _, _ = await _canary()
    assert _served(world, authorization=None) == set()
    assert _served(world, authorization=_authority(world), workspace_id=None) == set()
    resolved = _resolve(world, _KEYS[0], authorization=None)
    assert resolved.active[_ARTIFACT].version_id == "baseline-v1"


async def test_another_workspace_of_the_same_tenant_gets_no_canary_traffic() -> None:
    world, _, _ = await _canary()
    assert _served(world, authorization=_authority(world), workspace_id="ws-b") == set()


async def test_an_expired_approval_ends_host_canary_traffic() -> None:
    world, _, _ = await _canary()
    later = _authority(world, lambda: datetime.now(UTC) + timedelta(hours=2))
    assert _served(world, authorization=later) == set()


async def test_a_revoked_approval_ends_host_canary_traffic() -> None:
    world, activation_id, _ = await _canary()
    assert _served(world, authorization=_authority(world))
    world.approvals.revoke(activation_id)
    assert _served(world, authorization=_authority(world)) == set()


async def test_an_ordinary_ahi_canary_still_follows_the_host_posture() -> None:
    world = await _world()
    world.versions.create_from_draft(
        ProfileVersionDraft(
            version_id="ahi-v2",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload={"merge_strategy": "first_wins"},
            parent_version_id="baseline-v1",
            created_by="ahi",
            status=ProfileVersionStatus.DRAFT,
        ),
        tenant_id="tenant-a",
        task_class="merge-lab",
    )
    lifecycle = ProfileVersionLifecycleManager(world.versions)
    lifecycle.transition("ahi-v2", target=ProfileVersionStatus.SHADOW)
    lifecycle.transition("ahi-v2", target=ProfileVersionStatus.CANARY)
    for authorization in (None, _authority(world)):
        resolved = _resolve(world, _KEYS[0], authorization=authorization, workspace_id=None)
        assert resolved.use_candidate_for_traffic is True
        assert resolved.candidate[_ARTIFACT].version_id == "ahi-v2"
