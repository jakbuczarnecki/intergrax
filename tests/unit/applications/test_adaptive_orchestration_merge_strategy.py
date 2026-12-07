# © Artur Czarnecki. All rights reserved.

"""G-MS: an orchestration profile version applies its merge strategy to the composed runtime."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.applications._shared.adaptive_runtime_bridge import apply_resolved_profile_versions_to_runtime_config
from intergrax.applications._shared.orchestration_wiring import resolve_orchestration_runtime_settings
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_resolution import ResolvedProfileVersions
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore

pytestmark = pytest.mark.unit


def _compose(payload: dict[str, object]) -> ApplicationEnvironmentProfile:
    version = InMemoryProfileVersionStore().create_from_draft(
        ProfileVersionDraft(
            version_id="orch-v1",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload=payload,
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id="tenant-a",
        task_class="merge-lab",
    )
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="g-ms")
    apply_resolved_profile_versions_to_runtime_config(
        SimpleNamespace(rag_profile=None, policy_bundle=None),
        env=env,
        resolved=ResolvedProfileVersions(
            tenant_id="tenant-a",
            task_class="merge-lab",
            active={ProfileArtifactType.ORCHESTRATION.value: version},
        ),
    )
    return env


@pytest.mark.parametrize("strategy", list(MergeStrategy))
def test_profile_version_merge_strategy_reaches_runtime_settings(strategy: MergeStrategy) -> None:
    env = _compose({"merge_strategy": strategy.value})
    assert resolve_orchestration_runtime_settings(env).merge_strategy is strategy


@pytest.mark.parametrize("value", ["not-a-strategy", "", 7, None, ["last_wins"]])
def test_unknown_merge_strategy_value_leaves_the_base_profile(value: object) -> None:
    base = ApplicationEnvironmentProfile.lab_defaults(profile_id="g-ms")
    env = _compose({"merge_strategy": value})
    assert env.orchestration_profile.merge_strategy == base.orchestration_profile.merge_strategy
