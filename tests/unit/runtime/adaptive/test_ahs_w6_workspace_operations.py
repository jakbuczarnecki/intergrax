# © Artur Czarnecki. All rights reserved.

"""AHS-W6-03/04: workspace activation identity is idempotent; only a canary record takes traffic."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.runtime.adaptive.activation_consistency import ActivationOperationConflictError
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_mutation_store import (
    InMemoryAdaptiveProfileMutationStore,
    SQLiteAdaptiveProfileMutationStore,
)
from intergrax.runtime.adaptive.profile_pointer_store import (
    InMemoryProfileActivePointerStore,
    SQLiteProfileActivePointerStore,
)
from intergrax.runtime.adaptive.profile_version_store import (
    InMemoryProfileVersionStore,
    SQLiteProfileVersionStore,
)

pytestmark = pytest.mark.unit

_KEY = {"tenant_id": "t", "task_class": "tc", "artifact_type": ProfileArtifactType.ORCHESTRATION}


@pytest.mark.parametrize("durable", [False, True])
def test_a_repeated_workspace_operation_has_one_effect(tmp_path: Path, durable: bool) -> None:
    if durable:
        store = SQLiteAdaptiveProfileMutationStore(tmp_path / "p.db")
        versions = SQLiteProfileVersionStore(tmp_path / "p.db")
        pointers = SQLiteProfileActivePointerStore(tmp_path / "p.db")
    else:
        versions = InMemoryProfileVersionStore()
        pointers = InMemoryProfileActivePointerStore()
        store = InMemoryAdaptiveProfileMutationStore(version_store=versions, pointer_store=pointers)
    for version_id, status in (("v0", ProfileVersionStatus.ACTIVE), ("v1", ProfileVersionStatus.CANARY)):
        versions.create_from_draft(
            ProfileVersionDraft(
                version_id=version_id,
                artifact_type=ProfileArtifactType.ORCHESTRATION,
                artifact_payload={},
                created_by="test",
                status=status,
            ),
            tenant_id="t",
            task_class="tc",
        )
    pointers.swap_active(new_active_version_id="v0", expected_active_version_id=None, **_KEY)
    apply = {
        **_KEY,
        "workspace_id": "w",
        "target_version_id": "v1",
        "expected_active_version_id": "v0",
        "operation_id": "op-1",
    }
    first = store.commit_workspace_apply(**apply)
    assert store.commit_workspace_apply(**apply) == first
    with pytest.raises(ActivationOperationConflictError):
        store.commit_workspace_apply(**{**apply, "workspace_id": "w2"})

    rollback = {**_KEY, "workspace_id": "w", "expected_active_version_id": "v1", "operation_id": "op-2"}
    restored = store.commit_workspace_rollback(**rollback)
    assert restored.active_version_id == "v0"
    assert store.commit_workspace_rollback(**rollback) == restored
