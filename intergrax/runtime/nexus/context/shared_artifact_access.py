# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Read of one shared artifact with its provenance (IIS-W4-03).

``SharedTaskContext`` holds the reference; the content is resolved only through the governed
artifact port, which owns the permission, tenant and audit decision. Nothing here writes.
"""

from __future__ import annotations

from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.artifact_ref import ArtifactDigestMismatchError
from intergrax.runtime.nexus.artifacts.governed_access import (
    ArtifactAccessContext,
    ArtifactAccessDenied,
    ArtifactAccessError,
    ArtifactCrossRunGrant,
    ArtifactReadRequest,
    GovernedArtifactContent,
    GovernedArtifactReadPort,
)
from intergrax.runtime.nexus.context.shared_task_context import (
    SharedArtifactEntry,
    SharedArtifactRefusal,
    SharedArtifactRefused,
    load_shared_task_context,
)
from intergrax.runtime.task.task import Task


def read_shared_artifact(
    task: Task,
    label: str,
    *,
    port: GovernedArtifactReadPort,
    access_context: ArtifactAccessContext,
    accepted_revision: GoalRevisionRef | None = None,
    expected_label_version: int | None = None,
    workspace_id: str | None = None,
    cross_run_grant: ArtifactCrossRunGrant | None = None,
) -> tuple[SharedArtifactEntry, GovernedArtifactContent]:
    """Return the current reference and its verified content, or raise ``SharedArtifactRefused``."""
    shared = load_shared_task_context(task)
    entry = None if shared is None else shared.artifacts.get(label.strip())
    if entry is None:
        raise SharedArtifactRefused(SharedArtifactRefusal.UNRESOLVABLE, label, "no such reference")
    if access_context.tenant_id != task.tenant_id:
        raise SharedArtifactRefused(SharedArtifactRefusal.FOREIGN_TENANT, label)
    if access_context.task_id != task.task_id:
        raise SharedArtifactRefused(SharedArtifactRefusal.FOREIGN_TASK, label)
    reason = entry.refusal(tenant_id=task.tenant_id, task_id=task.task_id, accepted_revision=accepted_revision)
    if reason is not None:
        raise SharedArtifactRefused(reason, label)
    if expected_label_version is not None and expected_label_version != entry.label_version:
        raise SharedArtifactRefused(SharedArtifactRefusal.SUPERSEDED, label, "the label was rewritten")
    if entry.artifact_class is None or entry.artifact_version is None or entry.content_digest is None:
        raise SharedArtifactRefused(SharedArtifactRefusal.UNRESOLVABLE, label, "not a durable reference")
    try:
        # Latest version on purpose: a newer stored version supersedes the shared reference.
        found = port.read(
            access_context,
            ArtifactReadRequest(
                artifact_class=entry.artifact_class,
                tenant_id=task.tenant_id,
                artifact_id=entry.artifact_id,
                workspace_id=workspace_id,
            ),
            cross_run_grant=cross_run_grant,
        )
    except ArtifactAccessDenied as exc:
        denied = (
            SharedArtifactRefusal.FOREIGN_TENANT
            if exc.reason_code == "tenant_mismatch"
            else SharedArtifactRefusal.UNAUTHORIZED
        )
        raise SharedArtifactRefused(denied, label, exc.reason_code) from exc
    except (ArtifactAccessError, ArtifactDigestMismatchError, KeyError) as exc:
        raise SharedArtifactRefused(SharedArtifactRefusal.UNRESOLVABLE, label, type(exc).__name__) from exc
    if found.ref.version != entry.artifact_version or found.ref.content_digest != entry.content_digest:
        raise SharedArtifactRefused(SharedArtifactRefusal.SUPERSEDED, label, "the store holds a newer version")
    return entry, found


__all__ = ["read_shared_artifact"]
