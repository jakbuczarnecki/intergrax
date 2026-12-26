# © Artur Czarnecki. All rights reserved.

"""Bridge Nexus SharedTaskContext ↔ contracts SharedContextView."""

from __future__ import annotations

from typing import Any

from intergrax.contracts.shared_context import SharedArtifactRef, SharedContextView
from intergrax.runtime.nexus.context.shared_task_context import (
    SharedArtifactEntry,
    SharedArtifactRefusal,
    SharedArtifactRefused,
    SharedTaskContext,
    get_or_create_shared_task_context,
    load_shared_task_context,
    save_shared_task_context,
)


def _artifact_to_ref(entry: SharedArtifactEntry) -> SharedArtifactRef:
    return SharedArtifactRef(
        artifact_id=entry.artifact_id,
        kind=entry.kind,
        size_bytes=entry.size_bytes,
    )


def _ref_to_entry(ref: SharedArtifactRef) -> SharedArtifactEntry:
    return SharedArtifactEntry(
        artifact_id=ref.artifact_id,
        kind=ref.kind,
        size_bytes=ref.size_bytes,
    )


def view_from_backing(backing: SharedTaskContext) -> SharedContextView:
    return SharedContextView(
        task_id=backing.task_id,
        version=backing.version,
        memory_namespace=backing.memory_namespace,
        artifacts={key: _artifact_to_ref(entry) for key, entry in backing.artifacts.items()},
        structured_outputs=dict(backing.structured_outputs),
        entry_versions=dict(backing.entry_versions),
        updated_by=dict(backing.updated_by),
    )


def _require_bound_to(backing: SharedTaskContext, task_id: str) -> None:
    """A context stored for one task is never read or replaced by another."""
    if backing.task_id != task_id:
        raise SharedArtifactRefused(SharedArtifactRefusal.FOREIGN_TASK, "shared_task_context")


def view_from_task_metadata(task_or_metadata: Any, *, task_id: str) -> SharedContextView:
    backing = get_or_create_shared_task_context(task_or_metadata, task_id=task_id)
    _require_bound_to(backing, task_id)
    return view_from_backing(backing)


def load_view(task_or_metadata: Any, *, task_id: str) -> SharedContextView | None:
    """The stored context of ``task_id``; a context stored for another task is refused."""
    backing = load_shared_task_context(task_or_metadata)
    if backing is None:
        return None
    _require_bound_to(backing, task_id)
    return view_from_backing(backing)


def _merged_entry(prior: SharedArtifactEntry | None, ref: SharedArtifactRef) -> SharedArtifactEntry:
    """Keep provenance for an unchanged reference; a replaced one has unknown provenance."""
    if prior is None:
        return _ref_to_entry(ref)
    if (prior.artifact_id, prior.kind, prior.size_bytes) == (ref.artifact_id, ref.kind, ref.size_bytes):
        return prior
    return _ref_to_entry(ref).model_copy(update={"label_version": prior.label_version + 1})


def persist_view(task_or_metadata: Any, view: SharedContextView) -> None:
    """Persist a view without dropping what the view does not expose (messages, provenance)."""
    prior = load_shared_task_context(task_or_metadata)
    if prior is not None:
        _require_bound_to(prior, view.task_id)
    prior_artifacts = prior.artifacts if prior is not None else {}
    backing = SharedTaskContext(
        task_id=view.task_id,
        version=view.version,
        memory_namespace=view.memory_namespace,
        artifacts={key: _merged_entry(prior_artifacts.get(key), ref) for key, ref in view.artifacts.items()},
        messages=list(prior.messages) if prior is not None else [],
        structured_outputs=dict(view.structured_outputs),
        entry_versions=dict(view.entry_versions),
        updated_by=dict(view.updated_by),
    )
    save_shared_task_context(task_or_metadata, backing)
