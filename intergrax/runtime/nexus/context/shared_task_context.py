# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Cross-agent shared task payload (architecture §42.14.1, Phase I.3)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Dict, Optional  # noqa: F401, UP035

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.accepted_goal import GoalRevisionRef
from intergrax.contracts.agent_message import AgentMessage
from intergrax.contracts.artifact_ref import ArtifactClass
from intergrax.contracts.task_metadata_keys import TaskMetadataKey
from intergrax.runtime.nexus.artifacts.models import TraceArtifactRef

DEFAULT_SHARED_MEMORY_NAMESPACE = "shared"


class SharedArtifactRefusal(StrEnum):
    """Why a shared artifact reference is not handed out or replaced."""

    FOREIGN_TENANT = "foreign_tenant"
    FOREIGN_TASK = "foreign_task"
    STALE_REVISION = "stale_revision"
    UNKNOWN_REVISION = "unknown_revision"
    SUPERSEDED = "superseded"
    UNAUTHORIZED = "unauthorized"
    UNRESOLVABLE = "unresolvable"
    NOT_PRODUCER = "not_producer"


class SharedArtifactRefused(ValueError):
    """A typed refusal of one shared artifact operation."""

    def __init__(self, reason: SharedArtifactRefusal, label: str, detail: str = "") -> None:
        super().__init__(f"shared artifact refused ({reason.value}): {label} {detail}".rstrip())
        self.reason = reason
        self.label = label


class SharedArtifactEntry(BaseModel):
    """Lightweight artifact reference keyed in ``SharedTaskContext.artifacts``.

    ``None`` means the provenance is unknown; it is never derived after the write.
    """

    model_config = ConfigDict(frozen=True)

    artifact_id: str
    kind: str
    size_bytes: int = 0
    tenant_id: str | None = None
    task_id: str | None = None
    producer_agent_id: str | None = None
    execution_id: str | None = None
    goal_revision: GoalRevisionRef | None = None
    content_digest: str | None = None
    artifact_class: ArtifactClass | None = None
    artifact_version: int | None = None
    label_version: int = 1

    def refusal(
        self,
        *,
        tenant_id: str,
        task_id: str,
        accepted_revision: GoalRevisionRef | None,
    ) -> SharedArtifactRefusal | None:
        """Scope and currency check; permission stays with the governed artifact port."""
        if self.tenant_id is not None and self.tenant_id != tenant_id:
            return SharedArtifactRefusal.FOREIGN_TENANT
        if self.task_id is not None and self.task_id != task_id:
            return SharedArtifactRefusal.FOREIGN_TASK
        if accepted_revision is None:
            return None
        if self.goal_revision is None:
            return SharedArtifactRefusal.UNKNOWN_REVISION
        if self.goal_revision != accepted_revision:
            return SharedArtifactRefusal.STALE_REVISION
        return None

    @classmethod
    def from_ref(cls, ref: TraceArtifactRef) -> SharedArtifactEntry:
        return cls(
            artifact_id=ref.artifact_id,
            kind=ref.kind,
            size_bytes=ref.size_bytes,
        )


class SharedTaskContext(BaseModel):
    """
    Nexus-owned cross-agent payload for one task.

    Writes MUST go through ``ContextManager`` — not agent globals or direct stores.
    """

    task_id: str
    artifacts: dict[str, SharedArtifactEntry] = Field(default_factory=dict)
    structured_outputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    entry_versions: dict[str, int] = Field(default_factory=dict)
    updated_by: dict[str, str] = Field(default_factory=dict)
    memory_namespace: str = DEFAULT_SHARED_MEMORY_NAMESPACE
    messages: list[AgentMessage] = Field(default_factory=list)
    # History of superseded node outputs; never distributed to agents.
    withdrawn_outputs: list[dict[str, Any]] = Field(default_factory=list)
    version: int = 1

    def withdrawal_tombstones(self) -> list[dict[str, Any]]:
        """The withdrawal history without reasons or superseded content, safe for agent copies."""
        return [{k: item[k] for k in ("node_id", "superseded", "active")} for item in self.withdrawn_outputs]

    def withdrawn_node_ids(self) -> frozenset[str]:
        """Nodes whose recorded output is withdrawn and not recorded again since."""
        return frozenset(str(item["node_id"]) for item in self.withdrawn_outputs if item["active"])

    schema_version: str = "shared_task_context.v1"


class SharedContextConflictError(ValueError):
    """Optimistic concurrency failure on ``SharedTaskContext.version``."""


def load_shared_task_context(task_or_metadata: Any) -> SharedTaskContext | None:
    """Load shared context from ``Task`` or a metadata mapping."""
    if isinstance(task_or_metadata, SharedTaskContext):
        return task_or_metadata
    metadata = task_or_metadata.metadata if hasattr(task_or_metadata, "metadata") else task_or_metadata
    if not isinstance(metadata, dict):
        return None
    return load_shared_task_context_from_metadata(metadata)


def load_shared_task_context_from_metadata(
    metadata: dict[str, Any],
) -> SharedTaskContext | None:
    raw = metadata.get(TaskMetadataKey.SHARED_TASK_CONTEXT)
    if raw is None:
        return None
    if isinstance(raw, SharedTaskContext):
        return raw
    if isinstance(raw, dict):
        return SharedTaskContext.model_validate(raw)
    return None


def save_shared_task_context(task_or_metadata: Any, shared: SharedTaskContext) -> None:
    """Persist shared context on ``Task.metadata`` or a metadata dict."""
    prior = load_shared_task_context(task_or_metadata)
    if prior is not None and prior.task_id == shared.task_id and not shared.withdrawn_outputs:
        # A writer rebuilt from a narrower view must neither drop the history nor restore an entry.
        withdrawn = prior.withdrawn_node_ids()
        shared = shared.model_copy(
            update={
                "withdrawn_outputs": prior.withdrawn_outputs,
                "structured_outputs": {k: v for k, v in shared.structured_outputs.items() if k not in withdrawn},
            }
        )
    payload = shared.model_dump(mode="json")
    if hasattr(task_or_metadata, "metadata"):
        task_or_metadata.metadata[TaskMetadataKey.SHARED_TASK_CONTEXT] = payload
        return
    if isinstance(task_or_metadata, dict):
        task_or_metadata[TaskMetadataKey.SHARED_TASK_CONTEXT] = payload


def get_or_create_shared_task_context(task_or_metadata: Any, *, task_id: str) -> SharedTaskContext:
    existing = load_shared_task_context(task_or_metadata)
    if existing is not None:
        return existing
    return SharedTaskContext(task_id=task_id)


__all__ = [
    "DEFAULT_SHARED_MEMORY_NAMESPACE",
    "TaskMetadataKey",
    "SharedArtifactEntry",
    "SharedArtifactRefusal",
    "SharedArtifactRefused",
    "SharedContextConflictError",
    "SharedTaskContext",
    "get_or_create_shared_task_context",
    "load_shared_task_context",
    "load_shared_task_context_from_metadata",
    "save_shared_task_context",
]
