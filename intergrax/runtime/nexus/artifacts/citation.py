# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Citation of the artifacts an execution produced, proven by the artifact store (IIS-W6-07).

A citation is the existing artifact reference in ``AgentExecutionResult.evidence``. Only tool-produced
artifacts are cited automatically: the receipt stage and Council admission accept no other.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from pydantic import ValidationError

from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.runtime.nexus.artifacts.context_reference import ArtifactReferenceToken
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.store_base import ArtifactStore

ARTIFACT_REFERENCE_EVIDENCE_KEY = "artifact_ref"
MAX_AUTOMATIC_CITATIONS = 32
CITATION_UNAVAILABLE_WARNING = "artifact citation unavailable: the artifact store is unreadable"
CITATION_LIMIT_WARNING = "artifact citation truncated at the limit"

logger = logging.getLogger(__name__)


def read_artifact_store[T](read: Callable[[], T]) -> T | None:
    """One store read after finished work: any store failure is ``None``, never a failed run.

    Stores raise their own backend errors; cancellation and other ``BaseException`` propagate.
    """
    try:
        return read()
    except Exception:
        logger.warning("artifact store read failed", exc_info=True)
        return None


def cited_reference(entry: object) -> ArtifactReferenceToken | None:
    """The well-formed artifact reference of one evidence entry, if it holds one."""
    if not isinstance(entry, dict) or ARTIFACT_REFERENCE_EVIDENCE_KEY not in entry:
        return None
    try:
        return ArtifactReferenceToken.model_validate(entry[ARTIFACT_REFERENCE_EVIDENCE_KEY])
    except ValidationError:
        return None


def comparable_evidence(entry: object) -> object:
    """A citation compared by content, not by the artifact id minted for each write."""
    token = cited_reference(entry)
    return entry if token is None else {ARTIFACT_REFERENCE_EVIDENCE_KEY: token.content_digest}


def produced_by_attempt(artifact: Artifact, *, tenant_id: str, task_id: str, run_id: str, attempt_id: str) -> bool:
    """True when the stored record proves a tool wrote it for this tenant, task, run and attempt."""
    lineage = artifact.lineage
    producer = artifact.producer
    if lineage is None or producer is None or not producer.created_by_tool_id:
        return False
    return (
        artifact.tenant_id == tenant_id
        and artifact.run_id == run_id
        and lineage.run_id == run_id
        and lineage.task_id == task_id
        and lineage.attempt_id == attempt_id
    )


def cite_produced_artifacts(
    result: AgentExecutionResult,
    store: ArtifactStore,
    *,
    tenant_id: str,
    task_id: str | None,
    run_id: str,
    attempt_id: str,
    execution_ids: frozenset[str],
) -> None:
    """Add a citation for each artifact these executions produced and the result does not cite yet."""
    if task_id is None or not execution_ids:
        return
    produced = read_artifact_store(
        lambda: [
            artifact
            for latest in store.list_for_run(tenant_id, run_id)
            for artifact in store.list_versions(tenant_id, latest.artifact_id)
            if produced_by_attempt(artifact, tenant_id=tenant_id, task_id=task_id, run_id=run_id, attempt_id=attempt_id)
            and artifact.lineage is not None
            and artifact.lineage.execution_id in execution_ids
        ]
    )
    if produced is None:
        result.warnings.append(CITATION_UNAVAILABLE_WARNING)
        return
    known = {
        (token.artifact_id, token.version) for entry in result.evidence if (token := cited_reference(entry)) is not None
    }
    new = sorted(
        (item for item in produced if (item.artifact_id, item.version) not in known),
        key=lambda item: (item.created_at_utc, item.artifact_id, item.version),
    )
    if len(new) > MAX_AUTOMATIC_CITATIONS:
        result.warnings.append(CITATION_LIMIT_WARNING)
    for artifact in new[:MAX_AUTOMATIC_CITATIONS]:
        token = ArtifactReferenceToken(
            tenant_id=artifact.tenant_id,
            artifact_class=artifact.artifact_class,
            artifact_id=artifact.artifact_id,
            version=artifact.version,
            content_digest=artifact.content_digest,
        )
        result.evidence.append({ARTIFACT_REFERENCE_EVIDENCE_KEY: token.model_dump(mode="json")})


__all__ = [
    "ARTIFACT_REFERENCE_EVIDENCE_KEY",
    "CITATION_LIMIT_WARNING",
    "CITATION_UNAVAILABLE_WARNING",
    "MAX_AUTOMATIC_CITATIONS",
    "cite_produced_artifacts",
    "cited_reference",
    "comparable_evidence",
    "produced_by_attempt",
    "read_artifact_store",
]
