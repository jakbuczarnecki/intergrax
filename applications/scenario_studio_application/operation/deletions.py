# © Artur Czarnecki. All rights reserved.

"""What was deleted for customers, read from the deletion proofs a data directory publishes.

Only published versions count: a source that merely looks like a proof is no version of one.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from agents.scenario_factory.canonical import parse_json_strict
from agents.scenario_factory.customer.contracts import CustomerClosureProof
from agents.scenario_factory.intake import ProcessingRef
from agents.scenario_factory.intake.holding_content import holding_workspace
from agents.scenario_factory.intake.processing_contracts import DataDeletionProof
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.persistence.artifacts import media_type_for
from intergrax.collaborative_work.content_storage import artifact_content_object_key
from intergrax.contracts.collaborative_work import ArtifactContentRef

from scenario_studio_application.host.resources import COLLABORATIVE_WORK_DB, OBJECT_STORAGE_DIR
from scenario_studio_application.operation.errors import OperationRefused

_PROOFS = {media_type_for(kind): kind for kind in (DataDeletionProof, CustomerClosureProof)}


@dataclass(frozen=True)
class Deletion:
    """One proof and the scoped contents it says are gone, as ``(workspace, digest)``."""

    tenant_id: str
    proof_digest: str
    closure: bool
    targets: tuple[tuple[str, str], ...]


def content_path(data: Path, tenant_id: str, workspace_id: str, digest: str) -> Path:
    ref = ArtifactContentRef(
        content_ref="artifact-content://sha256/" + digest.removeprefix("sha256:"),
        media_type="application/octet-stream",
        integrity_digest=digest,
    )
    return data / OBJECT_STORAGE_DIR / artifact_content_object_key(tenant_id, workspace_id, ref)


def read_deletions(data: Path) -> tuple[Deletion, ...]:
    database = data / COLLABORATIVE_WORK_DB
    if not database.is_file():
        return ()
    with closing(sqlite3.connect(database)) as connection:
        rows = connection.execute(
            "SELECT tenant_id, workspace_id, record_json FROM work_artifact_versions "
            "WHERE instr(record_json, 'sfx.customer_') > 0 ORDER BY rowid"
        ).fetchall()
    found = []
    for tenant_id, workspace_id, record_json in rows:
        content = json.loads(record_json)["content_ref"]
        kind = _PROOFS.get(content["media_type"])
        if kind is not None:
            found.append(_deletion(data, tenant_id, workspace_id, content["integrity_digest"], kind))
    return tuple(found)


def _deletion(data: Path, tenant_id: str, workspace_id: str, digest: str, kind: type) -> Deletion:
    path = content_path(data, tenant_id, workspace_id, digest)
    body = path.read_bytes() if path.is_file() else None
    if body is None or "sha256:" + hashlib.sha256(body).hexdigest() != digest:
        raise OperationRefused(
            "sfx.deletions.proof_unreadable", f"the deletion proof {digest} is missing or damaged in the data directory"
        )
    # The stored bytes are the record without its own digest, which is the digest of those bytes.
    document = {**parse_json_strict(body), "canonical_digest": digest}
    if kind is DataDeletionProof:
        proof = DataDeletionProof.model_validate(document)
        scope = SfxScope(tenant_id, workspace_id)
        ref = ProcessingRef(scope, proof.work_item_id, proof.scenario_id, proof.processing_id)
        targets = [(ws, item) for item in proof.content_digests for ws in (holding_workspace(ref), workspace_id)]
    else:
        closed = CustomerClosureProof.model_validate(document)
        removed = (*closed.removed_records, *closed.removed_objects, *closed.removed_without_export)
        targets = [(item.workspace_id, item.digest) for item in removed]
    return Deletion(tenant_id, digest, kind is CustomerClosureProof, tuple(sorted(set(targets))))


def apply_deletion(data: Path, deletion: Deletion) -> None:
    """Removes the contents from ``data`` and verifies that none is left."""
    paths = [content_path(data, deletion.tenant_id, workspace_id, digest) for workspace_id, digest in deletion.targets]
    for path in paths:
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".meta.json").unlink(missing_ok=True)
    if any(path.exists() for path in paths):
        raise OperationRefused("sfx.deletions.not_erased", "deleted content is still there; nothing was restored")
