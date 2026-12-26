# © Artur Czarnecki. All rights reserved.

"""Additive append-once persistence of W2 composites and results; W1 tables are untouched."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchive,
    AgentDesignArchiveError,
    AgentDesignArchiveScopeError,
    require_archive_read_scope,
)
from intergrax.runtime.adaptive.agent_design_search.composition import (
    CompositionRejected,
    W2CompositeCandidate,
    verify_composite_integrity,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvaluationResult,
    AgentCandidateStatus,
    SearchSelectionOutcome,
)

_Key = tuple[str, str, str, str]

SCHEMA_ADAS_W2_RECORD_V1 = "adas_w2_record.v1"


class W2RecordSchemaError(AgentDesignArchiveError):
    """A stored W2 record carries a schema version this build does not read."""


def _encode(model: BaseModel) -> str:
    """Stored form: the record body plus the ``schema_version`` key (as in the other durable stores)."""
    return json.dumps({"schema_version": SCHEMA_ADAS_W2_RECORD_V1, **model.model_dump(mode="json")}, sort_keys=True)


def _body(payload: str) -> dict[str, Any]:
    """The record body of a stored payload; an unknown version is refused (fail closed).

    A payload with no ``schema_version`` key is a row written before versioning: it is read as the
    unversioned body and must still pass the model validation (and the composite integrity check). It is never
    rewritten.
    """
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise W2RecordSchemaError("stored W2 record is not a JSON object")
    if "schema_version" not in data:
        return data
    version = data.pop("schema_version")
    if version != SCHEMA_ADAS_W2_RECORD_V1:
        raise W2RecordSchemaError(
            f"unsupported W2 record schema version {version!r}; expected {SCHEMA_ADAS_W2_RECORD_V1!r}"
        )
    return data


class W2CandidateVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str
    configuration_digest: str
    composite: bool = False
    gate_rule_ids: tuple[str, ...] = ()
    execution_id: str | None = None
    evaluation: AgentCandidateEvaluationResult | None = None
    outcome: SearchSelectionOutcome | None = None
    utility_delta: float | None = None


class W2ResourceAccounting(BaseModel):
    """W2 totals; the W1 evidence model is bounded to two root executions and stays unchanged."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    tokens_consumed: float | None = Field(ge=0)
    monetary_consumed: float | None = Field(ge=0)
    root_executions_consumed: int = Field(ge=0, le=12)


class W2SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    search_run_id: str
    objective_id: str
    tenant_id: str
    workspace_id: str
    status: str
    selection_outcome: SearchSelectionOutcome
    selected_candidate_id: str | None = None
    stop_reason: str
    detail: str = ""
    baseline_execution_id: str | None = None
    # Optional additions; records written before them read back with the defaults.
    used_experience_ids: tuple[str, ...] = ()
    allocation_stop_reason: str | None = None
    report_digest: str | None = None
    execution_ids: tuple[str, ...] = ()
    candidates: tuple[W2CandidateVerdict, ...] = ()
    resource_accounting: W2ResourceAccounting


class InMemoryW2Store:
    is_durable = False

    def __init__(self) -> None:
        self._rows: dict[_Key, str] = {}

    def _read(self, key: _Key) -> str | None:
        return self._rows.get(key)

    def _insert(self, key: _Key, payload: str) -> str:
        """Insert once and return what is stored under the key."""
        return self._rows.setdefault(key, payload)

    def _append(self, key: _Key, model: BaseModel) -> None:
        stored = self._insert(key, _encode(model))
        if _body(stored) != model.model_dump(mode="json"):
            raise AgentDesignArchiveError(f"conflicting {key[0]} identity")

    def append_composite(
        self,
        composite: W2CompositeCandidate,
        *,
        archive: AgentDesignArchive,
        tenant_id: str,
        workspace_id: str,
    ) -> None:
        """Parents must be evaluated single candidates of one scope, so lineage is acyclic."""
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        if composite.tenant_id != tenant_id or composite.workspace_id != workspace_id:
            raise AgentDesignArchiveScopeError("composite belongs to another scope")
        try:
            verify_composite_integrity(composite)
        except CompositionRejected as rejected:
            raise AgentDesignArchiveError(f"composite identity refused: {rejected.rule_id}") from rejected
        for parent_id in composite.parent_candidate_ids:
            if parent_id == composite.composite_id or self.get_composite(
                parent_id, tenant_id=tenant_id, workspace_id=workspace_id
            ):
                raise AgentDesignArchiveError("a composite cannot be a parent")
            parent = archive.get_latest_candidate_snapshot(parent_id, tenant_id=tenant_id, workspace_id=workspace_id)
            if (
                parent is None
                or parent.status is not AgentCandidateStatus.EVALUATED
                or parent.objective_id != composite.objective_id
                or parent.baseline != composite.baseline
                or parent.search_run_id != composite.search_run_id
                or (parent.evaluation_result or {}).get("passed") is not True
            ):
                raise AgentDesignArchiveError("parent is not an evaluated candidate of this objective and baseline")
        key = ("composite", tenant_id, workspace_id, composite.composite_id)
        self._append(key, composite)

    def get_composite(self, composite_id: str, *, tenant_id: str, workspace_id: str) -> W2CompositeCandidate | None:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        payload = self._read(("composite", tenant_id, workspace_id, composite_id))
        return None if payload is None else W2CompositeCandidate.model_validate(_body(payload))

    def append_search_result(self, result: W2SearchResult) -> None:
        require_archive_read_scope(tenant_id=result.tenant_id, workspace_id=result.workspace_id)
        key = ("search", result.tenant_id, result.workspace_id, result.search_run_id)
        self._append(key, result)

    def get_search_result(self, search_run_id: str, *, tenant_id: str, workspace_id: str) -> W2SearchResult | None:
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        payload = self._read(("search", tenant_id, workspace_id, search_run_id))
        return None if payload is None else W2SearchResult.model_validate(_body(payload))


class SQLiteW2Store(InMemoryW2Store):
    def __init__(self, db_path: Path) -> None:
        super().__init__()
        self.is_durable = str(db_path) != ":memory:"
        self._connection = sqlite3.connect(Path(db_path), isolation_level=None)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS adas_w2_records (kind TEXT NOT NULL, "
            "tenant_id TEXT NOT NULL, workspace_id TEXT NOT NULL, identity TEXT NOT NULL, "
            "payload TEXT NOT NULL, PRIMARY KEY (kind, tenant_id, workspace_id, identity))"
        )

    def close(self) -> None:
        self._connection.close()

    def _read(self, key: _Key) -> str | None:
        row = self._connection.execute(
            "SELECT payload FROM adas_w2_records WHERE kind = ? AND tenant_id = ? "
            "AND workspace_id = ? AND identity = ?",
            key,
        ).fetchone()
        return None if row is None else str(row[0])

    def _insert(self, key: _Key, payload: str) -> str:
        self._connection.execute("INSERT OR IGNORE INTO adas_w2_records VALUES (?, ?, ?, ?, ?)", (*key, payload))
        stored = self._read(key)
        if stored is None:
            raise AgentDesignArchiveError("record was not stored")
        return stored
