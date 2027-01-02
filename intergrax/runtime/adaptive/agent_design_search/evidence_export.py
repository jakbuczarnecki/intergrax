# © Artur Czarnecki. All rights reserved.

"""Tenant-scoped, digest-bound, redacted export of one search's evidence (AHI-ADAS-90.8).

Reads the existing stores only, and only after the control-plane decision that the data
operations of ``data_lifecycle`` take, audited the same way. Every value passes the repository secret detector before it
leaves; free-text fields additionally pass the repository PII redaction. The export digest binds
the redacted body; the sealed bundle digests inside it refer to the stored, unredacted records.
A record outside the requested scope aborts the whole export.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.contracts.privacy_redaction import redact_pii_text
from intergrax.core.security.secret_safety import REDACTED_VALUE_MARKER
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import evidence_bundle_id_for_candidate
from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import (
    AdasDataAction,
    AdasDataLifecycleRefused,
    AdasDataOperationAuthorizer,
    AdasDataPhase,
)
from intergrax.runtime.adaptive.agent_design_search.experience_usage import ExperienceUsageJournal
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateAccountingPort,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.secret_rule import is_secret
from intergrax.runtime.adaptive.agent_design_search.selection_report import SelectionReportStore
from intergrax.runtime.adaptive.agent_design_search.stage_records import AdasStageRecordStore

SCHEMA_ADAS_EVIDENCE_EXPORT_V1 = "adas_evidence_export.v1"

# Fields that carry prose. Identifiers, digests and timestamps are not given to the PII patterns,
# whose phone rule would rewrite digit runs.
_FREE_TEXT_KEYS = frozenset(
    {
        "decision_reason",
        "design_rationale",
        "detail",
        "failure_reasons",
        "goal_summary",
        "reason",
        "rejection_reason",
        "search_note",
        "stop_reason",
    }
)


class AdasEvidenceExportError(RuntimeError):
    """The export is refused; the message names no foreign data."""


class AdasEvidenceExport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str
    tenant_id: str
    workspace_id: str
    objective_id: str
    search_run_id: str
    #: A section whose store was not given is ``None`` (not exported), never an empty result.
    candidates: list[dict[str, Any]]
    stage_records: list[dict[str, Any]] | None
    run_report: dict[str, Any] | None
    experience_usage: list[dict[str, Any]] | None
    #: ``{"exported": True, ...}`` with the budget report, or ``{"exported": False, "reason": ...}``.
    budget: dict[str, Any]
    export_digest: str

    def verify(self) -> bool:
        return self.export_digest == _digest(self.model_dump(mode="json", exclude={"export_digest"}))


def _digest(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(dict(body))).hexdigest()


def redact_for_export(value: Any, *, key: str | None = None) -> Any:
    """A copy of a JSON value with secret-shaped strings, keys included, replaced by the marker."""
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for index, (raw_key, child) in enumerate(value.items()):
            name = str(raw_key)
            safe_name = f"{REDACTED_VALUE_MARKER}#{index}" if is_secret(name, None) else name
            redacted[safe_name] = redact_for_export(child, key=name)
        return redacted
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [redact_for_export(child, key=key) for child in value]
    if isinstance(value, str):
        if is_secret(value, key):
            return REDACTED_VALUE_MARKER
        if key in _FREE_TEXT_KEYS:
            return redact_pii_text(value)
    return value


def _plain(model: BaseModel) -> dict[str, Any]:
    return json.loads(model.model_dump_json())


def _require_scope(item: Any, *, tenant_id: str, workspace_id: str) -> None:
    if (item.tenant_id, item.workspace_id) != (tenant_id, workspace_id):
        raise AdasEvidenceExportError("a store returned a record outside the requested scope")


def _budget_section(
    search_run_id: str,
    *,
    tenant_id: str,
    workspace_id: str,
    budget_store: SQLiteAdasSearchBudgetStore | None,
    accounting: AdasAggregateAccountingPort | None,
    accepted_scope_ref: str | None,
    now: datetime | None,
) -> dict[str, Any]:
    if budget_store is None or accounting is None or accepted_scope_ref is None or now is None:
        return {"exported": False, "reason": "budget_read_not_supplied"}
    durable = budget_store.read(
        AdasExperimentScope(tenant_id, workspace_id, accepted_scope_ref),
        search_run_id,
        accounting=accounting,
        now=now,
    )
    if durable is None:
        return {"exported": False, "reason": "no_budget_record"}
    plain = json.loads(json.dumps(asdict(durable), allow_nan=False, default=lambda value: value.isoformat()))
    return {"exported": True, **plain}


def export_search_evidence(
    identity: RequestIdentity,
    *,
    tenant_id: str,
    workspace_id: str,
    objective_id: str,
    search_run_id: str,
    archive: AgentDesignArchive,
    stage_records: AdasStageRecordStore | None = None,
    reports: SelectionReportStore | None = None,
    usage: ExperienceUsageJournal | None = None,
    budget_store: SQLiteAdasSearchBudgetStore | None = None,
    accounting: AdasAggregateAccountingPort | None = None,
    accepted_scope_ref: str | None = None,
    now: datetime | None = None,
    authorizer: AdasDataOperationAuthorizer | None = None,
    operation_id: str = "",
) -> AdasEvidenceExport:
    """Export candidates (history, deployment, sealed bundle), stages, run report, experience use and budget.

    The budget section needs ``budget_store``, ``accounting``, ``accepted_scope_ref`` and ``now``
    together; without them it states that it was not exported. Without an ``authorizer`` and its
    permission for ``operation_id`` nothing is read.
    """
    if not all(part.strip() for part in (tenant_id, workspace_id, objective_id, search_run_id, operation_id)):
        raise AdasEvidenceExportError("tenant, workspace, objective, search run and operation are required")
    if authorizer is None:
        raise AdasEvidenceExportError("no authoriser: the export is refused")
    action = AdasDataAction.EXPORT_EVIDENCE
    try:
        actor = authorizer.authorize(action, identity, tenant_id, workspace_id, operation_id).actor
    except AdasDataLifecycleRefused as error:
        raise AdasEvidenceExportError("the export is not authorised") from error
    scope = {"tenant_id": tenant_id, "workspace_id": workspace_id}

    candidates: list[dict[str, Any]] = []
    for latest in archive.list_candidates_for_objective(objective_id, tenant_id=tenant_id, workspace_id=workspace_id):
        _require_scope(latest, **scope)
        if latest.search_run_id != search_run_id:
            continue
        history = archive.get_candidate_history(latest.candidate_id, **scope)
        deployments = archive.get_deployment_history(latest.candidate_id, **scope)
        bundle = archive.get_sealed_evidence_bundle(evidence_bundle_id_for_candidate(latest.candidate_id), **scope)
        for item in (*history, *deployments, *(() if bundle is None else (bundle,))):
            _require_scope(item, **scope)
        candidates.append(
            {
                "candidate_id": latest.candidate_id,
                "history": [_plain(item) for item in history],
                "deployment_states": [_plain(item) for item in deployments],
                "sealed_bundle": None if bundle is None else _plain(bundle),
            }
        )

    stages: list[dict[str, Any]] | None = None
    if stage_records is not None:
        found = stage_records.records(search_run_id=search_run_id, **scope)
        for record in found:
            _require_scope(record, **scope)
        stages = [_plain(record) for record in found if record.objective_id == objective_id]

    run_report: dict[str, Any] | None = None
    if reports is not None:
        report = reports.get_run(tenant_id, workspace_id, search_run_id)
        if report is not None:
            _require_scope(report, **scope)
            if report.objective_id == objective_id:
                run_report = _plain(report)

    used: list[dict[str, Any]] | None = None
    if usage is not None:
        records = usage.for_search(search_run_id=search_run_id, **scope)
        for record in records:
            _require_scope(record, **scope)
        used = [record.to_payload() for record in records if record.objective_id == objective_id]

    if not (candidates or stages or run_report or used):
        raise AdasEvidenceExportError("no evidence of this search in the requested scope")

    body = redact_for_export(
        {
            "candidates": candidates,
            "stage_records": stages,
            "run_report": run_report,
            "experience_usage": used,
            "budget": _budget_section(
                search_run_id,
                budget_store=budget_store,
                accounting=accounting,
                accepted_scope_ref=accepted_scope_ref,
                now=now,
                **scope,
            ),
        }
    )
    body = {
        "schema_version": SCHEMA_ADAS_EVIDENCE_EXPORT_V1,
        "tenant_id": tenant_id,
        "workspace_id": workspace_id,
        "objective_id": objective_id,
        "search_run_id": search_run_id,
        **body,
    }
    export = AdasEvidenceExport(**body, export_digest=_digest(body))
    # A completion that cannot be audited releases nothing.
    authorizer.emit(action, AdasDataPhase.COMPLETED, actor, tenant_id, workspace_id, operation_id)
    return export
