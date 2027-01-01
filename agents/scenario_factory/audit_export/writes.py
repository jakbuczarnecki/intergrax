# © Artur Czarnecki. All rights reserved.

"""Every executed write of a period with its approval; what cannot be shown is a finding.

A write is an ``ActionOutcome`` record. A ledger claim without such a record is a write whose outcome
is unknown; its time was not recorded, so it is listed for every period after its proposal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from intergrax.contracts.idempotency_store import IdempotencyStore

from ..execution.action_approval import ActionApprovalService
from ..execution.action_records import ActionOutcome, ActionProposal
from ..metering.contracts import MeteredPeriod
from ..persistence import SfxArtifactStore, SfxPersistenceError, SfxScope, version_id
from .collect import Stored, stamp
from .errors import AuditExportRefused

_COMPENSATED = ("COMPENSATED", "ALREADY_COMPENSATED")


@dataclass(slots=True)
class WriteList:
    rows: list[dict[str, Any]] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    #: Record versions the rows refer to, also when published before the period.
    referenced: set[tuple[str, str, int]] = field(default_factory=set)


class _Writes:
    def __init__(
        self,
        records: SfxArtifactStore,
        approvals: ActionApprovalService,
        items: Sequence[Stored],
    ) -> None:
        self._records = records
        self.approvals = approvals
        self._items = {item.key: item for item in items}
        self.result = WriteList()

    def proposal(self, scope: SfxScope, artifact_id: str, version: int) -> ActionProposal | None:
        item = self._items.get((scope.workspace_id, artifact_id, version))
        if item is None or item.document is None:
            return None
        return self.load(scope, artifact_id, version, ActionProposal)

    def load[T: (ActionProposal, ActionOutcome)](
        self, scope: SfxScope, artifact_id: str, version: int, record_type: type[T]
    ) -> T | None:
        try:
            return self._records.get(scope, artifact_id, version, record_type)
        except SfxPersistenceError as error:
            raise AuditExportRefused("sfx.audit.unreadable", "a write record of this scope cannot be read") from error

    def approval(self, proposal: ActionProposal, binding_id: str) -> dict[str, Any] | None:
        binding = self.approvals.backing_binding(proposal, binding_id)
        if binding is None:
            return None
        return {
            "binding_id": binding.binding_id,
            "decision_id": str(binding.decision_proposal.identity.decision_id),
            "approved_by": binding.created_by_principal_id,
            "approved_at": stamp(binding.created_at),
            "approved_digest": proposal.canonical_digest,
        }

    def find(self, code: str, write_id: str, detail: str) -> None:
        self.result.findings.append({"code": code, "write_id": write_id, "detail": detail})

    def row(
        self,
        scope: SfxScope,
        write_id: str,
        proposal: ActionProposal | None,
        approval: dict[str, Any] | None,
        **values: Any,
    ) -> None:
        if proposal is None:
            self.find("PROPOSAL_MISSING", write_id, "the proposal of this write is no longer stored")
        else:
            self.result.referenced.add((scope.workspace_id, proposal.artifact_id, proposal.version))
        if approval is None:
            self.find("WRITE_WITHOUT_APPROVAL", write_id, "no stored approval of this proposal backs the write")
        elif values["executed_at"] is not None and approval["approved_at"] > values["executed_at"]:
            self.find("APPROVAL_AFTER_WRITE", write_id, "the approval is later than the write")
        self.result.rows.append(
            {
                "write_id": write_id,
                "workspace_id": scope.workspace_id,
                "proposal_digest": None if proposal is None else proposal.canonical_digest,
                "system_id": None if proposal is None else proposal.system_id,
                "operation_id": None if proposal is None else proposal.operation_id,
                "resource": None if proposal is None else proposal.resource,
                "approval": approval,
                **values,
            }
        )


def executed_writes(
    records: SfxArtifactStore,
    approvals: ActionApprovalService,
    ledger: IdempotencyStore,
    period: MeteredPeriod,
    items: Sequence[Stored],
) -> WriteList:
    writes = _Writes(records, approvals, items)
    outcomes = [item for item in items if item.version.schema_id == ActionOutcome.SCHEMA_ID]
    recorded: set[tuple[str, str]] = set()
    compensated: set[tuple[str, str]] = set()
    for item in outcomes:
        scope = item.scope
        write_id = f"{scope.workspace_id}/{version_id(item.version.artifact_id, item.version.version)}"
        if item.document is None:
            if period.holds(item.at):
                writes.find("OUTCOME_CONTENT_ABSENT", write_id, "the record of this write is no longer stored")
            continue
        outcome = writes.load(scope, item.version.artifact_id, item.version.version, ActionOutcome)
        if outcome is None:
            raise AuditExportRefused("sfx.audit.unreadable", "a write record of this scope cannot be read")
        recorded.add((scope.workspace_id, outcome.idempotency_key))
        if outcome.status in _COMPENSATED:
            compensated.add((scope.workspace_id, outcome.idempotency_key))
        if not period.holds(outcome.created_at):
            continue
        writes.result.referenced.add(item.key)
        proposal = writes.proposal(scope, outcome.proposal_ref.artifact_id, outcome.proposal_ref.version)
        if proposal is not None and proposal.canonical_digest != outcome.proposal_ref.canonical_digest:
            proposal = None
        writes.row(
            scope,
            write_id,
            proposal,
            None if proposal is None else writes.approval(proposal, outcome.approval_binding_id),
            status=outcome.status,
            outcome_unknown=outcome.status == "UNKNOWN",
            executed_at=outcome.created_at,
            executed_by=outcome.created_by.principal_id,
            outcome_digest=outcome.canonical_digest,
        )
    _unrecorded(writes, ledger, period, items, recorded, compensated)
    writes.result.rows.sort(key=lambda row: (row["executed_at"] or "", row["write_id"]))
    writes.result.findings.sort(key=lambda row: (row["write_id"], row["code"]))
    return writes.result


def _unrecorded(
    writes: _Writes,
    ledger: IdempotencyStore,
    period: MeteredPeriod,
    items: Sequence[Stored],
    recorded: set[tuple[str, str]],
    compensated: set[tuple[str, str]],
) -> None:
    seen: set[tuple[str, str]] = set()
    for item in items:
        if item.version.schema_id != ActionProposal.SCHEMA_ID or item.at >= period.end:
            continue
        proposal = writes.proposal(item.scope, item.version.artifact_id, item.version.version)
        if proposal is None:
            continue
        key = proposal.idempotency_key
        claims = ((key, "", recorded), (f"{key}:compensate", "/compensate", compensated))
        for claim, suffix, done in claims:
            mark = (item.scope.workspace_id, claim)
            if (item.scope.workspace_id, key) in done or mark in seen:
                continue
            if ledger.get_status(item.scope.tenant_id, claim) is None:
                continue
            seen.add(mark)
            write_id = f"{item.scope.workspace_id}/{version_id(item.version.artifact_id, item.version.version)}{suffix}"
            writes.row(
                item.scope,
                write_id,
                proposal,
                _any_approval(writes, proposal),
                status="UNKNOWN",
                outcome_unknown=True,
                executed_at=None,
                executed_by=None,
                outcome_digest=None,
            )


def _any_approval(writes: _Writes, proposal: ActionProposal) -> dict[str, Any] | None:
    bindings = writes.approvals.bindings_of(proposal)
    found = (writes.approval(proposal, binding.binding_id) for binding in bindings)
    return next((approval for approval in found if approval is not None), None)
