# © Artur Czarnecki. All rights reserved.

"""The exact thing one human approval decision is about (OD-SFX-18)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from intergrax.contracts.decision_identity import (
    DecisionExecutionLineage,
    DecisionIdentity,
    DecisionScope,
    initial_decision_version,
    validate_decision_id,
)
from intergrax.contracts.decision_record import DecisionProposalRef, decision_lineage_ref, decision_proposal_ref
from intergrax.contracts.execution_identity import validate_attempt_id, validate_run_id, validate_task_id


@dataclass(frozen=True, slots=True)
class ApprovalSubject:
    """Approval kind, scope and one exact artifact version with its digest."""

    approval_kind: str
    tenant_id: str
    workspace_id: str
    work_item_id: str
    scenario_id: str
    artifact_id: str
    version: int
    digest: str

    def payload(self) -> dict[str, str | int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RecordedRejection:
    """A final rejection as the platform human record states it."""

    record_id: str
    principal_id: str
    reason: str
    decided_at: str


def _hex(salt: str, payload: dict[str, str | int]) -> str:
    wire = json.dumps([salt, payload], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(wire.encode("ascii")).hexdigest()[:32]


def approval_identity(subject: ApprovalSubject) -> DecisionIdentity:
    """Derived from the subject alone, so a restart or a retry names the same decision."""
    payload = subject.payload()
    return DecisionIdentity(
        decision_id=validate_decision_id(f"decision_{_hex('decision', payload)}"),
        version=initial_decision_version(),
        scope=DecisionScope(namespace="sfx", subject=subject.scenario_id),
        tenant_id=subject.tenant_id,
        execution=DecisionExecutionLineage(
            task_id=validate_task_id(f"task_{_hex('task', payload)}"),
            run_id=validate_run_id(f"run_{_hex('run', payload)}"),
            attempt_id=validate_attempt_id(f"attempt_{_hex('attempt', payload)}"),
        ),
    )


def approval_proposal(subject: ApprovalSubject) -> DecisionProposalRef:
    """The one decision proposal of this subject."""
    identity = approval_identity(subject)
    return decision_proposal_ref(identity=identity, lineage_ref=decision_lineage_ref(identity.version))
