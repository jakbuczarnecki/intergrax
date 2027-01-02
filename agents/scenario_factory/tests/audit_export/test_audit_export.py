# © Artur Czarnecki. All rights reserved.

"""SFP-S11-08: one tenant, one period, every write with its approval, verifiable outside the factory."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from agents.scenario_factory.audit_export import (
    AuditExportApprovalRef,
    AuditExportApprovalService,
    AuditExportRefused,
    AuditExportService,
    CustomerAuditExport,
)
from agents.scenario_factory.audit_export.service import AUDIT_WORK_ITEM
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.contracts import ApprovalKind
from agents.scenario_factory.execution.action_records import (
    ActionOutcome,
    ActionProposal,
    action_idempotency_key,
)
from agents.scenario_factory.intake.masking import Masker, masking
from agents.scenario_factory.metering import MeteredPeriod
from agents.scenario_factory.persistence import SfxScope, SfxScopeViolation
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions
from agents.scenario_factory.tests.blueprint.support import APPROVER, TENANT, Harness, evidence, principal
from agents.scenario_factory.tests.execution.write_support import SCOPE, World
from agents.scenario_factory.tests.resolution.support import AUTHOR, NOW

pytestmark = pytest.mark.unit

PERIOD = MeteredPeriod(start="2026-01-15T00:00:00.000000Z", end="2026-01-16T00:00:00.000000Z")
LATER = datetime(2100, 1, 1, tzinfo=UTC)
PREPARER = AUTHOR


class Audit:
    def __init__(self, root: Path) -> None:
        self.world = World(root)
        self.harness = Harness(work_item=AUDIT_WORK_ITEM)
        self.approvals = AuditExportApprovalService(
            bindings=self.harness.service._bindings,
            artifact_versions=self.harness.artifacts.version,
            authority=self.harness.gate,
            decisions=PlatformApprovalDecisions(
                human_records=self.harness.human_records, finalizations=self.harness.finalizations
            ),
        )
        self.service = AuditExportService(
            records=self.world.records,
            bindings=self.world.harness.service._bindings,
            action_approvals=self.world.approvals,
            rejections=PlatformApprovalDecisions(
                human_records=self.world.harness.human_records, finalizations=self.world.harness.finalizations
            ),
            ledger=self.world.ledger,
            approvals=self.approvals,
            clock=lambda: LATER,
        )

    def prepare(self, period: MeteredPeriod = PERIOD):
        return self.service.prepare(SCOPE, period=period, prepared_by=PREPARER)

    def approve(self, manifest, subject: str = APPROVER):
        self.harness.publish(manifest)
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                self.service.approve,
                SCOPE,
                manifest=manifest,
                reviewed_digest=manifest.canonical_digest,
                approver=evidence(subject),
                principal=principal(subject),
            ).result()

    def export(self, period: MeteredPeriod = PERIOD) -> CustomerAuditExport:
        manifest = self.prepare(period)
        return self.service.export(SCOPE, manifest=manifest, approval=self.approve(manifest))

    async def write(self, **options: Any) -> tuple[ActionProposal, ActionOutcome]:
        proposal = self.world.propose(**options)
        outcome = await self.world.execute(proposal, self.world.approve(proposal))
        return proposal, outcome

    def record_outcome(self, proposal: ActionProposal, *, name: str, at: str, binding_id: str) -> None:
        artifact_id = f"sfx:{proposal.scenario_id}:action-outcome:{name}"
        outcome = ActionOutcome.sealed(
            tenant_id=proposal.tenant_id,
            workspace_id=proposal.workspace_id,
            work_item_id=proposal.work_item_id,
            scenario_id=proposal.scenario_id,
            artifact_id=artifact_id,
            version=1,
            created_at=at,
            created_by=AUTHOR,
            proposal_ref=proposal.artifact_ref(),
            approval_binding_id=binding_id,
            idempotency_key=proposal.idempotency_key,
            status="APPLIED",
        )
        self.world.records.publish(
            SCOPE,
            outcome,
            work_item_id=proposal.work_item_id,
            artifact_id=artifact_id,
            version=1,
            at=NOW,
            principal_id=AUTHOR.principal_id,
        )


def read(export: CustomerAuditExport, name: str, key: str) -> list[dict]:
    return json.loads(dict(export.files)[name])[key]


def verify(directory: Path, digest: str, tenant: str = TENANT) -> int:
    command = [sys.executable, "-I", str(directory / "verify.py"), str(directory)]
    return subprocess.run([*command, "--tenant", tenant, "--digest", digest], capture_output=True).returncode


async def test_an_empty_list_of_writes_says_what_it_does_not_cover(tmp_path: Path) -> None:
    document = json.loads(dict(Audit(tmp_path).export().files)["writes.json"])

    assert document["writes"] == []
    assert "does not prove that nothing was written" in document["covers"]


async def test_every_executed_write_is_exported_with_its_approval(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    proposal, outcome = await audit.write()

    export = audit.export()

    (row,) = read(export, "writes.json", "writes")
    assert row["status"] == outcome.status
    assert row["proposal_digest"] == proposal.canonical_digest
    assert row["approval"]["approved_by"] == APPROVER
    assert row["approval"]["approved_digest"] == proposal.canonical_digest
    assert read(export, "findings.json", "findings") == []
    assert APPROVER in {item["decided_by"] for item in read(export, "decisions.json", "decisions")}
    digests = {item["record_digest"] for item in read(export, "records.json", "records")}
    assert {proposal.canonical_digest, outcome.canonical_digest} <= digests


async def test_a_write_without_approval_is_shown_as_a_finding(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    proposal = audit.world.propose()
    audit.record_outcome(proposal, name="rogue", at="2026-01-15T10:00:00.000000Z", binding_id="binding-unknown")

    export = audit.export()

    (row,) = read(export, "writes.json", "writes")
    assert row["approval"] is None
    assert [item["code"] for item in read(export, "findings.json", "findings")] == ["WRITE_WITHOUT_APPROVAL"]
    assert export.manifest.finding_count == 1


async def test_the_approval_of_another_proposal_does_not_cover_a_write(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    approved = audit.world.propose()
    other = audit.world.propose(request_ref="request-2", name="proposal-2")
    binding = audit.world.approve(approved).binding_id
    audit.record_outcome(other, name="borrowed", at="2026-01-15T10:00:00.000000Z", binding_id=binding)

    (row,) = read(audit.export(), "writes.json", "writes")

    assert row["approval"] is None


async def test_the_start_of_the_period_is_included_and_the_end_is_not(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    proposal = audit.world.propose()
    approval = audit.world.approve(proposal).binding_id
    for name, at in (
        ("before", "2026-01-14T23:59:59.999999Z"),
        ("start", PERIOD.start),
        ("last", "2026-01-15T23:59:59.999999Z"),
        ("end", PERIOD.end),
    ):
        audit.record_outcome(proposal, name=name, at=at, binding_id=approval)

    rows = read(audit.export(), "writes.json", "writes")

    assert [row["executed_at"] for row in rows] == [PERIOD.start, "2026-01-15T23:59:59.999999Z"]


async def test_writes_with_an_unknown_outcome_are_listed_as_such(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    audit.world.system.timeout_after_apply = True
    audit.world.system.blind_lookup = True
    _, outcome = await audit.write()
    claimed = audit.world.propose(request_ref="request-2", name="proposal-2")
    audit.world.ledger.claim(TENANT, claimed.idempotency_key, "owner-1", 60)

    export = audit.export()

    rows = read(export, "writes.json", "writes")
    assert outcome.status == "UNKNOWN"
    assert [row["status"] for row in rows] == ["UNKNOWN", "UNKNOWN"]
    assert all(row["outcome_unknown"] for row in rows)
    assert export.manifest.unknown_outcome_count == 2
    # The claimed one was never approved, and the export says so.
    assert "WRITE_WITHOUT_APPROVAL" in {item["code"] for item in read(export, "findings.json", "findings")}


async def test_nothing_of_another_tenant_is_exported(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    await audit.write()
    other = SfxScope("tenant-b", SCOPE.workspace_id)
    audit.world.records.open_scenario(other, work_item_id="work-foreign", principal_id="user-b", at=NOW)
    own = audit.world.propose(request_ref="request-9", name="proposal-9", store=False)
    foreign = ActionProposal.sealed(
        **{
            **own.model_dump(exclude={"canonical_digest"}),
            "tenant_id": "tenant-b",
            "work_item_id": "work-foreign",
            "idempotency_key": _key_for(own, "tenant-b"),
        }
    )
    audit.world.records.append(other, foreign)

    export = audit.export()

    everything = b"".join(body for _, body in export.files)
    for secret in (b"tenant-b", b"work-foreign", b"user-b", foreign.canonical_digest.encode()):
        assert secret not in everything


def _key_for(proposal: ActionProposal, tenant_id: str) -> str:
    return action_idempotency_key(
        tenant_id=tenant_id,
        scenario_id=proposal.scenario_id,
        system_id=proposal.system_id,
        operation_id=proposal.operation_id,
        resource=proposal.resource,
        parameters=proposal.parameters,
        request_ref=proposal.request_ref,
    )


async def test_a_foreign_record_in_the_scope_refuses_without_naming_it(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    own = audit.world.propose(store=False)
    foreign = own.model_copy(update={"tenant_id": "tenant-b", "idempotency_key": _key_for(own, "tenant-b")})
    foreign = ActionProposal.sealed(
        **{name: value for name, value in dict(foreign).items() if name not in ("canonical_digest", "schema_version")}
    )
    audit.world.records.publish(
        SCOPE,
        foreign,
        work_item_id=foreign.work_item_id,
        artifact_id=foreign.artifact_id,
        version=1,
        at=NOW,
        principal_id=AUTHOR.principal_id,
    )

    with pytest.raises(AuditExportRefused) as refusal:
        audit.prepare()

    assert "tenant-b" not in str(refusal.value) and foreign.artifact_id not in str(refusal.value)


async def test_a_manifest_of_another_scope_is_not_exported(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    manifest = audit.prepare()
    approval = audit.approve(manifest)

    with pytest.raises(SfxScopeViolation):
        audit.service.export(SfxScope("tenant-b", SCOPE.workspace_id), manifest=manifest, approval=approval)


async def test_the_digests_verify_outside_the_factory_and_tampering_is_found(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    await audit.write()
    export = audit.export()
    directory = tmp_path / "out"
    export.write(directory)

    assert verify(directory, export.digest) == 0
    assert verify(directory, export.digest, tenant="tenant-b") == 1
    assert verify(directory, "sha256:" + "0" * 64) == 1

    extra = directory / "records" / "extra.json"
    extra.write_text("{}", encoding="utf-8")
    assert verify(directory, export.digest) == 1
    extra.unlink()

    record = next(path for path in (directory / "records").iterdir())
    original = record.read_bytes()
    record.write_bytes(original + b" ")
    assert verify(directory, export.digest) == 1
    record.unlink()
    assert verify(directory, export.digest) == 1
    record.write_bytes(original)

    (directory / "approval.json").write_text("{}", encoding="utf-8")
    assert verify(directory, export.digest) == 1
    (directory / "approval.json").write_text("not json", encoding="utf-8")
    assert verify(directory, export.digest) == 1


async def test_masked_content_stays_masked_and_is_stated(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    await audit.write(value="Jan Kowalski")

    with masking(Masker(withheld={"REPORT": ("Jan Kowalski",)})):
        export = audit.export()

    assert b"Jan Kowalski" not in b"".join(body for name, body in export.files if name != "verify.py")
    assert "MASKED" in {item["content"] for item in read(export, "records.json", "records")}
    assert export.manifest.masked_count > 0
    directory = tmp_path / "masked"
    export.write(directory)
    assert verify(directory, export.digest) == 0


async def test_deleted_content_stays_deleted_and_the_absence_is_stated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = Audit(tmp_path)
    proposal, _ = await audit.write()
    stored = audit.world.records.stored_versions

    def erased(scope, artifact_id):
        found = stored(scope, artifact_id)
        return tuple(replace(v, body=None) if v.digest == proposal.canonical_digest else v for v in found)

    monkeypatch.setattr(audit.world.records, "stored_versions", erased)

    export = audit.export()

    entry = next(
        item for item in read(export, "records.json", "records") if item["record_digest"] == proposal.canonical_digest
    )
    assert (entry["content"], entry["path"]) == ("ABSENT", None)
    assert proposal.canonical_digest in {i["record_digest"] for i in read(export, "absences.json", "absences")}
    assert "PROPOSAL_MISSING" in {item["code"] for item in read(export, "findings.json", "findings")}
    directory = tmp_path / "erased"
    export.write(directory)
    assert verify(directory, export.digest) == 0


async def test_the_export_needs_the_decision_of_another_person(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    await audit.write()
    manifest = audit.prepare()

    with pytest.raises(ApprovalError):
        audit.service.export(SCOPE, manifest=manifest, approval=cast(AuditExportApprovalRef, None))
    with pytest.raises(ApprovalError) as self_approval:
        audit.approve(manifest, subject=PREPARER.principal_id)
    assert self_approval.value.code == "sfx.approval.self_approval"


async def test_content_changed_after_the_approval_is_not_handed_out(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    await audit.write()
    manifest = audit.prepare()
    approval = audit.approve(manifest)
    await audit.write(request_ref="request-2", name="proposal-2")

    with pytest.raises(AuditExportRefused) as refusal:
        audit.service.export(SCOPE, manifest=manifest, approval=approval)

    assert refusal.value.code == "sfx.audit.changed"
    assert audit.prepare() != manifest


async def test_a_period_that_has_not_ended_is_refused(tmp_path: Path) -> None:
    audit = Audit(tmp_path)

    with pytest.raises(AuditExportRefused) as refusal:
        audit.prepare(MeteredPeriod(start=PERIOD.start, end="2101-01-01T00:00:00.000000Z"))

    assert refusal.value.code == "sfx.audit.open_period"


async def test_a_rejection_of_the_period_is_a_decision_of_the_export(tmp_path: Path) -> None:
    audit = Audit(tmp_path)
    proposal = audit.world.propose()
    version_ref = audit.world.harness.publish(proposal)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(
            audit.world.approvals.reject,
            approval_kind=cast(ApprovalKind, "ACTION_APPROVAL"),
            artifact=proposal,
            reviewed_digest=proposal.canonical_digest,
            version_ref=version_ref,
            approver=evidence(APPROVER),
            principal=principal(APPROVER),
            contributors=(),
            reason="not this order",
        ).result()

    export = audit.export(MeteredPeriod(start=PERIOD.start, end="2099-01-01T00:00:00.000000Z"))

    (row,) = read(export, "decisions.json", "decisions")
    assert (row["decision"], row["record_digest"]) == ("REJECTED", proposal.canonical_digest)
