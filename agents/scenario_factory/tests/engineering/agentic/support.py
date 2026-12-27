# © Artur Czarnecki. All rights reserved.

"""REF-1 records and test doubles of the agentic handoff.

``Approvals``, ``Ledger``, ``SefClient`` and ``Gates`` are test doubles of the approval
authority, the job layer, SEF-X and the safety gates; none of them is product behaviour.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import CollaborativePrincipal, PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode, HumanApproverEvidence
from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering import DeterministicScaffoldAdapter, tree_digest
from agents.scenario_factory.engineering.agentic import (
    AgenticEngineeringAdapter,
    AgenticEngineeringSettings,
    SefArtifactDigest,
    SefDeliveryView,
    SefEgressView,
    SefEvidenceBundleView,
    SefExecutionView,
    SefLeaseView,
    SefManifestView,
    SefMergeView,
    SubmissionClaim,
    SubmissionPath,
    SubmissionRecord,
    SubmitEvidence,
)
from agents.scenario_factory.services.policy import SfxRequestContext
from agents.scenario_factory.tests.ref1_fixtures import DIGEST, SHA, payloads

TENANT = "tenant-lab"
APP = "applications/invoice_matching_scenario"
JOB_ID = "sef-job-1"
LEASE_ID = "lease-1"


def specification(**overrides: Any) -> c.BusinessScenarioSpecification:
    return c.BusinessScenarioSpecification.sealed(**{**payloads()[c.BusinessScenarioSpecification], **overrides})


def blueprint(**overrides: Any) -> c.ScenarioBlueprint:
    fields = {
        **payloads()[c.ScenarioBlueprint],
        "specification_ref": specification().artifact_ref(),
        **overrides,
    }
    return c.ScenarioBlueprint.sealed(**fields)


def test_plan(**overrides: Any) -> c.ScenarioTestPlan:
    fields = {**payloads()[c.ScenarioTestPlan], "blueprint_ref": blueprint().artifact_ref(), **overrides}
    return c.ScenarioTestPlan.sealed(**fields)


def approval(**overrides: Any) -> c.ScenarioApprovalRef:
    fields = {
        **payloads()[c.ScenarioApprovalRef],
        "binding_id": "approval-1",
        "approved_artifact_digest": blueprint().canonical_digest,
        **overrides,
    }
    return c.ScenarioApprovalRef.sealed(**fields)


def request(draft: c.SefIntentDraft, **overrides: Any) -> c.EngineeringHandoffRequest:
    bp = blueprint()
    fields = {
        **payloads()[c.EngineeringHandoffRequest],
        "blueprint_ref": bp.artifact_ref(),
        "blueprint_digest": bp.canonical_digest,
        "approval_ref": "approval-1",
        "workspace_path": bp.workspace_path,
        "sef_intent_draft": draft,
        **overrides,
    }
    return c.EngineeringHandoffRequest.sealed(**fields)


def evidence(
    *,
    tenant_id: str = TENANT,
    subject: str | None = None,
    auth_mode: HumanApproverAuthMode = HumanApproverAuthMode.IDENTITY_PROVIDER,
    principal_type: PrincipalType = PrincipalType.USER,
    principal_kind: PrincipalKind = PrincipalKind.HUMAN,
    **context: Any,
) -> SubmitEvidence:
    who = subject or approval().approver.principal_id
    return SubmitEvidence(
        context=SfxRequestContext(
            **{
                "door": "STUDIO",
                "mode": "ASSISTED",
                "credential": "IDP_BEARER",
                "actor_kind": "HUMAN",
                "tenant_id": tenant_id,
                **context,
            }
        ),
        approver=HumanApproverEvidence(
            tenant_id=tenant_id,
            user_id=who,
            principal_type=principal_type,
            auth_subject=who,
            auth_mode=auth_mode,
        ),
        principal=CollaborativePrincipal(principal_id=who, principal_kind=principal_kind, tenant_id=tenant_id),
    )


class Approvals:
    def resolve_approval(self, *, tenant_id: str, workspace_id: str, approval_ref: str) -> c.ScenarioApprovalRef | None:
        return approval() if (tenant_id, approval_ref) == (TENANT, "approval-1") else None


class Ledger:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], SubmissionRecord] = {}
        self.busy = False
        self.lose_next_record = False

    def get(self, *, tenant_id: str, intent_id: str) -> SubmissionRecord | None:
        return self.records.get((tenant_id, intent_id))

    def claim(
        self,
        *,
        tenant_id: str,
        intent_id: str,
        draft_digest: str,
        submitted_by: str,
        path: SubmissionPath,
        build_key: str,
        grant_ref: str | None = None,
        envelope_digest: str | None = None,
    ) -> SubmissionClaim:
        record = self.records.setdefault(
            (tenant_id, intent_id),
            SubmissionRecord(
                tenant_id=tenant_id,
                intent_id=intent_id,
                draft_digest=draft_digest,
                submitted_by=submitted_by,
                path=path,
                grant_ref=grant_ref,
                envelope_digest=envelope_digest,
                job=None,
            ),
        )
        return SubmissionClaim(record=record, acquired=not self.busy, claim_epoch=1)

    def release(self, *, tenant_id: str, intent_id: str, claim_epoch: int, build_key: str) -> None:
        return None

    def record_job(self, *, tenant_id: str, intent_id: str, job: c.SefJobRef) -> SubmissionRecord:
        if self.lose_next_record:
            self.lose_next_record = False
            raise ConnectionError("crash before the job was recorded")
        record = self.records[(tenant_id, intent_id)]
        if record.job is None:
            record = record.model_copy(update={"job": job})
            self.records[(tenant_id, intent_id)] = record
        return record


class SefClient:
    def __init__(self) -> None:
        self.jobs: dict[tuple[str, str], c.SefJobRef] = {}
        self.submits: list[tuple[str, str]] = []
        self.delivery: SefDeliveryView | None = None

    def find_job(self, *, tenant_id: str, intent_id: str) -> c.SefJobRef | None:
        return self.jobs.get((tenant_id, intent_id))

    def submit_intent(self, *, tenant_id: str, intent: c.SefIntentDraft) -> c.SefJobRef:
        self.submits.append((tenant_id, intent.intent_id))
        job = c.SefJobRef(job_id=JOB_ID, intent_id=intent.intent_id, execution_record_digest=None)
        self.jobs[(tenant_id, intent.intent_id)] = job
        return job

    def read_delivery(self, *, tenant_id: str, job_id: str) -> SefDeliveryView | None:
        return self.delivery if (tenant_id, job_id) == (TENANT, JOB_ID) else None


class Gates:
    def __init__(self, *violated: str) -> None:
        self._violated = violated

    def violations(self, *, tenant_id: str, blueprint: c.ScenarioBlueprint, delivered_root: Path) -> tuple[str, ...]:
        return self._violated


class Harness:
    def __init__(self, *, enabled: bool = True, with_client: bool = True, gates: Gates | None = None) -> None:
        self.ledger = Ledger()
        self.client = SefClient()
        self.adapter = AgenticEngineeringAdapter(
            approvals=Approvals(),
            ledger=self.ledger,
            settings=AgenticEngineeringSettings(enabled=enabled),
            client=self.client if with_client else None,
            gates=gates or Gates(),
        )

    def draft(self) -> c.SefIntentDraft:
        return self.adapter.prepare_draft(
            tenant_id=TENANT,
            approval_ref="approval-1",
            blueprint=blueprint(),
            specification=specification(),
            test_plan=test_plan(),
        )

    def submit(self, draft: c.SefIntentDraft, **overrides: Any) -> c.SefJobRef:
        arguments: dict[str, Any] = {
            "tenant_id": TENANT,
            "request": request(draft),
            "blueprint": blueprint(),
            "specification": specification(),
            "test_plan": test_plan(),
            "evidence": evidence(),
            **overrides,
        }
        return self.adapter.submit(**arguments)


def delivered_tree(target: Path) -> None:
    """A conformant delivery: the platform skeleton of the REF-1 blueprint."""
    with tempfile.TemporaryDirectory() as built:
        draft = Harness().draft()
        scaffold_request = request(draft, mode="DETERMINISTIC_SCAFFOLD", sef_intent_draft=None)
        DeterministicScaffoldAdapter(Approvals()).hand_off(
            tenant_id=TENANT, request=scaffold_request, blueprint=blueprint(), workspace_root=Path(built)
        )
        for unit in (APP, "agents/matcher"):
            shutil.copytree(Path(built) / unit, target / unit)


def delivery(root: Path, draft: c.SefIntentDraft, **parts: Any) -> SefDeliveryView:
    """A complete SEF-X answer for ``root``; ``parts`` replace single members."""
    files = tree_digest.tree_files(root)
    view: dict[str, Any] = {
        "execution": SefExecutionView(
            job_id=JOB_ID, intent_id=draft.intent_id, state="publishable", head_sha=SHA, lease_id=LEASE_ID
        ),
        "manifest": SefManifestView(
            pr_url="https://example.invalid/pr/1",
            artifact_digests=tuple(
                SefArtifactDigest(path=name, digest=compute_sha256_content_digest(path.read_bytes()))
                for name, path in files.items()
            ),
            evidence_bundle_digest=DIGEST,
            job_id=JOB_ID,
            tenant_id=TENANT,
            blueprint_digest=blueprint().canonical_digest,
            package_version="0.1.0",
        ),
        "evidence_bundle": SefEvidenceBundleView(bundle_digest=DIGEST, head_sha=SHA),
        "lease": SefLeaseView(
            lease_id=LEASE_ID,
            root_path="/lease",
            tenant_id=TENANT,
            expires_at="2099-01-01T00:00:00.000000Z",
            allowed_prefixes=(f"{APP}/", "agents/matcher/"),
        ),
        "egress": SefEgressView(
            job_id=JOB_ID,
            lease_id=LEASE_ID,
            deny_egress=True,
            enforcement="DECLARED_ONLY",
            enforcement_evidence_digest=None,
        ),
        "merge": SefMergeView(merged=False, merged_by_kind=None),
        **parts,
    }
    return SefDeliveryView(**view)
