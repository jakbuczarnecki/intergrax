# © Artur Czarnecki. All rights reserved.

"""HO-1..HO-7 and the boundary checks of a SEF-X delivery; every check fails closed.

A verified delivery is an engineering result only, never a business verdict.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, get_args

from intergrax.contracts.validation import compute_sha256_content_digest
from intergrax.scaffold.agent_catalog import BUILTIN_AGENTS

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import (
    EngineeringHandoffRequest,
    EngineeringJobOutput,
    PackageIdentity,
    ScenarioBlueprint,
    SefJobRef,
)
from agents.scenario_factory.contracts.base import Digest, GitSha, SfxContractModel

from ..errors import WorkspaceRefused
from ..tree_digest import generated_tree_digest, tree_files
from .boundaries import EngineeringGates, SubmissionRecord
from .sef import SefDeliveryView

CheckId = Literal[
    "HO1_LINEAGE",
    "HO2_HUMAN_SUBMIT",
    "HO3_JOB_REFERENCE",
    "HO4_CONFORMANCE",
    "HO5_OUTCOME",
    "HO6_OPERATOR_MERGE",
    "HO7_PINNED_EVIDENCE",
    "TENANT_BINDING",
    "WORKSPACE_LEASE",
    "WORKSPACE_CONFINEMENT",
    "EGRESS",
]

# State names of the published SEF execution FSM (ASF-SEF master plan, Deliverable 7).
_DELIVERED_STATES = frozenset({"publishable", "closed"})
_STATE_TO_JOB_STATE: dict[str, Literal["FAILED", "WAITING"]] = {"failed": "FAILED", "paused": "WAITING"}
_AGENT_ID = re.compile(r"^[a-z][a-z0-9_]*$")

LIMITATION_PENDING_CONTRACT = "sfx.limitation.sef_contract_not_published"
LIMITATION_BUNDLE_DIGEST = "sfx.limitation.evidence_bundle_digest_not_recomputed"
LIMITATION_LEASE_TIME = "sfx.limitation.lease_liveness_during_execution_not_evidenced"
LIMITATION_EGRESS = "sfx.limitation.egress_provider_enforcement_not_evidenced"


class CheckResult(SfxContractModel):
    check_id: CheckId
    passed: bool
    reason: str | None


class BundleVerification(SfxContractModel):
    """Engineering result of one delivery; ``output`` exists only when every check passed."""

    result_label: Literal["ENGINEERING_RESULT_NOT_BUSINESS_VERDICT"]
    job: SefJobRef
    checks: tuple[CheckResult, ...]
    verified: bool
    limitations: tuple[str, ...]
    head_sha: GitSha | None
    evidence_bundle_digest: Digest | None
    output: EngineeringJobOutput | None

    def check(self, check_id: CheckId) -> CheckResult:
        return next(item for item in self.checks if item.check_id == check_id)


def job_state_for_sef_state(state: str) -> Literal["FAILED", "WAITING"] | None:
    """HO-5 one-to-one failure mapping; ``None`` for a state that is no failure or pause."""
    return _STATE_TO_JOB_STATE.get(state)


def verify_delivery_bundle(
    *,
    tenant_id: str,
    request: EngineeringHandoffRequest,
    blueprint: ScenarioBlueprint,
    record: SubmissionRecord,
    job: SefJobRef,
    approver_id: str,
    delivery: SefDeliveryView | None,
    delivered_root: Path,
    gates: EngineeringGates | None,
) -> BundleVerification:
    view = delivery or SefDeliveryView(
        execution=None, manifest=None, evidence_bundle=None, lease=None, egress=None, merge=None
    )
    files = _delivered_files(delivered_root)
    reasons: dict[CheckId, str | None] = {
        "HO1_LINEAGE": _lineage(request, blueprint, view, files),
        "HO2_HUMAN_SUBMIT": _human_submit(request, record, job, approver_id),
        "HO3_JOB_REFERENCE": _job_reference(record, job, view),
        "HO4_CONFORMANCE": _conformance(tenant_id, blueprint, delivered_root, files, gates),
        "HO5_OUTCOME": _outcome(view),
        "HO6_OPERATOR_MERGE": _operator_merge(view),
        "HO7_PINNED_EVIDENCE": _pinned_evidence(view),
        "TENANT_BINDING": _tenant_binding(tenant_id, record, view),
        "WORKSPACE_LEASE": _lease(tenant_id, request, blueprint, view),
        "WORKSPACE_CONFINEMENT": _confinement(blueprint, view, files),
        "EGRESS": _egress(job, view),
    }
    checks = tuple(
        CheckResult(check_id=check_id, passed=reasons[check_id] is None, reason=reasons[check_id])
        for check_id in get_args(CheckId)
    )
    verified = all(item.passed for item in checks)
    limitations = [LIMITATION_PENDING_CONTRACT, LIMITATION_BUNDLE_DIGEST, LIMITATION_LEASE_TIME]
    egress = view.egress
    if egress is None or egress.enforcement != "PROVIDER_ENFORCED" or egress.enforcement_evidence_digest is None:
        limitations.append(LIMITATION_EGRESS)
    output: EngineeringJobOutput | None = None
    if verified and view.manifest is not None and view.evidence_bundle is not None:
        application = blueprint.workspace_path.rstrip("/")
        output = EngineeringJobOutput(
            package=PackageIdentity(
                package_id=application.removeprefix("applications/"),
                package_version=view.manifest.package_version,
                package_checksum=generated_tree_digest(delivered_root / application),
            ),
            generated_tree_digest=generated_tree_digest(delivered_root),
            delivery_manifest_digest=canonical_digest(view.manifest),
            evidence_bundle_digest=view.evidence_bundle.bundle_digest,
        )
    return BundleVerification(
        result_label="ENGINEERING_RESULT_NOT_BUSINESS_VERDICT",
        job=job,
        checks=checks,
        verified=verified,
        limitations=tuple(limitations),
        head_sha=None if view.execution is None else view.execution.head_sha,
        evidence_bundle_digest=None if view.evidence_bundle is None else view.evidence_bundle.bundle_digest,
        output=output,
    )


def _delivered_files(root: Path) -> dict[str, Path] | None:
    """The delivered files, or ``None`` when the tree cannot be fully inspected."""
    if not root.is_absolute() or not root.is_dir():
        return None
    try:
        # Interpreter caches are outside the tree digest, so they could carry unlisted content.
        if any(path.name == "__pycache__" for path in root.rglob("*")):
            return None
        return tree_files(root)
    except (WorkspaceRefused, OSError):
        return None


def _lineage(
    request: EngineeringHandoffRequest,
    blueprint: ScenarioBlueprint,
    view: SefDeliveryView,
    files: dict[str, Path] | None,
) -> str | None:
    manifest = view.manifest
    if manifest is None:
        return "no delivery manifest"
    if not manifest.blueprint_digest == request.blueprint_digest == blueprint.canonical_digest:
        return "the manifest does not reference the approved blueprint digest"
    if files is None:
        return "the delivered tree cannot be inspected"
    if not manifest.artifact_digests:
        return "the manifest lists no artifacts"
    for artifact in manifest.artifact_digests:
        path = files.get(artifact.path)
        if path is None or compute_sha256_content_digest(path.read_bytes()) != artifact.digest:
            return f"artifact digest is not reproducible: {artifact.path}"
    return None


def _human_submit(
    request: EngineeringHandoffRequest, record: SubmissionRecord, job: SefJobRef, approver_id: str
) -> str | None:
    draft = request.sef_intent_draft
    if draft is None or draft.intent_id != job.intent_id or canonical_digest(draft) != record.draft_digest:
        return "the job does not belong to the submitted draft"
    if record.path == "DELEGATED":
        return "the draft was submitted under a delegation grant, not by a human"
    if record.path != "HUMAN":
        return "how the draft was submitted is not recorded"
    if not record.submitted_by == draft.operator_id == approver_id:
        return "the draft was not submitted by its human approver"
    return None


def _job_reference(record: SubmissionRecord, job: SefJobRef, view: SefDeliveryView) -> str | None:
    execution, manifest = view.execution, view.manifest
    if record.job != job or execution is None or manifest is None:
        return "the delivery cannot be tied to the recorded job reference"
    if not execution.job_id == manifest.job_id == job.job_id or execution.intent_id != job.intent_id:
        return "the delivery belongs to another job"
    return None


def _conformance(
    tenant_id: str,
    blueprint: ScenarioBlueprint,
    delivered_root: Path,
    files: dict[str, Path] | None,
    gates: EngineeringGates | None,
) -> str | None:
    if files is None:
        return "the delivered tree cannot be inspected"
    if gates is None:
        return "the SFX gates are not available"
    try:
        from scripts.proof.scenario_architecture_conformance import validate_scenario_application_architecture

        report = validate_scenario_application_architecture(
            repo_root=delivered_root,
            scenario_slug=blueprint.scenario_slug,
            package_root=delivered_root / blueprint.workspace_path.rstrip("/"),
            skip_lifecycle_check=True,
        )
    except ImportError:
        return "the conformance tooling is not available"
    except (OSError, SyntaxError, ValueError):
        return "the conformance check did not complete"
    if report.skipped or not report.ok:
        return "scenario architecture conformance failed"
    violations = gates.violations(tenant_id=tenant_id, blueprint=blueprint, delivered_root=delivered_root)
    return f"SFX gates failed: {', '.join(violations)}" if violations else None


def _outcome(view: SefDeliveryView) -> str | None:
    if view.execution is None:
        return "no execution record"
    state = view.execution.state
    mapped = job_state_for_sef_state(state)
    if mapped is not None:
        return f"SEF state {state} maps to job state {mapped}"
    if state not in _DELIVERED_STATES:
        return f"SEF state {state} is not a delivery"
    return None


def _operator_merge(view: SefDeliveryView) -> str | None:
    if view.merge is None:
        return "no merge evidence"
    if view.merge.merged and view.merge.merged_by_kind != "HUMAN":
        return "the delivery was merged without a human"
    return None


def _pinned_evidence(view: SefDeliveryView) -> str | None:
    execution, manifest, bundle = view.execution, view.manifest, view.evidence_bundle
    if execution is None or manifest is None or bundle is None:
        return "evidence is missing"
    if bundle.bundle_digest != manifest.evidence_bundle_digest:
        return "the manifest names another evidence bundle"
    if bundle.head_sha != execution.head_sha:
        return "the evidence is pinned to another SHA"
    return None


def _tenant_binding(tenant_id: str, record: SubmissionRecord, view: SefDeliveryView) -> str | None:
    if view.manifest is None or view.lease is None:
        return "the tenant of the delivery is not evidenced"
    if not record.tenant_id == view.manifest.tenant_id == view.lease.tenant_id == tenant_id:
        return "the delivery belongs to another tenant"
    return None


def _expected_prefixes(blueprint: ScenarioBlueprint) -> tuple[str, ...]:
    agents = (
        f"agents/{agent.agent_id}/"
        for agent in blueprint.agents
        if _AGENT_ID.match(agent.agent_id) and agent.agent_id not in BUILTIN_AGENTS
    )
    return (blueprint.workspace_path.rstrip("/") + "/", *agents)


def _inside(path: str, prefixes: tuple[str, ...]) -> bool:
    segments = path.rstrip("/").split("/")
    if "\\" in path or ":" in path or any(segment in ("", ".", "..") for segment in segments):
        return False
    return path.startswith(prefixes)


def _lease(
    tenant_id: str, request: EngineeringHandoffRequest, blueprint: ScenarioBlueprint, view: SefDeliveryView
) -> str | None:
    lease, execution, draft = view.lease, view.execution, request.sef_intent_draft
    if lease is None or execution is None or draft is None:
        return "no workspace lease evidence"
    if lease.tenant_id != tenant_id or lease.lease_id != execution.lease_id:
        return "the lease does not belong to this execution"
    # Both are canonical UTC timestamps, so text order is time order.
    if lease.expires_at <= draft.created_at:
        return "the lease expired before the intent existed"
    expected = _expected_prefixes(blueprint)
    if not lease.allowed_prefixes or not all(_inside(prefix, expected) for prefix in lease.allowed_prefixes):
        return "the lease allows writes outside the scenario workspace"
    return None


def _confinement(blueprint: ScenarioBlueprint, view: SefDeliveryView, files: dict[str, Path] | None) -> str | None:
    if files is None or view.manifest is None or view.lease is None:
        return "writes cannot be checked"
    listed = {artifact.path for artifact in view.manifest.artifact_digests}
    unlisted = sorted(set(files) - listed)
    if unlisted:
        return f"a file is not listed in the manifest: {unlisted[0]}"
    expected = _expected_prefixes(blueprint)
    leased = tuple(prefix.rstrip("/") + "/" for prefix in view.lease.allowed_prefixes)
    for path in sorted(listed):
        if not _inside(path, expected) or not leased or not path.startswith(leased):
            return f"a write is outside the leased workspace: {path}"
    return None


def _egress(job: SefJobRef, view: SefDeliveryView) -> str | None:
    egress, execution = view.egress, view.execution
    if egress is None or execution is None:
        return "no egress evidence"
    if egress.job_id != job.job_id or egress.lease_id != execution.lease_id:
        return "the egress evidence belongs to another execution"
    if not egress.deny_egress:
        return "egress was not denied"
    return None
