# © Artur Czarnecki. All rights reserved.

"""Portable, replayable POC package of one reported run.

The content is a pure function of the inputs: no export time, host name or local path.
``PocPackage.digest`` (SHA-256 of ``manifest.json``) goes to the recipient outside the
package. Every package is labelled ``NOT PRODUCTION``; a demonstration package
(OD-SFX-R2-04: internal use only) also expires.

Sealed evaluation content never enters: the caller states the origin of the scenario and
of every source (``SEALED`` is refused) and passes the published digests of sealed files,
which no packaged file may equal.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from intergrax.contracts.external_operations.safety import assert_no_secrets_in_audit_payload

from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.contracts import PrincipalRef, ScenarioApprovalRef
from agents.scenario_factory.contracts.base import SfxRecord
from agents.scenario_factory.execution import BlueprintApprovalCheck
from agents.scenario_factory.intake.masking import bound_masker
from agents.scenario_factory.intake.secrets import content_holds_secret
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.proof_level import require_proven_package
from agents.scenario_factory.safety.confinement import read_confined_tree

from . import verify_bundle as verifier
from .errors import PackageExportRefused
from .render import render_markdown
from .reporter import BusinessRunReport

ContentOrigin = Literal["REFERENCE", "SYNTHETIC", "SEALED"]
_OPEN_ORIGINS = ("REFERENCE", "SYNTHETIC")
#: A line of an environment template that names a variable and gives it no value (``# API_KEY=``).
_UNSET_VARIABLE = re.compile(r"^[ \t]*#?[ \t]*[A-Z][A-Z0-9_]*=[ \t\r]*$", re.MULTILINE)

_REPLAY_TEXT = f"""# {verifier.LABEL}: replay instructions

1. Obtain the package digest and tenant id from the sender, outside this package.
2. With Python 3.12, standard library only, no network:
   `python -I verify.py . --tenant <tenant> --digest <sha256:...>`
   Prefer your own copy of the verifier over the one in this package.
3. The verifier checks every file against `manifest.json`, the label, the tenant, the
   approved record digests and the packaged tree, and replays the recorded oracle
   comparisons from `records/test_plan.json` and `records/run_result.json`.
4. Running the code again is separate: build `package/` in a clean LAB sandbox of the
   Intergrax platform and run the cases of `records/test_plan.json` at authority L2 with
   the fixtures in `fixtures/`. The platform itself is not part of this package.
"""


@dataclass(frozen=True, slots=True)
class PackageSource:
    """One fixture or document of the caller; the origin has no default on purpose."""

    name: str
    content: bytes
    origin: ContentOrigin


@dataclass(frozen=True, slots=True)
class DemonstrationTerms:
    expires_at: str


@dataclass(frozen=True, slots=True)
class PackageRequest:
    report: BusinessRunReport
    approval: ScenarioApprovalRef
    contributors: tuple[PrincipalRef, ...]
    package_root: Path
    scenario_origin: ContentOrigin
    sealed_digests: frozenset[str]
    sources: tuple[PackageSource, ...] = ()
    demonstration: DemonstrationTerms | None = None


@dataclass(frozen=True, slots=True)
class PocPackage:
    """``files`` includes the manifest."""

    files: tuple[tuple[str, bytes], ...]
    digest: str

    def __post_init__(self) -> None:
        require_proven_package(dict(self.files))

    def write(self, destination: Path) -> None:
        """Write into a directory that does not exist yet."""
        destination.mkdir(parents=False, exist_ok=False)
        for name, content in self.files:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_package(scope: SfxScope, request: PackageRequest, *, approvals: BlueprintApprovalCheck) -> PocPackage:
    """Assemble, check and seal the package of one report; raises and returns nothing partial."""
    report = request.report
    records: dict[str, SfxRecord] = {
        "approval": request.approval,
        "blueprint": report.blueprint,
        "evaluation_report": report.evaluation_report,
        "evaluation_verdict": report.verdict,
        "run_report": report.run_report,
        "run_result": report.run_result,
        "test_plan": report.test_plan,
    }
    _require_bound(scope, request, records, approvals)

    files: dict[str, bytes] = {f"records/{name}.json": canonical_json_bytes(record) for name, record in records.items()}
    for name, content in _package_tree(request).items():
        files[f"package/{name}"] = content
    for source in request.sources:
        path = f"fixtures/{source.name}"
        if source.origin not in _OPEN_ORIGINS:
            raise PackageExportRefused("sfx.reporting.sealed_content", "a source is not open content")
        if not verifier.path_allowed(path) or path in files:
            raise PackageExportRefused("sfx.reporting.source_name", "a source name is unsafe or repeated")
        files[path] = source.content
    purpose = "REPRODUCTION" if request.demonstration is None else "INTERNAL_DEMONSTRATION"
    notice = [
        f"{verifier.LABEL}",
        f"Tenant: {scope.tenant_id}. Sandbox L2 result of a LAB run.",
        "No production credential, endpoint or customer use. Internal demonstration only (OD-SFX-R2-04).",
        *report.limitations,
    ]
    files[verifier.NOTICE] = ("\n".join(notice) + "\n").encode("utf-8")
    files[verifier.REPORT_TEXT] = render_markdown(report).encode("utf-8")
    files["REPLAY.md"] = _REPLAY_TEXT.encode("utf-8")
    files[verifier.EVIDENCE_INDEX] = _json_bytes(
        {
            "tenant_id": scope.tenant_id,
            "evidence": [
                {"evidence_ref": item.evidence_ref, "content_digest": item.content_digest} for item in report.evidence
            ],
        }
    )
    _require_clean(files, request.sealed_digests)
    files[verifier.VERIFIER] = Path(verifier.__file__).read_bytes().replace(b"\r\n", b"\n")

    manifest = _json_bytes(
        {
            "schema": verifier.BUNDLE_SCHEMA,
            "label": verifier.LABEL,
            "purpose": purpose,
            "expires_at": None if request.demonstration is None else request.demonstration.expires_at,
            "tenant_id": scope.tenant_id,
            "workspace_id": scope.workspace_id,
            "scenario_id": report.run_report.scenario_id,
            "run_id": report.run_report.run_id,
            "result_label": report.result_label,
            "package_tree_digest": report.run_result.package_tree_digest,
            "versions": {
                "bundle": verifier.BUNDLE_SCHEMA,
                "package": report.run_report.package.package_version,
                "measurement_sha": report.run_report.measurement_sha,
                **{name: record.SCHEMA_ID for name, record in records.items()},
            },
            "records": {name: record.canonical_digest for name, record in records.items()},
            "files": [
                {"path": path, "sha256": verifier.sha256(files[path]), "size": len(files[path])}
                for path in sorted(files)
            ],
        }
    )
    _require_clean({verifier.MANIFEST: manifest}, request.sealed_digests)
    files[verifier.MANIFEST] = manifest
    return PocPackage(files=tuple(sorted(files.items())), digest=verifier.sha256(manifest))


def _require_bound(
    scope: SfxScope,
    request: PackageRequest,
    records: dict[str, SfxRecord],
    approvals: BlueprintApprovalCheck,
) -> None:
    if request.scenario_origin not in _OPEN_ORIGINS:
        raise PackageExportRefused("sfx.reporting.sealed_content", "the scenario is not open content")
    report = request.report
    for record in records.values():
        record.verify_digest()
    # Every record by the members it has, so a new record type cannot be left out.
    scenario_id = report.run_result.scenario_id
    for name, record in records.items():
        members = record.model_dump()
        scope.require(
            tenant_id=members.get("tenant_id", scope.tenant_id),
            workspace_id=members.get("workspace_id", scope.workspace_id),
        )
        if members.get("scenario_id", scenario_id) != scenario_id:
            raise PackageExportRefused("sfx.reporting.foreign_record", f"{name} is of another scenario")
    blueprint = report.blueprint
    if request.approval.approved_artifact_digest != blueprint.canonical_digest:
        raise PackageExportRefused("sfx.reporting.approval", "the approval covers another blueprint")
    try:
        approvals.require_valid(
            request.approval,
            blueprint,
            approval_kind="BLUEPRINT_APPROVAL",
            contributors=request.contributors,
        )
    except ValueError as exc:
        raise PackageExportRefused("sfx.reporting.approval", "the approval is not valid for this blueprint") from exc
    if request.demonstration is not None:
        expires = datetime.fromisoformat(request.demonstration.expires_at)
        if expires.tzinfo is None or expires <= datetime.fromisoformat(report.run_report.created_at):
            raise PackageExportRefused("sfx.reporting.expiry", "the expiry must be a later time with an offset")


def _package_tree(request: PackageRequest) -> dict[str, bytes]:
    root = request.package_root.resolve()
    files, findings = read_confined_tree(root.parent, root)
    # Interpreter caches are neither read nor part of the tree digest, so they are left out.
    findings = [item for item in findings if item.code != "sfx.safety.confinement.compiled_cache"]
    if findings:
        codes = sorted({finding.code for finding in findings})
        raise PackageExportRefused("sfx.reporting.package_tree", f"the tree is not packageable: {codes}")
    if verifier.tree_digest(files) != request.report.run_result.package_tree_digest:
        raise PackageExportRefused("sfx.reporting.package_tree", "the tree is not the tree that ran")
    return files


def _require_clean(files: dict[str, bytes], sealed_digests: frozenset[str]) -> None:
    for path, content in files.items():
        if verifier.sha256(content) in sealed_digests:
            raise PackageExportRefused(
                "sfx.reporting.sealed_content", f"the file {verifier.sha256(content)} equals a sealed file"
            )
        kinds = verifier.leak_findings(content)
        try:
            text = _UNSET_VARIABLE.sub("", content.decode("utf-8", errors="replace"))
            assert_no_secrets_in_audit_payload([text])
        except ValueError:
            kinds = [*kinds, "secret"]
        if content_holds_secret(content):
            kinds = [*kinds, "secret"]
        if kinds:
            raise PackageExportRefused(
                "sfx.reporting.leak", f"the file {verifier.sha256(content)} contains {sorted(set(kinds))}"
            )
        # A packaged file is bound by its digest and cannot be rewritten, so it is refused.
        masker = bound_masker()
        decoded = content.decode("utf-8", errors="replace")
        if masker is not None and masker.mask(decoded, "REPORT") != decoded:
            raise PackageExportRefused(
                "sfx.reporting.personal_data",
                f"the file {verifier.sha256(content)} holds a personal field; remove or mask it at its source",
            )
