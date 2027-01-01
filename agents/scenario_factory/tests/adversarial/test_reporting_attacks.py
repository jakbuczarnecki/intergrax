# © Artur Czarnecki. All rights reserved.

"""Attacks on the exported PoC package: forged records, leaks and stripped labels (SFS-W2-10)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from agents.scenario_factory.persistence import SfxScopeViolation
from agents.scenario_factory.proof_level import ProofLevelRefused
from agents.scenario_factory.reporting import (
    PackageExportRefused,
    PackageSource,
    PocPackage,
    build_package,
    verify_package,
)
from agents.scenario_factory.reporting.verify_bundle import sha256
from agents.scenario_factory.tests.adversarial.synthetic import credential, resealed
from agents.scenario_factory.tests.reporting import support as r

pytestmark = pytest.mark.integration


@pytest.fixture
def ref1(tmp_path: Path) -> r.World:
    return r.world(tmp_path)


def _written(package: PocPackage, tmp_path: Path) -> Path:
    destination = tmp_path / "package-out"
    package.write(destination)
    return destination


def test_a_report_carrying_another_tenants_evaluation_is_not_exported(ref1: r.World) -> None:
    report = ref1.report()
    foreign = resealed(report.evaluation_report, tenant_id=r.OTHER_TENANT.tenant_id)
    request = ref1.package_request(report=replace(report, evaluation_report=foreign))
    with pytest.raises((PackageExportRefused, SfxScopeViolation)):
        build_package(r.SCOPE, request, approvals=r.Approvals())


def test_a_rewritten_pass_is_not_exported(ref1: r.World) -> None:
    """Verdict and report are resealed to PASS consistently; the run report still names the first verdict."""
    report = ref1.report()
    verdict = resealed(report.verdict, overall="PASS")
    evaluation = resealed(report.evaluation_report, business_verdict="PASS", verdict_digest=verdict.canonical_digest)
    request = ref1.package_request(report=replace(report, verdict=verdict, evaluation_report=evaluation))
    with pytest.raises(ProofLevelRefused, match=r"^sfx\.proof\.evidence_missing: records/evaluation_verdict\.json"):
        build_package(r.SCOPE, request, approvals=r.Approvals())


def test_a_pass_rewritten_in_the_written_package_does_not_replay(ref1: r.World, tmp_path: Path) -> None:
    """The record and every digest of it in the manifest are rewritten; the cases still say otherwise."""
    package = build_package(r.SCOPE, ref1.package_request(), approvals=r.Approvals())
    root = _written(package, tmp_path)
    path = root / "records" / "evaluation_verdict.json"
    before = path.read_bytes()
    verdict = json.loads(before)
    assert verdict["overall"] != "PASS"
    after = json.dumps(verdict | {"overall": "PASS"}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    path.write_bytes(after.encode("utf-8"))
    manifest = json.loads(
        (root / "manifest.json").read_bytes().replace(sha256(before).encode(), sha256(path.read_bytes()).encode())
    )
    for entry in manifest["files"]:
        if entry["path"] == "records/evaluation_verdict.json":
            entry["size"] = len(path.read_bytes())
    content = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    (root / "manifest.json").write_bytes(content)
    findings = verify_package(root, tenant_id=r.SCOPE.tenant_id, bundle_digest=sha256(content))
    assert "replay: overall PASS with a case that did not pass" in findings


@pytest.mark.parametrize(
    "content",
    [
        ('{"note":"' + credential().replace("-", "\\u002d") + '"}').encode("ascii"),
        credential().encode("utf-16-le"),
    ],
    ids=["json_escaped", "utf16"],
)
def test_an_encoded_credential_is_never_packaged(ref1: r.World, content: bytes) -> None:
    request = ref1.package_request(sources=(PackageSource("note.json", content, "SYNTHETIC"),))
    with pytest.raises(PackageExportRefused):
        build_package(r.SCOPE, request, approvals=r.Approvals())


def test_labels_stripped_from_the_texts_are_found_after_resealing(ref1: r.World, tmp_path: Path) -> None:
    """Manifest entries are recomputed, so only the label rules can see the change."""
    package = build_package(r.SCOPE, ref1.package_request(), approvals=r.Approvals())
    root = _written(package, tmp_path)
    manifest = json.loads((root / "manifest.json").read_bytes())
    for entry in manifest["files"]:
        if entry["path"] in ("NOTICE.txt", "report/business_report.md"):
            body = (root / entry["path"]).read_bytes().replace(b"NOT PRODUCTION", b"PRODUCTION READY")
            (root / entry["path"]).write_bytes(body)
            entry.update(sha256=sha256(body), size=len(body))
    manifest["result_label"] = None
    content = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (root / "manifest.json").write_bytes(content)
    findings = verify_package(root, tenant_id=r.SCOPE.tenant_id, bundle_digest=sha256(content))
    assert "NOTICE.txt: the NOT PRODUCTION label is missing" in findings
    assert "report/business_report.md: the NOT PRODUCTION label is missing" in findings
    assert "replay: same result label does not hold" in findings
