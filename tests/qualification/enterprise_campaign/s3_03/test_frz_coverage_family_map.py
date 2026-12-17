"""ECS-S3-03: FRZ coverage map at family level, certifying-mode negative, digest record."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import pytest
from intergrax.platform.enterprise_audit import digests
from intergrax.platform.enterprise_audit import runner as runner_module
from intergrax.platform.enterprise_audit.contracts import AggregateAuditStatus, AuditMode, EnterpriseAuditExitCode
from intergrax.platform.enterprise_audit.digests import frz_coverage_artifact, manifest_digest
from intergrax.platform.enterprise_audit.manifest import load_default_manifest
from intergrax.platform.enterprise_audit.runner import EnterpriseAuditRunner

_ROOT = Path(__file__).resolve().parents[4]
_REC = _ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-03"
_BASELINE = _ROOT / "tests/qualification/ent_audit_x/baselines/ENTERPRISE_AUDIT_BASELINE.480550d8.archived.json"
_MANIFEST = load_default_manifest()
_FAMILY_RE = re.compile(r"^FRZ-[A-Z]+-(\*|\d+)$")


def _seeded_unmapped() -> tuple:
    seeded = dataclasses.replace(_MANIFEST[0], check_id="ENT-A-ZZZ-01")
    return (seeded, *_MANIFEST[1:])


def _record() -> dict:
    return json.loads((_REC / "frz_coverage_digest_record.v1.json").read_text(encoding="utf-8"))


def test_every_manifest_check_is_mapped_at_family_level() -> None:
    assert len(_MANIFEST) >= 85
    assert digests.frz_default_fallback_check_ids(_MANIFEST) == ()
    artifact = frz_coverage_artifact(_MANIFEST, strict=True)
    assert artifact["row_count"] == len(_MANIFEST)
    for row in artifact["rows"]:
        assert row["frz_mapping"], row["check_id"]
        assert all(_FAMILY_RE.match(m) for m in row["frz_mapping"]), row["check_id"]


def test_seeded_unmapped_check_fails_strict_artifact() -> None:
    with pytest.raises(ValueError, match="ENT-A-ZZZ-01"):
        frz_coverage_artifact(_seeded_unmapped(), strict=True)


def test_seeded_unmapped_check_fails_certifying_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("no check may execute")

    monkeypatch.setattr(runner_module, "execute_manifest_check", refuse)
    report, _m, code = EnterpriseAuditRunner(_ROOT, manifest_checks=_seeded_unmapped()).run(
        AuditMode.FAST, output_dir=tmp_path / "certifying", certifying_run=True
    )
    assert report.status is AggregateAuditStatus.BLOCKED
    assert code is EnterpriseAuditExitCode.VIOLATION
    assert [f.finding_id for f in report.findings] == ["FRZ:COVERAGE_DEFAULT_FALLBACK"]


def test_recorded_digests_equal_regenerated() -> None:
    rec = _record()
    payload = json.dumps(frz_coverage_artifact(_MANIFEST, strict=True), sort_keys=True, separators=(",", ":"))
    assert rec["manifest_check_count"] == len(_MANIFEST)
    assert rec["regenerated_manifest_digest"] == manifest_digest()
    assert rec["regenerated_frz_coverage_digest"] == hashlib.sha256(payload.encode()).hexdigest()


def test_pin_state_is_recorded_and_held_on_d5() -> None:
    rec = _record()
    pinned = json.loads(_BASELINE.read_text(encoding="utf-8"))["check_manifest_digest"]
    assert rec["pinned_baseline_manifest_digest"] == pinned
    assert rec["pin_matches_regenerated"] == (pinned == manifest_digest())
    assert "D-5" in (_REC / "D5_PIN_DECISION_REQUEST.md").read_text(encoding="utf-8")
