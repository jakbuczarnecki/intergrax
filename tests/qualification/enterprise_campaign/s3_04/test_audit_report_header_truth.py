# © Artur Czarnecki. All rights reserved.

"""ECS-S3-04: the audit report header states the actual promoted state (EQOA-A6-008)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from intergrax.platform.enterprise_audit import runner as runner_module
from intergrax.platform.enterprise_audit.contracts import (
    AuditCategory,
    AuditFinding,
    AuditMode,
    AuditSeverity,
    CheckRunOutcome,
    ManifestCheck,
)
from intergrax.platform.enterprise_audit.report import render_markdown
from intergrax.platform.enterprise_audit.runner import EnterpriseAuditRunner

_ROOT = Path(__file__).resolve().parents[4]
_A = "ENT-A-BND-01"
_B = "ENT-A-REL-02"


def _check(check_id: str) -> ManifestCheck:
    return ManifestCheck(
        check_id=check_id,
        pg_id="PG-001",
        entrypoint="tests/x.py",
        entrypoint_kind="pytest_file",
        modes=frozenset(AuditMode),
        fast_mandatory=check_id == _A,
        severity_default=AuditSeverity.ERROR,
        category=AuditCategory.ARCHITECTURE,
    )


def _header(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: AuditMode,
    *,
    certifying: bool,
    clean: bool,
    debt: AuditSeverity = AuditSeverity.TRACKED_DEBT,
) -> str:
    def fake_execute(check: ManifestCheck, _sandbox: object, *, mode: AuditMode) -> CheckRunOutcome:
        if clean or check.check_id == _A:
            return CheckRunOutcome(check_id=check.check_id, executed=True, skipped=False)
        finding = AuditFinding(
            finding_id=f"{check.check_id}:DEBT",
            check_id=check.check_id,
            severity=debt,
            category=AuditCategory.ARCHITECTURE,
            message="synthetic",
        )
        return CheckRunOutcome(check_id=check.check_id, executed=True, skipped=False, exit_code=1, findings=(finding,))

    monkeypatch.setattr(runner_module, "execute_manifest_check", fake_execute)
    runner = EnterpriseAuditRunner(_ROOT, manifest_checks=(_check(_A), _check(_B)))
    report, manifest, _code = runner.run(mode, output_dir=tmp_path / "run", certifying_run=certifying)
    return render_markdown(report, manifest).split("## Qualification limitations")[0]


def test_unpromoted_fast_header_has_no_full_or_freeze(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    header = _header(monkeypatch, tmp_path, AuditMode.FAST, certifying=False, clean=False)
    assert "- **Mode:** FAST" in header
    assert "- **Coverage achieved:** PARTIAL" in header
    assert not re.search(r"\b(FULL|FREEZE)\b", header)


def test_unpromoted_clean_fast_header_has_no_full_or_freeze(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    header = _header(monkeypatch, tmp_path, AuditMode.FAST, certifying=True, clean=True)
    assert not re.search(r"\b(FULL|FREEZE)\b", header)
    assert "- **Certifying run:** yes" in header or "- **Certifying run:** no" in header


@pytest.mark.parametrize("mode", [AuditMode.FULL, AuditMode.FREEZE])
def test_unpromoted_full_or_freeze_never_claims_full_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: AuditMode
) -> None:
    header = _header(monkeypatch, tmp_path, mode, certifying=False, clean=False, debt=AuditSeverity.ERROR)
    assert "- **Coverage achieved:** PARTIAL" in header
    assert "- **Coverage achieved:** FULL" not in header
    assert "- **Certifying run:** no" in header


@pytest.mark.parametrize("mode", [AuditMode.FULL, AuditMode.FREEZE])
def test_promoted_state_is_shown_truthfully(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: AuditMode) -> None:
    header = _header(monkeypatch, tmp_path, mode, certifying=False, clean=True)
    assert f"- **Mode:** {mode.value}" in header
    assert "- **Coverage achieved:** FULL" in header


@pytest.mark.parametrize("mode", [AuditMode.FULL, AuditMode.FREEZE])
def test_tracked_debt_run_header_is_not_pass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: AuditMode) -> None:
    """All checks ran (coverage FULL) but tracked debt remains: the header status must stay PARTIAL, not PASS."""
    header = _header(monkeypatch, tmp_path, mode, certifying=False, clean=False)
    assert "- **Status:** PARTIAL" in header
    assert "- **Status:** PASS" not in header
    assert "- **Certifying run:** no" in header
