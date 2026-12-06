# © Artur Czarnecki. All rights reserved.

"""ECAP section 2.C executable (T-IGX-052-E, DP-54): FREEZE-mode exit codes on synthetic fixtures.

Fixtures under ``fixtures/ecap_2c/`` are synthetic; they are not audit evidence.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from scripts.qualification import ecap_section_2c_gate as gate

pytestmark = [pytest.mark.unit]

REPO = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ecap_2c"
SCRIPT = REPO / "scripts" / "qualification" / "ecap_section_2c_gate.py"
AS_OF = "2027-01-15"
SHA = "1" * 40


def _argv(case: str, *extra: str) -> list[str]:
    return [
        "--report",
        str(FIXTURES / case / "enterprise_audit_report.json"),
        "--classification",
        str(FIXTURES / case / "classification.json"),
        "--mode",
        "FREEZE",
        "--as-of",
        AS_OF,
        *extra,
    ]


def _load(case: str) -> tuple[dict[str, Any], dict[str, Any]]:
    report = json.loads((FIXTURES / case / "enterprise_audit_report.json").read_text(encoding="utf-8"))
    register = json.loads((FIXTURES / case / "classification.json").read_text(encoding="utf-8"))
    return report, register


@pytest.mark.parametrize(
    ("case", "exit_code", "field", "ids"),
    [
        ("conforming", 0, None, []),
        ("blocker", 1, "blocker", ["F-BLOCK-1"]),
        ("unclassified", 1, "unclassified", ["F-NEW-1"]),
        ("expired_debt", 1, "expired_debt", ["F-DEBT-1"]),
    ],
)
def test_freeze_mode_exit_codes(
    case: str, exit_code: int, field: str | None, ids: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "verdict.json"
    assert gate.main(_argv(case, "--expected-sha", SHA, "--output", str(out))) == exit_code
    verdict = json.loads(out.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == verdict
    assert verdict["verdict"] == ("PASS" if exit_code == 0 else "FAIL")
    for name in ("blocker", "unclassified", "expired_debt"):
        assert verdict[name] == (ids if name == field else [])


def test_executable_runs_standalone() -> None:
    ok = subprocess.run(
        [sys.executable, str(SCRIPT), *_argv("conforming")], capture_output=True, text=True, check=False
    )
    bad = subprocess.run([sys.executable, str(SCRIPT), *_argv("blocker")], capture_output=True, text=True, check=False)
    assert (ok.returncode, bad.returncode) == (0, 1), (ok.stderr, bad.stderr)


def test_blocker_severity_cannot_be_classified_away() -> None:
    report, register = _load("blocker")
    register["findings"][-1]["class"] = "NONBLOCKING_FUTURE_IMPROVEMENT"
    verdict = gate.evaluate(report, register, mode="FREEZE", as_of=date.fromisoformat(AS_OF))
    assert verdict.blocker == ["F-BLOCK-1"]


@pytest.mark.parametrize("change", [{"class": "SOMETHING_ELSE"}, {"class": None}])
def test_unknown_class_counts_as_unclassified(change: dict[str, Any]) -> None:
    report, register = _load("conforming")
    register["findings"][2].update(change)
    verdict = gate.evaluate(report, register, mode="FREEZE", as_of=date.fromisoformat(AS_OF))
    assert verdict.unclassified == ["F-WARN-1"]


@pytest.mark.parametrize("change", [{"disposition": " "}, {"expires_on": None}, {"expires_on": "next year"}])
def test_debt_without_disposition_or_valid_expiry_is_expired(change: dict[str, Any]) -> None:
    report, register = _load("conforming")
    register["findings"][1].update(change)
    verdict = gate.evaluate(report, register, mode="FREEZE", as_of=date.fromisoformat(AS_OF))
    assert verdict.expired_debt == ["F-DEBT-1"]


def _mutate(target: str, path: tuple[str, ...], value: object) -> tuple[dict[str, Any], dict[str, Any]]:
    report, register = _load("conforming")
    node: Any = report if target == "report" else register
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return report, register


@pytest.mark.parametrize(
    ("target", "path", "value"),
    [
        ("report", ("audit_mode",), "FULL"),
        ("report", ("certifying_run",), False),
        ("report", ("execution_manifest", "run_status"), "interrupted"),
        ("report", ("execution_manifest", "checks_skipped"), 1),
        ("report", ("current_sha",), "2" * 40),
        ("register", ("schema",), "other"),
        ("register", ("findings",), [{"finding_id": "F-GHOST", "class": "N/A_WITH_EVIDENCE"}]),
    ],
)
def test_freeze_contract_errors(target: str, path: tuple[str, ...], value: object) -> None:
    report, register = _mutate(target, path, value)
    with pytest.raises(gate.ContractError):
        gate.evaluate(report, register, mode="FREEZE", as_of=date.fromisoformat(AS_OF), expected_sha=SHA)


def test_duplicate_classification_entry_is_contract_error() -> None:
    report, register = _load("conforming")
    register["findings"].append(copy.deepcopy(register["findings"][0]))
    with pytest.raises(gate.ContractError):
        gate.evaluate(report, register, mode="FREEZE", as_of=date.fromisoformat(AS_OF))


def test_full_mode_skips_freeze_identity_checks() -> None:
    report, register = _mutate("report", ("audit_mode",), "FULL")
    verdict = gate.evaluate(report, register, mode="FULL", as_of=date.fromisoformat(AS_OF))
    assert verdict.verdict == "PASS"


def test_cli_contract_error_exit_code(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    argv = ["--report", str(missing), "--classification", str(missing), "--as-of", AS_OF]
    assert gate.main(argv) == int(gate.ExitCode.CONTRACT_ERROR)
