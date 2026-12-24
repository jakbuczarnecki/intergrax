# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501

"""AFS-W7-21 counters and the SHA ladder check (AFS-W7-05-P16)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from scripts.governance import arch_freeze_counters as c
from scripts.governance import arch_freeze_ladder_check as ladder
from scripts.governance import verify_arch_freeze_plan_traceability as v

pytestmark = pytest.mark.unit

_SPEC = v._REPO / "docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md"
_NA = v.STATUS_NOT_APPLICABLE
_PASSING = "FRZ-BND-01"
_FIXTURE_IDS = (_PASSING, *c.X1_IDS, *c.X3_IDS, *c.W8_IDS)
_FIXTURE_FAMILIES = len({fid.split("-")[1] for fid in _FIXTURE_IDS})


# --------------------------------------------------------------------------------------
# Exclusion sets vs the specification
# --------------------------------------------------------------------------------------


def _appendix_a_exclusions() -> dict[str, str]:
    """FRZ_ID -> exclusion tag (X-n) of the last Appendix A column."""
    text = _SPEC.read_text(encoding="utf-8")
    appendix = text.split("## Appendix A", 1)[1].split("## Appendix B", 1)[0]
    found: dict[str, str] = {}
    for line in appendix.splitlines():
        m = re.match(r"\| (FRZ-[A-Z]+-\d+) \|.*\| (X-\d+)\b[^|]*\|$", line)
        if m:
            found[m.group(1)] = m.group(2)
    return found


@pytest.mark.parametrize(("tag", "ids"), [("X-1", c.X1_IDS), ("X-3", c.X3_IDS)])
def test_exclusion_sets_match_spec_appendix_a(tag: str, ids: tuple[str, ...]) -> None:
    assert sorted(ids) == sorted(fid for fid, found in _appendix_a_exclusions().items() if found == tag)


def test_w8_set_matches_the_spec_stage_text() -> None:
    m = re.search(r"except the W8 set \{FRZ-FRZ-([^}]*)\}", _SPEC.read_text(encoding="utf-8"))
    assert m is not None
    numbers = [int(n) for n in re.findall(r"\d+", m.group(1))]
    assert list(c.W8_IDS) == [f"FRZ-FRZ-{n:02d}" for n in numbers]


# --------------------------------------------------------------------------------------
# Counters over small fixture documents
# --------------------------------------------------------------------------------------


def _write_docs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, statuses: dict[str, str]) -> None:
    checklist = tmp_path / "checklist.md"
    checklist.write_text(
        "".join(f"| {f} | fam | req | own | {s} | evidence |\n" for f, s in statuses.items()), encoding="utf-8"
    )
    matrix = tmp_path / "matrix.md"
    header = f"**Rows:** {len(statuses)} | **Families:** {len({f.split('-')[1] for f in statuses})}\n"
    matrix.write_text(header + "".join(f"| {f} | {s} |{' x |' * 10}\n" for f, s in statuses.items()), encoding="utf-8")
    monkeypatch.setattr(v, "_CHECKLIST", checklist)
    monkeypatch.setattr(v, "_MATRIX", matrix)


def _statuses(**groups: str) -> dict[str, str]:
    x1 = {fid: groups.get("x1", "OPEN") for fid in c.X1_IDS}
    w8 = {fid: groups.get("w8", "OPEN") for fid in c.W8_IDS}
    return {_PASSING: groups.get("other", "PASS"), **x1, c.X3_IDS[0]: groups.get("x3", _NA), **w8}


def _report(expect: c.Expectation | None) -> c.CounterReport:
    return c.build_report(expect, expected_rows=len(_FIXTURE_IDS), expected_families=_FIXTURE_FAMILIES)


def test_counts_and_report_without_expectation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_docs(tmp_path, monkeypatch, _statuses(other="BLOCKED", x3="OPEN"))
    report = _report(None)
    assert c.exit_code(report) == 0
    assert report.malformed == [] and report.violations == []
    assert report.total_rows == len(_FIXTURE_IDS)
    assert report.status_counts == {"BLOCKED": 1, _NA: 0, "OPEN": len(_FIXTURE_IDS) - 1, "PASS": 0}
    assert report.family_status_counts["PLG"] == {"OPEN": 1}
    assert report.outside_allowed["entry"].blocked == [_PASSING]
    assert report.outside_allowed["entry"].open == list(c.X3_IDS)
    assert report.outside_allowed["closed"].open == sorted([*c.X3_IDS, *c.W8_IDS])


@pytest.mark.parametrize(
    ("expect", "statuses", "code"),
    [
        (c.Expectation.ENTRY, _statuses(), 0),
        (c.Expectation.ENTRY, _statuses(x1="BLOCKED", w8="BLOCKED"), 0),
        (c.Expectation.ENTRY, _statuses(other="OPEN"), 1),
        (c.Expectation.ENTRY, _statuses(other="BLOCKED"), 1),
        (c.Expectation.ENTRY, _statuses(x3="PASS"), 1),
        (c.Expectation.CLOSED, _statuses(), 1),
        (c.Expectation.CLOSED, _statuses(w8="PASS"), 0),
        (c.Expectation.CLOSED, _statuses(w8="PASS", x3="OPEN"), 1),
    ],
)
def test_expectations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expect: c.Expectation, statuses: dict[str, str], code: int
) -> None:
    _write_docs(tmp_path, monkeypatch, statuses)
    assert c.exit_code(_report(expect)) == code


@pytest.mark.parametrize("defect", ["unknown_status", "missing_row"])
def test_malformed_documents_exit_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    statuses = _statuses()
    if defect == "unknown_status":
        statuses[_PASSING] = "PARTIAL"
    else:
        del statuses[c.W8_IDS[0]]
    _write_docs(tmp_path, monkeypatch, statuses)
    assert c.exit_code(_report(None)) == 2


def test_real_documents_structural_totals(capsys: pytest.CaptureFixture[str]) -> None:
    assert c.main([]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["total_rows"], out["family_count"]) == (225, 26)
    assert out["malformed"] == []


# --------------------------------------------------------------------------------------
# Ladder check
# --------------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false")
    return subprocess.run(
        ["git", *identity, *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def ladder_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """(repo, SHA on the head branch, SHA on a side branch)."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "switch", "-q", "-c", "side")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "side")
    side = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "switch", "-q", "main")
    return tmp_path, base, side


def _ladder_text(*rows: tuple[str, str]) -> str:
    return "| Field | SHA / value | Status |\n| --- | --- | --- |\n" + "".join(f"| {n} | {s} | x |\n" for n, s in rows)


def test_ladder_rows_ancestry_and_identity_command(ladder_repo: tuple[Path, str, str]) -> None:
    repo, base, side = ladder_repo
    text = _ladder_text(("M3", base), ("G2", f"`{side}`"), ("R", "TBD"), ("FCS", "f" * 40))
    report = ladder.build_report(text, repo=repo)
    found = {row.name: row.ancestry for row in report.rows}
    assert found == {
        "M3": ladder.Ancestry.ANCESTOR,
        "G2": ladder.Ancestry.NOT_ANCESTOR,
        "R": ladder.Ancestry.NO_SHA,
        "FCS": ladder.Ancestry.UNVERIFIABLE,
    }
    assert report.n1_present == ["G2", "FCS", "M3"]
    assert "R" in report.n1_missing and report.violations == []
    command = report.rows[1].identity_command
    assert command is not None and f"--mode identity --test-execution-sha {base}" in command
    assert command.endswith(f"--replay-head-sha {side}")


@pytest.mark.parametrize(
    ("require", "violated"),
    [(("M3",), True), (("AUDIT_EXECUTION_SHA",), False), (("G2",), True), (("R",), True), (("G2", "R"), True)],
)
def test_ladder_require(ladder_repo: tuple[Path, str, str], require: tuple[str, ...], violated: bool) -> None:
    repo, base, side = ladder_repo
    text = _ladder_text(("M3", base), ("G2", side), ("AUDIT_EXECUTION_SHA", base))
    report = ladder.build_report(text, repo=repo, require=require)
    # M3 alone is violated because FREEZE_CERTIFICATION_SHA and TEST_EXECUTION_SHA are not recorded with it.
    assert bool(report.violations) is violated


@pytest.mark.parametrize(
    ("text", "require"),
    [
        ("no table", ()),
        (_ladder_text(("G2", "a" * 40), ("G2", "b" * 40)), ()),
        (_ladder_text(("G2", "a" * 40)), ("G3",)),
    ],
)
def test_ladder_malformed_input_is_rejected(tmp_path: Path, text: str, require: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        ladder.build_report(text, repo=tmp_path, require=require)
