"""EC-18 completeness checker: clean data passes; every missing, duplicate or unbacked record is reported."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from scripts.qualification import ec_requirement_completeness as ec

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write(root: Path, rel: str, content: object) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")


def _jsonl(*rows: dict) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def _replace(root: Path, rel: str, old: str, new: str) -> None:
    text = (root / rel).read_text(encoding="utf-8")
    assert old in text
    _write(root, rel, text.replace(old, new))


@pytest.fixture
def campaign(tmp_path: Path) -> Path:
    """A complete two-item campaign."""
    # The real source paths under a pytest temp root exceed the Windows 260 character limit.
    root = Path(f"\\\\?\\{tmp_path.resolve()}") if os.name == "nt" else tmp_path
    _write(
        root,
        ec.ROADMAP,
        "In scope: the 2 source work items, 2 Campaign A findings.\n| EC-18 / R18 | items and C01-C02 |\n",
    )
    _write(
        root,
        ec.TRACE,
        "## WBS coverage\n| EQO-W0-01 | EC-24 | \u2014 |\n| EQO-W0-02 | EC-24 | EQO-W0-01 |\n"
        "## Finding coverage\n| EQOA-A1-001 | LOW |\n| EQOA-A3-004 | LOW |\n"
        "## C01–C25 coverage\n| C01 | NOT_MET | x |\n| C02 | NOT_MET | x |\n",
    )
    _write(root, ec.CRITERIA, "## Criteria\n| C01 | a | b |\n| C02 | a | b |\n")
    _write(root, ec.MATRIX, "# EQO master closure matrix\n| C01 | NOT_MET | |\n| C02 | NOT_MET | |\n")
    _write(
        root,
        ec.WBS,
        {
            "tasks": [
                {"TASK_ID": "EQO-W0-01", "Dependencies": []},
                {"TASK_ID": "EQO-W0-02", "Dependencies": ["EQO-W0-01"]},
            ]
        },
    )
    _write(root, ec.DAG, {"edges": [{"from": "EQO-W0-01", "to": "EQO-W0-02"}]})
    _write(root, f"{ec.ACCOUNTING}/proof.txt", "ok")
    _write(
        root,
        ec.TASK_ACCOUNTING,
        {
            "records": [
                {
                    "task_id": f"EQO-W0-0{n}",
                    "status": "BLOCKED",
                    "exact_blocker": "owner",
                    "evidence_refs": ["proof.txt"],
                }
                for n in (1, 2)
            ]
        },
    )
    _write(root, ec.FINDINGS, _jsonl({"finding_id": "EQOA-A1-001"}, {"finding_id": "EQOA-A3-004"}))
    _write(
        root,
        ec.W4_ACCOUNTING,
        _jsonl({"finding_id": "EQOA-A1-001", "status": "MISSING_OWNER_AUTHORIZATION"}),
    )
    _write(
        root,
        ec.OWNER_DELIVERY,
        _jsonl(
            {
                "finding_id": "EQOA-A1-001",
                "disposition": "OWNER_PATCH_DELIVERED",
                "validation_result": "PASS",
                "tested_sha": "abc",
            }
        ),
    )
    _write(
        root,
        f"{ec.CAMPAIGN_C}/A3-004/CLOSURE.md",
        "**Finding:** EQOA-A3-004\n**Disposition:** `ALREADY_CORRECTED_VERIFIED`\n",
    )
    _write(root, ec.W3_PACKET, {"workstreams": [{"workstream": "WB01", "finding_ids": []}]})
    _write(
        root,
        ec.CRITERIA_ACCOUNTING,
        {"rows": [{"id": f"C0{n}", "status": "NOT_MET", "evidence_ref": "proof.txt"} for n in (1, 2)]},
    )
    return root


def _found(root: Path) -> set[tuple[str, str]]:
    return {(gap.code, gap.item) for gap in ec.check(root).gaps}


def test_complete_campaign_passes(campaign: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = ec.check(campaign)
    assert report.gaps == ()
    assert report.expected == {"work_item": 2, "finding": 2, "criterion": 2}
    assert ec.main(["--root", str(campaign)]) == 0
    assert "PASS" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("rel", "old", "new", "expected"),
    [
        (ec.TRACE, "| EQO-W0-02 | EC-24 | EQO-W0-01 |\n", "", ("TRACE_MISSING", "EQO-W0-02")),
        (ec.TRACE, "| EQOA-A1-001 | LOW |\n", "| EQOA-A1-001 | LOW |\n" * 2, ("TRACE_DUPLICATE", "EQOA-A1-001")),
        (ec.TRACE, "| C02 | NOT_MET | x |\n", "| C02 | MET | x |\n", ("STATUS_CONFLICT", "C02")),
        (ec.TASK_ACCOUNTING, "EQO-W0-02", "EQO-W0-01", ("DISPOSITION_DUPLICATE", "EQO-W0-01")),
        (ec.TASK_ACCOUNTING, "proof.txt", "gone.txt", ("EVIDENCE_UNRESOLVED", "EQO-W0-01")),
        (ec.TASK_ACCOUNTING, '"owner"', "null", ("BLOCKER_NOT_NAMED", "EQO-W0-01")),
        (ec.TASK_ACCOUNTING, '"BLOCKED"', '"ACCEPTED"', ("STATUS_EXCEEDS_EVIDENCE", "EQO-W0-01")),
        (ec.CRITERIA_ACCOUNTING, '"C02"', '"C03"', ("DISPOSITION_MISSING", "C02")),
        (ec.CRITERIA, "| C02 | a | b |\n", "", ("SOURCE_MISSING", "C02")),
        (ec.OWNER_DELIVERY, "OWNER_PATCH_DELIVERED", "PARTIAL_OWNER_PATCH", ("NOT_SETTLED", "EQOA-A1-001")),
        (ec.OWNER_DELIVERY, '"abc"', '""', ("STATUS_EXCEEDS_EVIDENCE", "EQOA-A1-001")),
        (f"{ec.CAMPAIGN_C}/A3-004/CLOSURE.md", "A3-004", "A9-999", ("DISPOSITION_MISSING", "EQOA-A3-004")),
        (ec.ROADMAP, "2 Campaign A findings", "3 Campaign A findings", ("COUNT_MISMATCH", "findings")),
        (ec.DAG, '"EQO-W0-01"', '"EQO-W9-09"', ("DEPENDENCY_UNKNOWN", "EQO-W9-09")),
        (ec.WBS, '["EQO-W0-01"]', "[]", ("DEPENDENCY_TRACE_MISMATCH", "EQO-W0-02")),
    ],
)
def test_each_defect_is_reported(campaign: Path, rel: str, old: str, new: str, expected: tuple[str, str]) -> None:
    _replace(campaign, rel, old, new)
    assert expected in _found(campaign)
    assert ec.main(["--root", str(campaign)]) == 1


@pytest.mark.parametrize(
    ("rel", "content"),
    [
        (ec.TASK_ACCOUNTING, None),
        (ec.WBS, "{not json"),
        (ec.W4_ACCOUNTING, ""),
        (ec.TRACE, "## WBS coverage\n"),
        (ec.CRITERIA_ACCOUNTING, {"rows": [{"status": "NOT_MET"}]}),
    ],
)
def test_unusable_source_fails_closed(
    campaign: Path, rel: str, content: object, capsys: pytest.CaptureFixture[str]
) -> None:
    if content is None:
        (campaign / rel).unlink()
    else:
        _write(campaign, rel, content)
    assert ec.main(["--root", str(campaign)]) == 2
    captured = capsys.readouterr()
    assert "ERROR" in captured.err
    assert "PASS" not in captured.out


def test_repository_sources_are_readable_and_id_sets_come_from_them() -> None:
    report = ec.check(REPO_ROOT)
    wbs = json.loads((REPO_ROOT / ec.WBS).read_text(encoding="utf-8-sig"))
    findings = (REPO_ROOT / ec.FINDINGS).read_text(encoding="utf-8-sig").splitlines()
    assert report.expected == {
        "work_item": len(wbs["tasks"]),
        "finding": len([line for line in findings if line.strip()]),
        "criterion": 25,
    }
