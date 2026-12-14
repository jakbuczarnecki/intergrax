"""EQOA-A5-006 (OPD-11): the per-stage gate-file list names only tracked files and says so where it knows nothing."""

import copy
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LIST = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-09/A5_006_STAGE_GATE_FILES.jsonl"
ROADMAP = ROOT / "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"
A5_INPUT = ROOT / "docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/A5/input_A5-1.jsonl"


def _rows():
    return [json.loads(x) for x in LIST.read_text(encoding="utf-8").splitlines() if x]


def _tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return set(out.split("\n"))


def test_the_list_covers_the_23_stages_once():
    stages = [r["stage"] for r in _rows()]
    assert len(stages) == 23 and len(set(stages)) == 23
    for stage in stages:
        assert stage in A5_INPUT.read_text(encoding="utf-8"), stage


def test_every_listed_path_is_tracked_and_has_a_basis():
    tracked = _tracked()
    for row in _rows():
        for key in ("gate_files", "enforcement_files"):
            value = row[key]
            if value == "NOT_ESTABLISHED":
                assert row["not_established_reason"][key], (row["stage"], key)
                continue
            for item in value:
                path = item["path"]
                assert path in tracked or any(t.startswith(path) for t in tracked if path.endswith("/")), (
                    row["stage"],
                    path,
                )
                assert item["basis"], (row["stage"], path)


def test_the_fields_are_marked_as_added_and_no_verdict_is_carried():
    for row in _rows():
        assert row["added"]["added_on"] == "2026-12-14" and "OPD-11" in row["added"]["added_under"]
        assert not {"verdict", "status", "date"} & set(row)


def _roadmap_sections():
    lines = ROADMAP.read_text(encoding="utf-8").split("\n")
    start = {p: next(i for i, x in enumerate(lines) if x.startswith(p)) for p in ("## 3.", "## 4.", "## 5.", "## 6.")}
    return {"3": lines[start["## 3."] : start["## 4."]], "5": lines[start["## 5."] : start["## 6."]]}


def _row_problems(rows):
    """Closure rows named by the list that are not a first-column id of their section, or lack the listed SHA."""
    sections = _roadmap_sections()
    problems = []
    for row in rows:
        assert row["closure_rows"]["rows"], row["stage"]
        for ref in row["closure_rows"]["rows"]:
            candidates = [
                x for x in sections[ref["section"]] if x.startswith("|") and x.split("|")[1].strip() == ref["row_id"]
            ]
            if not candidates:
                problems.append((row["stage"], ref["row_id"], "no such row id"))
                continue
            for sha in ref["closure_shas"]:
                if not any(sha in x for x in candidates):
                    problems.append((row["stage"], ref["row_id"], sha))
            for x in candidates[:1]:
                found = set(re.findall(r"\b[0-9a-f]{40}\b", x))
                if not ref["closure_shas"] and found and len(candidates) == 1:
                    problems.append((row["stage"], ref["row_id"], "SHA in the row but not listed"))
    return problems


def test_every_listed_closure_row_exists_in_its_section_and_holds_the_listed_sha():
    assert _row_problems(_rows()) == []


def test_every_stage_has_a_closure_row_with_a_sha_somewhere():
    for row in _rows():
        assert any(ref["closure_shas"] for ref in row["closure_rows"]["rows"]), row["stage"]


def test_the_row_check_fails_for_an_altered_row_id():
    rows = copy.deepcopy(_rows())
    rows[0]["closure_rows"]["rows"][0]["row_id"] = "EBH-2E-ALTERED"
    assert _row_problems(rows)


def test_the_row_check_fails_for_an_altered_sha():
    rows = copy.deepcopy(_rows())
    ref = next(r for r in rows[0]["closure_rows"]["rows"] if r["closure_shas"])
    ref["closure_shas"] = ["0" * 40]
    assert _row_problems(rows)


def test_a_directory_entry_is_marked_and_ends_with_a_slash():
    for row in _rows():
        for key in ("gate_files", "enforcement_files"):
            if row[key] != "NOT_ESTABLISHED":
                for item in row[key]:
                    assert (item["kind"] == "directory") == item["path"].endswith("/"), item
