"""EQOA-A5-006 (OPD-11): the per-stage gate-file list names only tracked files and says so where it knows nothing."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LIST = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-09/A5_006_STAGE_GATE_FILES.jsonl"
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
