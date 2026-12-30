"""The ``w7_final_m3`` profile of the regression gate: its shards cover the file list exactly once."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github/workflows/unit-tests.yml"
FILE_LIST = ROOT / "tests/qualification/_lists/w7_final_m3_files.txt"


def test_the_six_shards_are_disjoint_and_cover_every_listed_file_exactly_once() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    shards = jobs["w7-final-m3-qualification"]["strategy"]["matrix"]["include"]
    files = FILE_LIST.read_text(encoding="utf-8").splitlines()

    selected = {
        shard["shard"]: [f for f in files if re.search(shard["select"], f) and not re.search(shard["omit"], f)]
        for shard in shards
    }
    covered = Counter(f for chosen in selected.values() for f in chosen)

    assert len(selected) == 6 and all(selected.values())
    assert len(set(files)) == len(files)
    assert covered == Counter(files)
