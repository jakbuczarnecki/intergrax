# © Artur Czarnecki. All rights reserved.

"""ECS-S2-03: re-pin window inventory - clean at head, and fails on seeded violations."""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path

import pytest
from tests.qualification.roadmap_replay_x._replay_constants import (
    REPLAY_X_LAST_REPLAYED_HEAD_SHA,
    REPLAY_X_REPIN_BASE_SHA,
)
from tests.qualification.roadmap_replay_x._replay_repin_window import (
    load_window_record,
    replay_repin_window_violations,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_repin_window_inventory_clean_at_head() -> None:
    assert replay_repin_window_violations(load_window_record()) == ()


def test_repin_window_bases_are_ancestors_of_head_in_order() -> None:
    for sha in (REPLAY_X_LAST_REPLAYED_HEAD_SHA, REPLAY_X_REPIN_BASE_SHA):
        subprocess.check_call(["git", "merge-base", "--is-ancestor", sha, "HEAD"], cwd=_REPO_ROOT)
    subprocess.check_call(
        ["git", "merge-base", "--is-ancestor", REPLAY_X_LAST_REPLAYED_HEAD_SHA, REPLAY_X_REPIN_BASE_SHA],
        cwd=_REPO_ROOT,
    )


def test_repin_window_records_no_replay_pass() -> None:
    record = load_window_record()
    assert record["replay_status"] == "INDEPENDENT_REPLAY_NOT_RUN"
    assert record["pass_claimed"] is False


def test_negative_control_dropped_path_is_reported() -> None:
    record = copy.deepcopy(load_window_record())
    dropped = record["paths"].pop(0)["path"]
    record["counts"]["paths"] = len(record["paths"])
    assert f"window_path_missing:{dropped}" in replay_repin_window_violations(record)


def test_negative_control_invented_path_is_reported() -> None:
    record = copy.deepcopy(load_window_record())
    extra = copy.deepcopy(record["paths"][0])
    extra["path"] = "intergrax/not_a_real_module_seed.py"
    record["paths"].append(extra)
    record["counts"]["paths"] = len(record["paths"])
    assert "window_path_not_in_delta:intergrax/not_a_real_module_seed.py" in replay_repin_window_violations(record)


def test_negative_control_origin_commit_outside_window_is_reported() -> None:
    record = copy.deepcopy(load_window_record())
    record["paths"][0]["first_commit"] = "0" * 40
    path = record["paths"][0]["path"]
    assert f"window_origin_commit_outside_window:{path}:first_commit" in replay_repin_window_violations(record)


@pytest.mark.parametrize(
    ("field", "value"),
    [("pass_claimed", True), ("replay_status", "PASS"), ("repin_base", "1" * 40), ("last_replayed_head", "2" * 40)],
)
def test_negative_control_replay_claim_or_base_tamper_is_reported(field: str, value: object) -> None:
    record = copy.deepcopy(load_window_record())
    record[field] = value
    assert replay_repin_window_violations(record) != ()
