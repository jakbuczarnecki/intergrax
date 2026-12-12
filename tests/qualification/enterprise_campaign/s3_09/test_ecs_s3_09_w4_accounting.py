"""ECS-S3-09: the W4 accounting record accounts every R13 finding exactly once."""

import collections
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
EVIDENCE = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-09"

_spec = importlib.util.spec_from_file_location("ecs_s3_09_build", EVIDENCE / "build_w4_accounting.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)


def committed_rows():
    text = (EVIDENCE / "W4_ACCOUNTING.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def accounting_errors(finding_ids, expected):
    counts = collections.Counter(finding_ids)
    return {
        "missing": sorted(expected - set(counts)),
        "duplicate": sorted(f for f, n in counts.items() if n > 1),
        "extra": sorted(set(counts) - expected),
    }


def expected_findings():
    return {r["finding_id"] for r in build.jsonl(build.ACCOUNTING)}


NO_ERRORS = {"missing": [], "duplicate": [], "extra": []}


def test_every_r13_finding_is_accounted_exactly_once():
    expected = expected_findings()
    assert accounting_errors([r["finding_id"] for r in committed_rows()], expected) == NO_ERRORS
    assert len(expected) == 186
    # Second, independent source: the specification routing and the master matrix.
    assert set(build.r13_routes()) == expected
    assert expected <= {r["original_id"] for r in build.jsonl(build.MATRIX)}


@pytest.mark.parametrize(
    ("seed", "key"),
    [
        (lambda ids: ids[1:], "missing"),
        (lambda ids: [*ids, ids[0]], "duplicate"),
        (lambda ids: [*ids, "EQOA-A9-999"], "extra"),
    ],
)
def test_a_missing_duplicate_or_extra_finding_is_reported(seed, key):
    ids = [r["finding_id"] for r in committed_rows()]
    assert accounting_errors(seed(ids), expected_findings())[key]


def test_committed_record_matches_the_committed_dispositions():
    rows = build.build_rows()
    summary = build.summarize(rows)
    assert committed_rows() == rows
    assert json.loads((EVIDENCE / "W4_ACCOUNTING_SUMMARY.json").read_text(encoding="utf-8")) == summary
    assert (EVIDENCE / "W4_ACCOUNTING_RECORD.md").read_text(encoding="utf-8") == build.render(rows, summary)


def test_w4_and_s5_split_and_earlier_dispositions():
    rows = committed_rows()
    w4 = [r for r in rows if r["owning_task"] in build.W4_TASKS]
    assert (len(w4), len(rows) - len(w4)) == (174, 12)
    earlier = [r for r in rows if r["accounting_status"].startswith("ALREADY_CORRECTED_")]
    assert len(earlier) == 34
    # Rows corrected by W4_CLOSURE_CORRECTIONS.jsonl keep the superseded state; all others are unchanged.
    assert {r["disposition"] for r in earlier if not r.get("closure_correction")} == {"DELIVERED_EARLIER"}
    assert {r["superseded"]["disposition"] for r in earlier if r.get("closure_correction")} == {"DELIVERED_EARLIER"}


def test_no_blocks_impact_is_removed():
    original = {r["finding_id"] for r in build.jsonl(build.FINDINGS) if r["arch_freeze_impact"] == "BLOCKS"}
    recorded = {r["finding_id"] for r in committed_rows() if r["arch_freeze_impact"] == "BLOCKS_ARCH_FREEZE"}
    assert original & expected_findings() == recorded


def test_a_row_without_disposition_or_pending_carries_a_blocker_with_owner():
    for row in committed_rows():
        if row["disposition"] in (None, "BLOCKED", "EXACT_BLOCKER"):
            assert row["blocker"]["text"] and row["blocker"]["owner"], row["finding_id"]


def test_every_decided_consequence_names_an_existing_spec_task():
    rows = {r["finding_id"]: r for r in committed_rows()}
    spec = build.read(build.SPEC)
    assert build.summarize(list(rows.values()))["decided_consequences_without_named_ecs_task"] == []
    assert set(build.CONSEQUENCE_ROUTES) <= set(rows)
    for finding, route in build.CONSEQUENCE_ROUTES.items():
        assert rows[finding]["disposition"] == "SETTLING_OWNER_DECISION", finding
        assert rows[finding]["consequence_route"]["state"] == route["state"], finding
        assert route["task"] in spec, finding
        if route["state"] == "EXECUTED":
            assert route["evidence"], finding
        if route["state"] == "EXACT_BLOCKER":
            assert rows[finding]["blocker"]["owner"], finding
            assert "Unblocks:" in rows[finding]["blocker"]["text"], finding
