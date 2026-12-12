"""ECS-S3-09: the W4 accounting record accounts every R13 finding exactly once."""

import collections
import importlib.util
import json
import subprocess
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
            assert "Unblock route:" in rows[finding]["blocker"]["text"], finding


def blocker_rows():
    return [
        r
        for r in committed_rows()
        if r["disposition"] in build.NOT_A_DISPOSITION
        or (r["consequence_route"] and r["consequence_route"]["state"] == "EXACT_BLOCKER")
    ]


def test_every_blocker_names_revision_evidence_one_owner_and_a_real_consumer():
    rows = blocker_rows()
    assert len(rows) == 36
    for row in rows:
        finding, check, blocker = row["finding_id"], row["blocker_check"], row["blocker"]
        assert check["revision_checked"] in blocker["text"], finding
        assert check["evidence_file"] in blocker["text"], finding
        assert (ROOT / check["evidence_file"]).exists(), finding
        assert blocker["owner"] == check["owner"], finding
        assert "ECS-S3-09" != check["consumer"] and check["consumer"] in build.CONSUMERS, finding
        build.validate_check(finding, check)


HEAD_SHA = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def good_check():
    return {
        "revision_checked": HEAD_SHA,
        "input_class": "RESERVED_DECISION",
        "label": "D-2",
        "required_input": "x",
        "owner": "Operator",
        "consulted": [],
        "unblock_route": "y",
        "evidence_file": "AGENTS.md",
        "consumer": "ECS-S7-07",
        "doable_work_check": "no",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"revision_checked": "9c16dd"},
        {"evidence_file": "docs/no_such_file.md"},
        {"owner": "Operator / ARCH-FREEZE"},
        {"owner": "Operator with the EBH-7 owner"},
        {"owner": "Operator or the EBH-7 owner"},
        {"owner": "Operator/EBH-7 owner"},
        {"owner": "Operator + EBH-7 owner"},
        {"evidence_file": "docs"},
        {"revision_checked": "0" * 40},
        {"required_input": "The freeze SHA", "consumer": "ECS-S3-14"},
        {"consumer": "ECS-S3-09"},
        {"unblock_route": ""},
    ],
)
def test_a_blocker_check_missing_a_required_part_is_rejected(change):
    build.validate_check("EQOA-X", good_check())
    with pytest.raises(ValueError):
        build.validate_check("EQOA-X", {**good_check(), **change})


def test_every_row_without_an_independent_verdict_is_on_the_verification_worklist():
    record = (ROOT / build.CAMPAIGN / "ECS-S3-09" / "W4_ACCOUNTING_RECORD.md").read_text(encoding="utf-8")
    worklist = record.split("## Verification worklist", 1)[1].split("## Consequence routing", 1)[0]
    open_rows = [r["finding_id"] for r in committed_rows() if r["independent_verdict"] is None]
    assert open_rows
    assert all(f"| {finding} |" in worklist for finding in open_rows)


def test_verdict_7_is_ingested_for_the_rows_it_judged_and_only_those():
    rows = {r["finding_id"]: r for r in committed_rows()}
    judged = build.verdicts_v7(build.S3_09_V7)
    assert len(judged) == 13
    for finding, verdict in judged.items():
        row = rows[finding]
        assert verdict == "CONFIRMED", finding
        assert row["independent_verdict"] == {"verdict": verdict, "source": build.S3_09_V7}, finding
        assert "verification_state" not in row, finding
    pending = {f for f, r in rows.items() if r.get("verification_state") == "PENDING_REVERIFICATION"}
    assert pending == {"EQOA-A7-033"}
    assert pending.isdisjoint(judged)
    assert pending == {
        r["finding_id"]
        for r in rows.values()
        if r["independent_verdict"] is None and r["owning_task"] in build.W4_TASKS
    }


def test_an_unreadable_verdict_7_row_is_rejected(tmp_path, monkeypatch):
    text = (
        (ROOT / build.S3_09_V7)
        .read_text(encoding="utf-8")
        .replace("| A2-033 | ACCEPT as exact blocker |", "| A2-033 | MAYBE |")
    )
    fake = tmp_path / "verdict.md"
    fake.write_text(text, encoding="utf-8")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "S3_09_V7", "verdict.md")
    with pytest.raises(ValueError):
        build.verdicts_v7("verdict.md")


def test_a7_033_closes_only_with_all_14_entries_mapped_to_confirmed_register_rows():
    rows = {r["finding_id"]: r for r in committed_rows()}
    row = rows["EQOA-A7-033"]
    assert row["disposition"] == "CLOSED_WITH_EVIDENCE" and row["blocker"] is None
    mapping = [
        json.loads(line) for line in (EVIDENCE / "A7_033_OWNER_MAPPING.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    qual = ROOT / "docs/project/maintainers/qualification"
    entries = [
        json.loads(line)
        for line in (qual / "enterprise_quality_oversight/campaign_a/A7/entries.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    ownerless = {e["uid"] for e in entries if e["owner"] == "OWNER_MISSING"}
    assert len(mapping) == 14 and {m["a7_uid"] for m in mapping} == ownerless
    register = {
        r["reg_id"]: r
        for r in (
            json.loads(line)
            for line in (qual / "enterprise_debt_register/register.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    confirmed = {
        r["reg_id"]: r
        for r in (
            json.loads(line)
            for line in (qual / "enterprise_campaign/ECS-S3-12/owner_confirmation.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
    }
    assert len({m["reg_id"] for m in mapping}) == 14
    for m in mapping:
        reg = register[m["reg_id"]]
        assert reg["origin"]["id"] == m["a7_uid"] and reg["owner_status"] == "CONFIRMED", m["reg_id"]
        assert confirmed[m["reg_id"]]["state"] == "CONFIRMED" and confirmed[m["reg_id"]]["owner"] == reg["owner_ref"], (
            m["reg_id"]
        )
    assert row["independent_verdict"] is None


def test_a7_034_names_every_unrated_register_row():
    register = (ROOT / "docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl").read_text(
        encoding="utf-8"
    )
    unrated = [r["reg_id"] for r in map(json.loads, register.splitlines()) if r["severity"] == "UNRATED"]
    text = {r["finding_id"]: r for r in committed_rows()}["EQOA-A7-034"]["blocker"]["text"]
    assert unrated and all(reg_id in text for reg_id in unrated)
    assert f"{len(unrated)} register rows" in text


def test_the_record_has_no_dangling_sentence():
    record = (EVIDENCE / "W4_ACCOUNTING_RECORD.md").read_text(encoding="utf-8")
    assert "includes 0 rows" not in record
    assert "so they are not closed under spec 1.8: ." not in record
