"""ECS-S3-09: the W4 accounting record accounts every R13 finding exactly once."""

import collections
import hashlib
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
    assert len(rows) == 31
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
        if finding in LATER_ROWS:
            # Changed on 2026-12-26: verdict 7 is history; verdict 10 or 11 judged the changed row.
            assert row["independent_verdict"]["source"] in (build.S3_09_V10, build.S3_09_V11), finding
            assert any(v["source"] == build.S3_09_V7 for v in row["superseded_verdicts"]), finding
            continue
        if finding in build.V9_ROWS:
            # Verdict 9 judged the later text; verdict 7 stays as history.
            assert row["independent_verdict"]["source"] == build.S3_09_V9, finding
            assert any(v["source"] == build.S3_09_V7 for v in row["superseded_verdicts"]), finding
        else:
            assert row["independent_verdict"] == {"verdict": verdict, "source": build.S3_09_V7}, finding
        assert "verification_state" not in row, finding
    pending = {f for f, r in rows.items() if r.get("verification_state") == "PENDING_REVERIFICATION"}
    # A7-033 was pending after verdict 7; verdict 8 judged it (see the verdict 8 tests below).
    # Verdicts 10 and 11 judged every row changed on 2026-12-26, so none is pending.
    assert pending == set()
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
    assert row["independent_verdict"] == {"verdict": "CONFIRMED", "source": build.S3_09_V8}
    assert all(
        json.loads(line)["accountable_person"] in ("", None)
        for line in (ROOT / "docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if json.loads(line)["reg_id"] in {m["reg_id"] for m in mapping}
    )


# Two of the 12 rows the record names as unrated were rated later by the Operator residual ruling record
# (OPERATOR_DELEGATED_RULINGS_2026-12-18_EDER_RESIDUAL.md, PR 2174, applied to the register by PR 2175 / f9a7d0ac4a).
# The exception is by id, with the expected value, and is accepted only with the matching OWNER_RATED log entry.
LATER_RATED = {"EDER-D-0393": "LOW", "EDER-D-0177": "HIGH"}
RESIDUAL_RULING = "Delegated ruling of the Operator residual record"


def _later_rated(rows, log):
    out = []
    by_id = {r["reg_id"]: r for r in rows}
    for reg_id, severity in LATER_RATED.items():
        row = by_id[reg_id]
        if row["severity"] == "UNRATED":
            continue  # still unrated: covered by the strict unrated checks
        assert (row["severity"], row["severity_source"]) == (severity, "OWNER_RATED"), reg_id
        assert log[reg_id]["severity"] == severity and log[reg_id]["justification"].startswith(RESIDUAL_RULING), reg_id
        out.append(reg_id)
    return out


def _rating_log():
    path = ROOT / "docs/project/maintainers/qualification/enterprise_debt_register/severity_rating_log.jsonl"
    return {r["reg_id"]: r for r in map(json.loads, path.read_text("utf-8").splitlines())}


def test_a7_034_names_every_unrated_register_row():
    register = (ROOT / "docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl").read_text(
        encoding="utf-8"
    )
    rows = [json.loads(line) for line in register.splitlines()]
    unrated = [r["reg_id"] for r in rows if r["severity"] == "UNRATED"]
    text = {r["finding_id"]: r for r in committed_rows()}["EQOA-A7-034"]["blocker"]["text"]
    assert unrated and all(reg_id in text for reg_id in unrated)
    # The record names the 37 rows unrated at its revision; the 25 the Operator confirmed as HIGH (OPD-05,
    # OWNER_RATED) are no longer unrated, every other named row must still be.
    rated = {r["reg_id"] for r in rows if r["severity"] == "HIGH" and r["severity_source"] == "OWNER_RATED"}
    named = {r["reg_id"] for r in rows if r["reg_id"] in text}
    later = set(_later_rated(rows, _rating_log()))
    assert named - set(unrated) <= rated | later
    assert "37 register rows" in text or f"{len(unrated)} register rows" in text


def test_the_record_has_no_dangling_sentence():
    record = (EVIDENCE / "W4_ACCOUNTING_RECORD.md").read_text(encoding="utf-8")
    assert "includes 0 rows" not in record
    assert "so they are not closed under spec 1.8: ." not in record


# --- Independent verdict 8 (ECS-S3-09-R8) ---

QUAL = ROOT / "docs/project/maintainers/qualification"


def rows_by_id():
    return {r["finding_id"]: r for r in committed_rows()}


def test_verdict_8_is_ingested_for_exactly_the_rows_it_judged():
    judged = build.verdicts_v8(build.S3_09_V8)
    assert set(judged) == {"EQOA-A7-033", "EQOA-A7-034", "EQOA-A3-001"}
    rows = rows_by_id()
    for finding, verdict in judged.items():
        assert verdict == "CONFIRMED"
        if finding in LATER_ROWS:
            assert rows[finding]["independent_verdict"]["source"] in (build.S3_09_V10, build.S3_09_V11)
            assert any(v["source"] == build.S3_09_V8 for v in rows[finding]["superseded_verdicts"])
            continue
        assert "verification_state" not in rows[finding]
        if finding == "EQOA-A7-034":
            # Verdict 9 judged the later text of A7-034; verdict 8 stays as history (see the verdict 9 tests).
            assert rows[finding]["independent_verdict"]["source"] == build.S3_09_V9
            assert any(v["source"] == build.S3_09_V8 for v in rows[finding]["superseded_verdicts"])
        else:
            assert rows[finding]["independent_verdict"] == {"verdict": verdict, "source": build.S3_09_V8}
    ingested = {f for f, r in rows.items() if (r["independent_verdict"] or {}).get("source") == build.S3_09_V8}
    assert ingested == set(judged) - {"EQOA-A7-034"} - set(LATER_ROWS)


def test_a_confirmed_blocker_stays_an_exact_blocker_and_is_not_a_disposition():
    rows = rows_by_id()
    for finding in ("EQOA-A7-034", "EQOA-A3-001"):
        row = rows[finding]
        assert row["disposition"] in build.NOT_A_DISPOSITION and row["blocker"], finding
        # A7-034 is judged by verdict 9 (CONFIRMED). A3-001 changed on 2026-12-26: its verdict 8 qualifier is history.
        if finding in LATER_ROWS:
            assert "verdict_qualifier" not in row
            (old,) = [v for v in row["superseded_verdicts"] if v["source"] == build.S3_09_V8]
            qualifier, expected = old["qualifier"], "ACCEPT as exact blocker"
        else:
            qualifier, expected = row["verdict_qualifier"], "CONFIRMED"
        assert qualifier["text"] == expected and qualifier["counts_as_disposition"] is False
    summary = json.loads((EVIDENCE / "W4_ACCOUNTING_SUMMARY.json").read_text(encoding="utf-8"))
    assert (summary["w4_with_spec_1_8_disposition"], summary["w4_exact_blockers"], summary["w4_routed"]) == (
        153,
        21,
        174,
    )
    assert summary["w4_acceptance_all_rows_with_disposition"] == "NOT_MET"


def test_a7_033_keeps_its_conditions_and_its_acceptance_level_visible():
    qualifier = rows_by_id()["EQOA-A7-033"]["verdict_qualifier"]
    assert qualifier["text"] == "ACCEPT with conditions"
    assert len(qualifier["conditions"]) == 4
    assert "accountable_person" in qualifier["conditions"][0] and "OD-EQO-09=A" in qualifier["conditions"][1]
    assert "OD-EQO-09=A" in qualifier["acceptance_level"] and "empty by design" in qualifier["acceptance_level"]


def test_the_superseded_verdicts_stay_as_history_and_the_text_edit_is_recorded_not_verified():
    for finding in ("EQOA-A7-034", "EQOA-A3-001"):
        row = rows_by_id()[finding]
        old = row["superseded_verdicts"][0]
        assert old["source"] == build.S3_09_AUD and "not covering the current text" in old["covers"]
        if finding in LATER_ROWS:
            (judged,) = [v for v in row["superseded_verdicts"] if v["source"] == build.S3_09_V8]
            edit = judged["blocker_text_edit"]
        else:
            edit = row["blocker_text_edit_after_verdict"]
        assert edit["implements_finding"] == {"EQOA-A7-034": "V8-2", "EQOA-A3-001": "V8-5"}[finding]
        assert len(edit["verdict_8_reviewed_blocker_text_sha256"]) == 64
        if finding == "EQOA-A7-034":
            assert edit["independent_verification"].startswith("verdict 9 judged")
        else:
            assert edit["independent_verification"].startswith("none")


def test_a7_034_states_the_25_proposed_and_12_stale_rows_from_the_rating_log():
    log = {
        r["reg_id"]: r
        for r in map(
            json.loads, (QUAL / "enterprise_debt_register/severity_rating_log.jsonl").read_text("utf-8").splitlines()
        )
    }
    register = map(json.loads, (QUAL / "enterprise_debt_register/register.jsonl").read_text("utf-8").splitlines())
    rows = list(register)
    unrated = [r["reg_id"] for r in rows if r["severity"] == "UNRATED"]
    later = _later_rated(rows, log)
    confirmed = [r["reg_id"] for r in rows if r["severity"] == "HIGH" and r["severity_source"] == "OWNER_RATED"]
    # The 25 proposed rows are either still unrated or confirmed HIGH by the Operator (OPD-05, OWNER_RATED).
    proposed = [
        i
        for i in unrated + confirmed
        if i in log and log[i]["justification"].startswith("Proposed HIGH, awaiting Operator confirmation")
    ]
    stale = [i for i in unrated + later if i not in proposed]
    assert (len(proposed), len(stale)) == (25, 12)
    text = rows_by_id()["EQOA-A7-034"]["blocker"]["text"]
    head, tail = text.split("(b) ", 1)
    assert "of 25 rows" in head and "of the 12 rows" in tail
    assert all(i in head for i in proposed) and not any(i in head for i in stale)
    assert all(i in tail for i in stale) and not any(i in tail for i in proposed)
    assert "No severity is written" in text


# The eight checklist rows whose status cell was off-vocabulary (SCOPED) when EQOA-A3-001 was written.
_A3_001_OFF_VOCABULARY_FRZ_IDS = (
    "FRZ-EVOL-01",
    "FRZ-EVOL-06",
    "FRZ-EVOL-07",
    "FRZ-EVOL-08",
    "FRZ-EVOL-09",
    "FRZ-EVOL-10",
    "FRZ-FRZ-11",
    "FRZ-AUD-10",
)


def test_a3_001_names_all_eight_off_vocabulary_status_cells_of_the_matrix():
    lines = (QUAL / "PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md").read_text(encoding="utf-8").splitlines()
    status_by_id = {
        c[0]: c[4]
        for c in ([x.strip() for x in line.strip("| \n").split("|")] for line in lines if line.startswith("| FRZ-"))
    }
    expected = set(_A3_001_OFF_VOCABULARY_FRZ_IDS)
    assert len(expected) == 8
    missing = expected - set(status_by_id)
    assert not missing, f"checklist rows missing: {sorted(missing)}"
    scoped = {i for i, status in status_by_id.items() if "SCOPED" in status}
    # No ninth SCOPED row may appear unnoticed.
    assert scoped <= expected, f"unexpected SCOPED rows: {sorted(scoped - expected)}"
    # A row relabelled after a re-audit must be a clean PASS, not PARTIAL or COMPENSATING.
    for frz_id in sorted(expected - scoped):
        status = status_by_id[frz_id]
        assert status.startswith("PASS"), f"{frz_id} left SCOPED without a PASS status: {status!r}"
        assert "PARTIAL" not in status and "COMPENSATING" not in status, f"{frz_id}: {status!r}"
    text = rows_by_id()["EQOA-A3-001"]["blocker"]["text"]
    assert all(frz_id in text for frz_id in _A3_001_OFF_VOCABULARY_FRZ_IDS)
    assert "and others" not in text


def test_conditions_hidden_by_confirmed_are_visible_on_their_rows():
    rows = rows_by_id()
    assert 'still says "owner to confirm"' in rows["EQOA-A8-008"]["verdict_condition"]["text"]
    assert "pruning of package lists not verified" in rows["EQOA-A8-005"]["verdict_condition"]["text"]
    # A3-017 is judged again by verdict 9; the verdict 7 condition stays on the superseded verdict.
    (old,) = [v for v in rows["EQOA-A3-017"]["superseded_verdicts"] if v["source"] == build.S3_09_V7]
    assert "HRN-04" in old["condition"]["text"]
    assert "HRN-07 has no node" in old["condition"]["text"]


def test_the_earlier_dispositions_are_counted_literally():
    summary = json.loads((EVIDENCE / "W4_ACCOUNTING_SUMMARY.json").read_text(encoding="utf-8"))
    assert summary["earlier_dispositions"] == 34
    assert summary["earlier_dispositions_untouched"] == 27
    assert len(summary["earlier_dispositions_unchanged_with_evidence_only_correction"]) == 2
    assert len(summary["earlier_dispositions_superseded"]) == 5
    assert summary["earlier_dispositions_literally_unchanged"] == "NOT_MET"
    assert "## Item acceptance, read literally" in (EVIDENCE / "W4_ACCOUNTING_RECORD.md").read_text(encoding="utf-8")


def _fake_verdict_8(tmp_path, monkeypatch, old, new):
    fake = tmp_path / "verdict.md"
    fake.write_text((ROOT / build.S3_09_V8).read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    return "verdict.md"


def test_an_unreadable_verdict_8_row_is_rejected(tmp_path, monkeypatch):
    path = _fake_verdict_8(tmp_path, monkeypatch, "| A7-034 | ACCEPT as exact blocker |", "| A7-034 | MAYBE |")
    with pytest.raises(ValueError):
        build.verdicts_v8(path)


def test_an_accept_with_conditions_row_without_conditions_is_rejected(tmp_path, monkeypatch):
    path = _fake_verdict_8(tmp_path, monkeypatch, "Conditions: (1)", "Remarks: (1)")
    cells = build.per_row_cells(path, build.V8_SECTION)["EQOA-A7-033"]
    with pytest.raises(ValueError):
        build.v8_conditions(cells[2])


def test_an_accepted_blocker_cannot_be_ingested_onto_a_disposition_row():
    row = {"finding_id": "EQOA-A7-034", "disposition": "CLOSED_WITH_EVIDENCE", "independent_verdict": None}
    cells = build.per_row_cells(build.S3_09_V8, build.V8_SECTION)["EQOA-A7-034"]
    with pytest.raises(ValueError):
        build.apply_v8(row, {"verdict": "CONFIRMED", "source": build.S3_09_V8}, cells)


# Rows changed by the Operator decisions of 2026-12-26 (second application layer).
LATER_ROWS = {
    "EQOA-A1-011": "OPD-112",
    "EQOA-A2-015": "OPD-119",
    "EQOA-A2-029": "OPD-120",
    "EQOA-A2-033": "OPD-126",
    "EQOA-A2-044": "OPD-113",
    "EQOA-A2-046": "OPD-114",
    "EQOA-A3-001": "OPD-123",
    "EQOA-A7-027": "OPD-126",
}


# --- Operator decisions of 2026-12-14 (OPD-03, -04, -05, -06, -11) ---

OPD_ROWS = {
    "OPD-03": ("EQOA-A1-011", "EQOA-A2-044", "EQOA-A2-046", "EQOA-A3-017"),
    "OPD-04": ("EQOA-A4-011", "EQOA-A7-008", "EQOA-A7-010", "EQOA-A7-014", "EQOA-A7-015", "EQOA-A7-018", "EQOA-A7-023"),
    "OPD-05": ("EQOA-A7-034",),
    "OPD-06": ("EQOA-A2-015", "EQOA-A2-029"),
    "OPD-11": ("EQOA-A5-006", "EQOA-A8-014"),
}


def test_an_operator_decision_is_applied_to_the_rows_it_names_and_to_no_other():
    applied = {f: r["opd_application"]["opd_id"] for f, r in rows_by_id().items() if r.get("opd_application")}
    assert applied == {f: opd for opd, findings in OPD_ROWS.items() for f in findings}
    # Not covered by the order (OPERATOR_DECISIONS section 3): untouched.
    for finding in (
        "EQOA-A2-033",
        "EQOA-A2-036",
        "EQOA-A3-001",
        "EQOA-A7-017",
        "EQOA-A7-020",
        "EQOA-A7-027",
        "EQOA-A6-001",
    ):
        assert "opd_application" not in rows_by_id()[finding], finding


def test_an_accepted_limitation_names_its_owner_and_reopening_condition_and_the_others_stay_blocked():
    rows = rows_by_id()
    row = rows["EQOA-A3-017"]
    assert row["disposition"] == "OPERATOR_ACCEPTED_LIMITATION" and row["blocker"] is None
    limitation = row["opd_application"]["limitation"]
    assert limitation["owner"] and limitation["reopening_condition"]
    for finding in ("EQOA-A1-011", "EQOA-A2-044", "EQOA-A2-046"):
        # The state after OPD-03 alone: still a blocker, for want of a named owner. OPD-112..114 came later.
        before = rows[finding]["opd_application_2026_12_26"]["superseded"]
        assert before["disposition"] == "EXACT_BLOCKER", finding
        assert "named owner" in before["blocker"]["text"], finding


def test_an_owner_assignment_by_opd_04_is_not_a_disposition_and_carries_a_closing_criterion():
    for finding in OPD_ROWS["OPD-04"]:
        row = rows_by_id()[finding]
        assert row["disposition"] == "EXACT_BLOCKER", finding
        assert row["blocker"]["owner"] == "ARCH-FREEZE", finding
        assert row["opd_application"]["closing_criterion"] in row["blocker"]["text"], finding


def test_the_audited_rows_stay_blocked_and_the_confirmed_severity_is_not_written():
    rows = rows_by_id()
    for finding in ("EQOA-A2-015", "EQOA-A2-029", "EQOA-A7-034"):
        assert rows[finding]["disposition"] == "BLOCKED", finding
    assert "CONFIRMED as HIGH" in rows["EQOA-A7-034"]["blocker"]["text"]
    assert rows["EQOA-A7-034"]["blocker"]["owner"] == "ARCH-FREEZE"
    assert "F7 stays NOT MET" in rows["EQOA-A2-015"]["blocker"]["text"]
    assert "NOT ESTABLISHED" in rows["EQOA-A2-029"]["blocker"]["text"]


def test_opd_11_keeps_a_blocker_only_for_the_stages_whose_gate_files_are_not_complete():
    rows = rows_by_id()
    for finding in OPD_ROWS["OPD-11"]:
        assert rows[finding]["disposition"] == "SETTLING_OWNER_DECISION", finding
    a5 = rows["EQOA-A5-006"]
    assert a5["consequence_route"]["state"] == "EXACT_BLOCKER" and a5["blocker"]
    # Narrowed to the 10 stages without a complete list; the 13 established stages are not named in the blocker.
    assert "ADR3-IMP-03-R1" in a5["blocker"]["text"] and "EBH-4" not in a5["blocker"]["text"]
    # A8-014 is complete: the document change is made, so the row carries no blocker.
    a8 = rows["EQOA-A8-014"]
    assert a8["consequence_route"]["state"] == "EXECUTED" and a8["blocker"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"decision_quote": "Accept everything."},
        {"opd_id": "OPD-05"},
        {"effect": "CLOSED"},
        {"finding_id": "EQOA-A2-033"},
    ],
)
def test_an_application_that_the_decision_text_does_not_support_is_rejected(change, monkeypatch):
    record = {**build.jsonl(build.S3_09_OPD)[0], **change}
    monkeypatch.setattr(build, "jsonl", lambda path: [record])
    with pytest.raises(ValueError):
        build.opd_records()


# --- Independent verdict 9 (ECS-S3-09-ING) ---

V9_SCOPED = {"EQOA-A3-017", "EQOA-A4-011", "EQOA-A5-006", "EQOA-A7-008", "EQOA-A7-010", "EQOA-A7-014"} | {
    "EQOA-A7-015",
    "EQOA-A7-018",
    "EQOA-A7-023",
    "EQOA-A8-014",
}


def test_verdict_9_is_ingested_for_exactly_the_16_rows_it_judged_and_changes_no_disposition():
    judged = build.per_row_cells_v9(build.S3_09_V9)
    assert tuple(sorted(judged)) == build.V9_ROWS and len(judged) == 16
    rows = rows_by_id()
    ingested = {f for f, r in rows.items() if (r["independent_verdict"] or {}).get("source") == build.S3_09_V9}
    assert ingested == set(judged) - set(LATER_ROWS)
    assert {f for f in judged if judged[f][1] == "CONFIRMED_SCOPED"} == V9_SCOPED
    for finding, cells in judged.items():
        if finding in LATER_ROWS:
            row = rows[finding]
            assert row["independent_verdict"]["source"] in (build.S3_09_V10, build.S3_09_V11)
            assert "before the application of 2026-12-26" in row["opd_application"]["independent_verdict_covers"]
            assert any(v["source"] == build.S3_09_V9 for v in row["superseded_verdicts"])
            assert all("not covering the current text" in v["covers"] for v in row["superseded_verdicts"])
            continue
        assert rows[finding]["independent_verdict"] == {"verdict": cells[1], "source": build.S3_09_V9}
        assert "verification_state" not in rows[finding]
        assert "current text" in rows[finding]["opd_application"]["independent_verdict_covers"]
        assert all("not covering the current text" in v["covers"] for v in rows[finding]["superseded_verdicts"])
    summary = json.loads((EVIDENCE / "W4_ACCOUNTING_SUMMARY.json").read_text(encoding="utf-8"))
    assert (summary["w4_with_spec_1_8_disposition"], summary["w4_exact_blockers"], summary["listed_for_s5"]) == (
        153,
        21,
        12,
    )
    assert summary["w4_acceptance_all_rows_with_disposition"] == "NOT_MET"


def test_the_scope_of_each_scoped_verdict_9_row_stays_visible():
    rows = rows_by_id()
    for finding in V9_SCOPED:
        qualifier = rows[finding]["verdict_qualifier"]
        assert qualifier["source"] == build.S3_09_V9 and qualifier["text"] == "CONFIRMED_SCOPED"
        assert qualifier["scope"]
    assert "relayed" in rows["EQOA-A4-011"]["verdict_qualifier"]["scope"]
    assert "10 of 23" in rows["EQOA-A5-006"]["verdict_qualifier"]["scope"]
    assert "runtime_intelligence" in rows["EQOA-A8-014"]["verdict_qualifier"]["scope"]


def test_the_a2_015_roadmap_line_reference_is_current():
    roadmap_path = ROOT / "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"
    roadmap_lines = roadmap_path.read_text(encoding="utf-8").splitlines()
    line_no = next(
        i for i, line in enumerate(roadmap_lines, start=1) if line.startswith("| ENTERPRISE-FREEZE-CONTROL-01 |")
    )
    text = rows_by_id()["EQOA-A2-015"]["blocker"]["text"]
    assert f"roadmap line {line_no}" in text and "line 2021" not in text
    assert roadmap_lines[line_no - 1].startswith("| ENTERPRISE-FREEZE-CONTROL-01 |")


def test_a_rejected_verdict_9_row_is_not_ingested(tmp_path, monkeypatch):
    fake = tmp_path / "verdict.md"
    text = (ROOT / build.S3_09_V9).read_text(encoding="utf-8")
    fake.write_text(text.replace("| A1-011 | CONFIRMED |", "| A1-011 | REJECTED |"), encoding="utf-8")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="cannot be ingested"):
        build.per_row_cells_v9("verdict.md")


# --- Operator decisions of 2026-12-26 ---


def test_a_decision_of_2026_12_26_is_applied_to_the_rows_it_answers_and_to_no_other():
    rows = rows_by_id()
    applied = {
        f: r["opd_application_2026_12_26"]["opd_id"] for f, r in rows.items() if "opd_application_2026_12_26" in r
    }
    assert applied == LATER_ROWS
    for finding in ("EQOA-A2-036", "EQOA-A7-017", "EQOA-A7-020"):
        # OPD-128..130 are not decided.
        assert "opd_application_2026_12_26" not in rows[finding], finding
    for finding, row in rows.items():
        application = row.get("opd_application_2026_12_26")
        if application:
            assert application["source"] == build.OPD_1226_SOURCE and application["superseded"], finding
            number, source = (11, build.S3_09_V11) if finding in build.V11_ROWS else (10, build.S3_09_V10)
            assert row["independent_verdict"] == {"verdict": "CONFIRMED", "source": source}, finding
            assert "verification_state" not in row, finding
            assert f"(verdict {number})" in application["independent_verdict_covers"], finding


def test_only_the_three_limitations_are_settled_and_the_rest_stay_narrowed_blockers():
    rows = rows_by_id()
    for finding in ("EQOA-A1-011", "EQOA-A2-044", "EQOA-A2-046"):
        row = rows[finding]
        limitation = row["opd_application_2026_12_26"]["limitation"]
        assert row["disposition"] == "OPERATOR_ACCEPTED_LIMITATION" and row["blocker"] is None, finding
        assert limitation["owner"] == "Operator" and limitation["reopening_condition"], finding
    for finding in sorted(set(LATER_ROWS) - {"EQOA-A1-011", "EQOA-A2-044", "EQOA-A2-046"}):
        row = rows[finding]
        assert row["disposition"] == row["opd_application_2026_12_26"]["superseded"]["disposition"], finding
        assert row["disposition"] in build.NOT_A_DISPOSITION and "remainder after OPD-" in row["blocker"]["text"]
    assert "G6 report" in rows["EQOA-A2-015"]["blocker"]["text"]
    assert rows["EQOA-A2-015"]["blocker"]["owner"] == "ARCH-FREEZE owner program"


@pytest.mark.parametrize(
    "change",
    [
        {"decision_quote": "Accept everything."},
        {"opd_id": "OPD-128"},
        {"finding_id": "EQOA-A2-036"},
    ],
)
def test_a_2026_12_26_application_that_the_decision_text_does_not_support_is_rejected(change, monkeypatch):
    record = {**build.jsonl(build.S3_09_OPD_1226)[0], **change}
    monkeypatch.setattr(build, "jsonl", lambda path: [record])
    with pytest.raises(ValueError):
        build.opd_records(build.OPD_1226_SOURCE, build.S3_09_OPD_1226)


# --- The state a later layer superseded is history: no later decision may rewrite it ---

SUPERSEDED_PINS = Path(__file__).resolve().parent / "superseded_pins.json"


def superseded_digests(rows):
    found = {}
    for row in rows:
        layers = {
            "closure_correction": row.get("superseded"),
            "opd_2026_12_14": (row.get("opd_application") or {}).get("superseded"),
            "opd_2026_12_26": (row.get("opd_application_2026_12_26") or {}).get("superseded"),
        }
        for layer, block in layers.items():
            if block is not None:
                text = json.dumps(block, sort_keys=True, ensure_ascii=False)
                found[f"{row['finding_id']}:{layer}"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return found


def pinned():
    return json.loads(SUPERSEDED_PINS.read_text(encoding="utf-8"))


def test_every_superseded_block_is_the_one_that_was_first_recorded():
    assert superseded_digests(committed_rows()) == pinned()


def test_the_state_before_opd_06_is_the_text_of_that_time():
    rows = {r["finding_id"]: r for r in committed_rows()}
    before = {f: rows[f]["opd_application"]["superseded"]["blocker"]["text"] for f in ("EQOA-A2-015", "EQOA-A2-029")}
    assert before["EQOA-A2-015"].startswith("Independent audit record for ENTERPRISE-FREEZE-CONTROL-01 is not")
    assert before["EQOA-A2-029"].startswith("Auditor identity/session and independence basis")
    assert not any("OPD-1" in text for text in before.values())


def test_a_later_change_of_a_dispositions_file_does_not_rewrite_a_superseded_block(monkeypatch):
    original = build.jsonl

    def rewritten(path):
        records = original(path)
        if path in (build.S3_05, build.S3_06):
            for record in records:
                if isinstance(record.get("blocker"), dict):
                    record["blocker"] = {"needed_decision": "rewritten by a later decision", "deciding_authority": "x"}
                if record.get("exact_blocker"):
                    record["exact_blocker"] = "rewritten by a later decision"
        return records

    monkeypatch.setattr(build, "jsonl", rewritten)
    assert superseded_digests(build.build_rows()) == pinned()


def test_no_frozen_base_row_holds_text_of_a_decision_newer_than_its_layer():
    # The base is the state before the first layer, and every layer applies Operator decisions: a base names none.
    base = build.jsonl(build.S3_09_FROZEN_BASE)
    assert len(base) == 29
    named = [r["finding_id"] for r in base if "OPD-" in json.dumps(r["blocker"], ensure_ascii=False)]
    assert named == []
    a3_001 = next(r for r in base if r["finding_id"] == "EQOA-A3-001")
    assert a3_001["blocker"]["text"].startswith("Status column still holds historical")


def test_verdicts_10_and_11_are_recorded_with_their_history_and_change_no_disposition():
    assert tuple(sorted(build.per_row_verdicts_v10(build.S3_09_V10))) == build.V10_ROWS == tuple(sorted(LATER_ROWS))
    assert tuple(sorted(build.per_row_verdicts_v11(build.S3_09_V11))) == build.V11_ROWS
    rows = rows_by_id()
    history = {
        finding: [v["verdict"] for v in rows[finding]["superseded_verdicts"] if v["source"] == build.S3_09_V10]
        for finding in build.V11_ROWS
    }
    assert history == {
        "EQOA-A2-033": ["NOT_CONFIRMED"],
        "EQOA-A3-001": ["CONFIRMED"],
        "EQOA-A7-027": ["CONFIRMED_SCOPED"],
    }
    # A confirmed blocker stays a blocker.
    for finding in ("EQOA-A2-033", "EQOA-A7-027"):
        assert rows[finding]["disposition"] == "EXACT_BLOCKER" and rows[finding]["blocker"], finding
    w4 = [r for r in rows.values() if r["owning_task"] in build.W4_TASKS]
    blockers = sum(r["disposition"] in build.NOT_A_DISPOSITION for r in w4)
    assert (blockers, len(w4) - blockers, len(w4)) == (21, 153, 174)


def test_the_a2_033_wording_changed_after_verdict_11_is_marked_unverified():
    row = rows_by_id()["EQOA-A2-033"]
    edit = row["blocker_text_edit_after_verdict"]
    assert edit["implements_finding"] == "N-1" and edit["independent_verification"].startswith("none")
    judged = edit["verdict_11_reviewed_blocker_text_sha256"]
    assert hashlib.sha256(row["blocker"]["text"].encode("utf-8")).hexdigest() != judged
    assert "EDER-D-0161 (F02-14) only after the Operator's answer asked in EQOA-A7-027" in row["blocker"]["text"]
