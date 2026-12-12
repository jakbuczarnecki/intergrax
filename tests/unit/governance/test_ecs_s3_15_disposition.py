"""ECS-S3-15: every debt row is dispositioned; TRIAGED needs all six criteria; INGESTED needs a reason."""

import copy
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-15/derive_disposition.py"
spec = importlib.util.spec_from_file_location("ecs_s3_15", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

_CACHE = {}
mod_norm = importlib.import_module("scripts.qualification.ec_register_triage").normalize_text


def _data():
    if not _CACHE:
        table, before, after, _files, templates = mod.render()
        _CACHE.update(table=table, before=before, after=after, templates=templates)
        _CACHE["raw"] = {r["closure_condition"] for r in after if r["closure_condition_basis"].startswith("TEMPLATE")}
    return copy.deepcopy(_CACHE["table"]), copy.deepcopy(_CACHE["before"]), copy.deepcopy(_CACHE["after"])


def test_check_passes_on_pinned_blobs_and_live_register() -> None:
    assert mod.main(["--check"]) == 0


def test_all_rows_dispositioned_and_counts() -> None:
    table, before, after = _data()
    assert mod.violations(table, before, after) == []
    assert len(table) == 1073
    assert sum(t["state_after"] == "TRIAGED" for t in table) == 143
    assert sum(t["state_after"] == "INGESTED" for t in table) == 924
    assert all(t["reason"] for t in table if t["state_after"] == "INGESTED")


def test_negative_triaged_with_one_criterion_missing_fails() -> None:
    table, before, after = _data()
    victim = next(t for t in table if t["state_after"] == "TRIAGED")
    victim["criteria_met"]["known_impact"] = False
    victim["blockers_recomputed"] = ["IMPACT_UNKNOWN"]
    assert any("TRIAGED with a missing criterion" in v for v in mod.violations(table, before, after))


def test_negative_ingested_without_reason_fails() -> None:
    table, before, after = _data()
    victim = next(t for t in table if t["state_after"] == "INGESTED")
    victim["blockers_recorded"] = []
    victim["reason"] = ""
    assert any("INGESTED without a recorded reason" in v for v in mod.violations(table, before, after))


def test_negative_missing_row_fails() -> None:
    table, before, after = _data()
    assert any("expected 1073" in v for v in mod.violations(table[:-1], before, after))
    live = [r for r in after if r["reg_id"] != after[0]["reg_id"]]
    assert any("original row missing" in v for v in mod.live_violations(live, [r["reg_id"] for r in after]))


def test_negative_changed_historical_count_fails() -> None:
    table, before, after = _data()
    after[0]["record_type"] = "INVENTED"
    assert any("historical counts changed" in v for v in mod.violations(table, before, after))


def test_negative_live_state_inconsistent_with_blockers_fails() -> None:
    _table, _before, after = _data()
    victim = next(r for r in after if r["lifecycle_state"] == "TRIAGED")
    victim["owner_status"] = "UNCONFIRMED"
    ids = [r["reg_id"] for r in after]
    assert any("inconsistent with blockers" in v for v in mod.live_violations(after, ids))


def test_live_register_allows_later_closure_of_a_gated_row() -> None:
    _table, _before, after = _data()
    victim = next(r for r in after if r["lifecycle_state"] == "INGESTED")
    victim["lifecycle_state"] = "CLOSED"
    for key in mod.CLOSED_KEEPS:
        victim[key] = "evidence"
    assert mod.live_violations(after, [r["reg_id"] for r in after]) == []


def _rebuild(before, after):
    return mod.table_rows(after, {r["reg_id"]: r for r in before}, _CACHE["templates"])


def test_negative_template_text_under_relabelled_basis_must_not_be_triaged() -> None:
    _table, before, after = _data()
    victim = next(
        r
        for r in after
        if r["lifecycle_state"] == "INGESTED"
        and mod_norm(r["closure_condition"]) in _CACHE["templates"]
        and r["closure_condition_basis"].startswith("TEMPLATE")
    )
    victim["closure_condition_basis"] = "WP12_MASTER_ROWS:WP-6/rows.jsonl:1 (generic closure text)"
    victim["lifecycle_state"] = "TRIAGED"
    victim["triage_blockers"] = []
    table = _rebuild(before, after)
    assert any("TRIAGED with a missing criterion" in v for v in mod.violations(table, before, after))
    assert any("inconsistent with blockers" in v for v in mod.live_violations(after, [r["reg_id"] for r in after]))


def test_negative_closed_row_without_evidence_fails() -> None:
    for key in mod.CLOSED_KEEPS:
        _table, before, after = _data()
        victim = next(
            r
            for r in after
            if r["lifecycle_state"] == "CLOSED"
            and (key != "independent_audit_ref" or r.get("needs_independent_audit") != "no")
        )
        victim[key] = ""
        assert any("CLOSED without" in v for v in mod.violations(_rebuild(before, after), before, after)), key


def _closed_live_row(after, need):
    victim = next(r for r in after if r["lifecycle_state"] == "INGESTED")
    victim["lifecycle_state"] = "CLOSED"
    victim["needs_independent_audit"] = need
    for key in mod.CLOSED_KEEPS:
        victim[key] = "evidence"
    return victim


def test_live_closed_row_with_audit_need_no_needs_no_audit_ref() -> None:
    """Schema allOf rule 3: independent_audit_ref is required only when needs_independent_audit is yes."""
    _table, _before, after = _data()
    victim = _closed_live_row(after, "no")
    victim["independent_audit_ref"] = None
    assert mod.live_violations(after, [r["reg_id"] for r in after]) == []


def test_negative_live_closed_row_with_audit_need_yes_or_tbd_needs_audit_ref() -> None:
    for need in ("yes", "tbd"):
        _table, _before, after = _data()
        victim = _closed_live_row(after, need)
        victim["independent_audit_ref"] = None
        assert any("CLOSED without" in v for v in mod.live_violations(after, [r["reg_id"] for r in after])), need


def test_negative_live_closed_row_without_closure_evidence_fails_whatever_the_audit_need() -> None:
    _table, _before, after = _data()
    victim = _closed_live_row(after, "no")
    victim["closure_evidence"] = None
    assert any("CLOSED without" in v for v in mod.live_violations(after, [r["reg_id"] for r in after]))


def test_negative_reason_not_matching_blockers_fails() -> None:
    table, before, after = _data()
    victim = next(t for t in table if t["state_after"] == "INGESTED")
    victim["reason"] = "unrelated text"
    assert any("reason does not match" in v for v in mod.violations(table, before, after))


def test_negative_changed_origin_kind_or_title_fails() -> None:
    table, before, after = _data()
    after[0]["title"] = "changed title"
    assert any("historical counts changed" in v for v in mod.violations(table, before, after))
    table, before, after = _data()
    after[1]["origin"]["kind"] = "OTHER_KIND"
    assert any("historical counts changed" in v for v in mod.violations(table, before, after))


def test_negative_origin_field_other_than_kind_changed_fails() -> None:
    table, before, after = _data()
    after[2]["origin"]["id"] = "CHANGED-ID"
    assert any("historical counts changed" in v for v in mod.violations(table, before, after))


def test_negative_whitespace_case_variant_of_template_text_is_not_triaged() -> None:
    _table, before, after = _data()
    victim = next(r for r in after if r["lifecycle_state"] == "INGESTED" and r["closure_condition"] in _CACHE["raw"])
    victim["closure_condition"] = "  " + victim["closure_condition"].upper().replace(" ", "  ")
    victim["closure_condition_basis"] = "WP12_MASTER_ROWS:WP-6/rows.jsonl:1 (generic closure text)"
    victim["lifecycle_state"] = "TRIAGED"
    victim["triage_blockers"] = []
    table = _rebuild(before, after)
    assert any("TRIAGED with a missing criterion" in v for v in mod.violations(table, before, after))


def test_negative_placeholder_closure_text_is_not_triaged() -> None:
    _table, before, after = _data()
    victim = next(r for r in after if r["lifecycle_state"] == "TRIAGED")
    victim["closure_condition"] = "TBD"
    table = _rebuild(before, after)
    assert any("TRIAGED with a missing criterion" in v for v in mod.violations(table, before, after))


def test_negative_live_closed_row_without_evidence_fails() -> None:
    _table, _before, after = _data()
    victim = next(r for r in after if r["lifecycle_state"] == "CLOSED")
    victim["reviewed_by"] = ""
    assert any("CLOSED without" in v for v in mod.live_violations(after, [r["reg_id"] for r in after]))


def test_negative_live_closed_row_without_schema_required_sha_or_closer_fails() -> None:
    for key in ("closed_at_sha", "closed_by"):
        _table, _before, after = _data()
        victim = next(r for r in after if r["lifecycle_state"] == "CLOSED")
        victim[key] = ""
        assert any("CLOSED without" in v for v in mod.live_violations(after, [r["reg_id"] for r in after])), key
