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


def _data():
    if not _CACHE:
        table, before, after, _files = mod.render()
        _CACHE.update(table=table, before=before, after=after)
    return copy.deepcopy(_CACHE["table"]), copy.deepcopy(_CACHE["before"]), copy.deepcopy(_CACHE["after"])


def test_check_passes_on_pinned_blobs_and_live_register() -> None:
    assert mod.main(["--check"]) == 0


def test_all_rows_dispositioned_and_counts() -> None:
    table, before, after = _data()
    assert mod.violations(table, before, after) == []
    assert len(table) == 1073
    assert sum(t["state_after"] == "TRIAGED" for t in table) == 192
    assert sum(t["state_after"] == "INGESTED" for t in table) == 875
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
    assert mod.live_violations(after, [r["reg_id"] for r in after]) == []
