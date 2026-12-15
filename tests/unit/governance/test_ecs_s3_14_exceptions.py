"""ECS-S3-14: no accepted exception on unknown impact; every accepted exception has a decision record."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-14/derive_impact_exceptions.py"
spec = importlib.util.spec_from_file_location("ecs_s3_14", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _table():
    return mod.render(ROOT)[0]


def test_tracked_register_has_no_violation_and_outputs_are_current() -> None:
    assert mod.main(["--check"]) == 0


def test_no_accepted_exception_on_unknown_impact() -> None:
    table = _table()
    assert len(table) == 1073
    assert not [t for t in table if t["exception_state"] == "ACCEPTED" and not t["impact_known"]]


def test_negative_control_unknown_impact_exception_fails() -> None:
    table = [dict(t) for t in _table()]
    victim = next(t for t in table if not t["impact_known"])
    victim["exception_state"] = "ACCEPTED"
    victim["decision_record_resolved"] = True
    assert any("unknown impact" in v for v in mod.violations(table))


def test_negative_control_exception_without_record_fails() -> None:
    table = [dict(t) for t in _table()]
    victim = next(t for t in table if t["impact_known"])
    victim["exception_state"] = "ACCEPTED"
    victim["decision_record_resolved"] = False
    assert any("without a resolving decision record" in v for v in mod.violations(table))


def test_accepted_with_known_impact_and_record_passes() -> None:
    table = [dict(t) for t in _table()]
    victim = next(t for t in table if t["impact_known"])
    victim["exception_state"] = "ACCEPTED"
    victim["decision_record_resolved"] = True
    assert mod.violations(table) == []


def test_committed_outputs_follow_the_pinned_blob_not_the_live_register() -> None:
    pinned = mod.pinned_rows(ROOT)
    live = mod.read_lines(mod.REGISTER, ROOT)
    assert len(pinned) == len(live) == 1073
    files = mod.render(ROOT, pinned)[1]
    out = ROOT / mod.OUT_DIR
    for name in mod.OUTPUTS:
        assert (out / name).read_bytes().decode("utf-8").replace("\r\n", "\n") == files[name]


def test_negative_live_register_edit_is_caught_by_the_live_invariant_not_by_stale_outputs() -> None:
    live = [dict(r) for r in mod.read_lines(mod.REGISTER, ROOT)]
    victim = next(r for r in live if r["frz_arch_freeze_impact"] == "UNKNOWN")
    victim["lifecycle_state"] = "EXCEPTION_ACCEPTED"
    assert any("unknown impact" in v for v in mod.violations(mod.render(ROOT, live)[0]))


def test_acceptance_record_must_resolve_to_a_record_naming_the_row() -> None:
    row = next(r for r in mod.read_lines(mod.REGISTER, ROOT) if r.get("acceptance_record"))
    good = mod.record_refs(row, ROOT)
    assert any(x["resolves"] and x["id_found"] == row["reg_id"] for x in good)
    missing = dict(row, acceptance_record="docs/no/such/record.md#x@abc", source_evidence=[])
    assert not any(x["resolves"] for x in mod.record_refs(missing, ROOT))
    other = dict(row, reg_id="EDER-F-9999", source_evidence=[])
    assert not any(x["id_found"] for x in mod.record_refs(other, ROOT))
