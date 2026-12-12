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
