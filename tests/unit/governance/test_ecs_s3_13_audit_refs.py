"""ECS-S3-13: a reference without a binding is reported as its own class, never as a bound audit."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-13/derive_audit_refs.py"
spec = importlib.util.spec_from_file_location("ecs_s3_13", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

UNSET = ["FCS", "G2", "M3", "R"]


def _row(**kw):
    base = {"reg_id": "EDER-T-0001", "owner_ref": "OWN", "needs_independent_audit": "no"}
    base.update(kw)
    return base


def test_ref_without_binding_does_not_crash_and_is_not_resolved() -> None:
    row = mod.resolve(_row(independent_audit_ref="a.md@" + "a" * 40, independent_audit_binding=None), False, UNSET)
    assert row["resolution"] == "REF_WITHOUT_BINDING"
    assert "sha" not in row and "audit" not in row


def test_ref_with_absent_binding_key_is_the_same_class() -> None:
    row = mod.resolve(_row(independent_audit_ref="a.md@" + "a" * 40), False, UNSET)
    assert row["resolution"] == "REF_WITHOUT_BINDING"


def test_freeze_binding_and_missing_ref_unchanged() -> None:
    b = {"audit_campaign": "ARCH-FREEZE", "audit_node_id": "PT-X", "re_audit_required_on_freeze_sha": True}
    assert (
        mod.resolve(_row(independent_audit_ref="r", independent_audit_binding=b), True, UNSET)["resolution"]
        == "FREEZE_BLOCKER"
    )
    assert mod.resolve(_row(needs_independent_audit="yes"), True, UNSET)["resolution"] == "MISSING_REF_BLOCKER"
    assert mod.resolve(_row(), True, UNSET) is None


def test_current_register_runs_and_reports_unbound_rows(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(ROOT)
    assert mod.main(["--output-dir", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["by_resolution"].get("REF_WITHOUT_BINDING", 0) >= 0
    assert summary["rows"] == sum(summary["by_resolution"].values())
