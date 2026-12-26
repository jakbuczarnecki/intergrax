# ruff: noqa: E501
"""ECS-S5-32: Campaign C dossier. The committed output equals the builder output; the builder fails on bad inputs."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
DIR = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-32"
_spec = importlib.util.spec_from_file_location("build_campaign_c_dossier", DIR / "build_campaign_c_dossier.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

EC = ROOT / B.EC


def _dossier() -> dict:
    return json.loads((DIR / "CAMPAIGN_C_DOSSIER.json").read_text(encoding="utf-8"))


def _inputs():
    cls = json.loads((EC / "ECS-S5-30/SURFACE_CLASSIFICATION.json").read_text(encoding="utf-8"))["rows"]
    bind = json.loads((EC / "ECS-S5-31/REQUALIFICATION_BINDINGS.json").read_text(encoding="utf-8"))["surfaces"]
    return copy.deepcopy(cls), copy.deepcopy(bind), B.spec_scope_ids(ROOT)


def test_committed_output_equals_builder_output() -> None:
    js, md = B.build(ROOT)
    assert (DIR / "CAMPAIGN_C_DOSSIER.json").read_text(encoding="utf-8") == js
    assert (DIR / "CAMPAIGN_C_DOSSIER.md").read_text(encoding="utf-8") == md


def test_surfaces_18_classified_none_unknown() -> None:
    s = _dossier()["surfaces"]
    assert s["surface_count"] == 18 and len(s["rows"]) == 18
    assert len({r["surface"] for r in s["rows"]}) == 18
    assert s["unknown_count"] == 0
    assert all(r["class"] in B.CLASSES for r in s["rows"])
    assert s["class_counts"] == {"FULL_REQUAL_REQUIRED": 17, "NO_PRODUCT_DELTA": 1}
    for r in s["rows"]:
        if r["class"] == B.FULL:
            assert r["owner_tasks"] or r["exact_blocker"], r["surface"]
            assert r["requalification"].startswith("NOT REQUALIFIED")


def test_verdict_history_and_open_verifier_clause() -> None:
    d = _dossier()
    v = d["surfaces"]["verdicts"]
    assert v["first"]["result"] == "NOT ACCEPTED"
    assert v["second"]["result"] == "ACCEPTED WITH FINDINGS"
    assert v["r2_independently_verified"] is False
    assert [x["id"] for x in v["second_findings"]] == [f"V2-{i}" for i in range(1, 8)]
    status = {r["clause"]: r["status"] for r in d["acceptance_table"]}
    assert status["dossier independently verified"] == "OPEN (verifier)"
    assert status["dossier reproducible"] == "OPEN (verifier)"
    assert all(r["status"] in B.STATUSES for r in d["acceptance_table"])


def test_findings_blocker_is_not_a_disposition_and_literal_clause_not_met() -> None:
    d = _dossier()
    for f in d["findings"]:
        assert f["independent_verdict"] == "CONFIRMED_SCOPED"
        assert f["blocker_parts"] == 1 and f["delivered_parts"] == 1
        assert "not a disposition" in f["blocker"]["quote"]
        for k in ("missing_input", "owner", "unblocks", "revision"):
            assert f["blocker"][k]
        assert f["matrix_status_after_record"] == "PLANNED"
    row = next(r for r in d["acceptance_table"] if r["clause"] == "2/2 findings dispositioned")
    assert row["status"] == "NOT MET"
    probes = d["current_state_probes"]
    # The pin was promoted again on 2026-12-17 (AFS-W5-11); the A6-004 record still quotes the earlier one.
    assert probes["ent_baseline_check_manifest_digest"] != probes["a6_record_pin"]
    assert probes["pin_unchanged_since_a6_record"] is False


def test_red_replay_recorded_as_red_with_real_exit_code() -> None:
    r = _dossier()["replays"]
    run = next(x for x in r["runs"] if x["id"].startswith("REPLAY_2"))
    assert (run["exit_code"], run["passed"], run["failed"]) == (1, 109, 5)
    assert run["result"] == "RED" and len(run["failed_tests"]) == 5
    assert "REPLAY_2 (run s531rr)" in r["red_runs"]
    one = next(x for x in r["runs"] if x["id"] == "REPLAY_1")
    assert one["exit_code"] == 0 and one["result"] == "GREEN"
    assert r["pt_q_gates_rerun"] is False
    assert all(c["owners"] for c in r["red_causes_and_owners"])
    gate = next(x for x in _dossier()["acceptance_table"] if x["clause"] == "replay gate green")
    assert gate["status"] == "NOT MET"


def test_does_not_prove_list_is_bounded() -> None:
    n = len(_dossier()["does_not_prove"])
    assert 5 <= n <= 12


# ---- negative tests: the builder must fail


def test_missing_surface_fails() -> None:
    cls, bind, exp = _inputs()
    cls = [r for r in cls if r["surface"] != "IIAC"]
    with pytest.raises(B.DossierError, match="surface set differs"):
        B.join_surfaces(cls, bind, exp)


def test_duplicated_surface_fails() -> None:
    cls, bind, exp = _inputs()
    cls.append(copy.deepcopy(cls[0]))
    with pytest.raises(B.DossierError, match="duplicated surface"):
        B.join_surfaces(cls, bind, exp)


def test_unknown_class_fails() -> None:
    cls, bind, exp = _inputs()
    cls[3]["class"] = "UNKNOWN"
    with pytest.raises(B.DossierError, match="UNKNOWN"):
        B.join_surfaces(cls, bind, exp)


def test_full_without_binding_row_fails() -> None:
    cls, bind, exp = _inputs()
    bind = [r for r in bind if r["surface"] != "TENANT-X"]
    with pytest.raises(B.DossierError, match="without a binding row"):
        B.join_surfaces(cls, bind, exp)


def test_full_without_owner_or_blocker_fails() -> None:
    cls, bind, exp = _inputs()
    row = next(r for r in bind if r["surface"] == "SKILL-X")
    row.pop("blocker")
    row["binding"] = "BLOCKED"
    with pytest.raises(B.DossierError, match="without an owner task or an exact blocker"):
        B.join_surfaces(cls, bind, exp)


def test_bound_without_owner_task_fails() -> None:
    cls, bind, exp = _inputs()
    row = next(r for r in bind if r["surface"] == "IIAC")
    row["owner_tasks"] = []
    with pytest.raises(B.DossierError, match="owner task|exact blocker"):
        B.join_surfaces(cls, bind, exp)


def test_incomplete_exact_blocker_fails() -> None:
    cls, bind, exp = _inputs()
    row = next(r for r in bind if r["surface"] == "PDC-X")
    row["blocker"]["owner"] = ""
    with pytest.raises(B.DossierError, match="incomplete exact blocker"):
        B.join_surfaces(cls, bind, exp)


def test_non_sha_qualified_revision_fails() -> None:
    cls, bind, exp = _inputs()
    cls[0]["qualified_revision"] = "abc123"
    with pytest.raises(B.DossierError, match="not a full sha"):
        B.join_surfaces(cls, bind, exp)


def test_unmutated_inputs_join_cleanly() -> None:
    cls, bind, exp = _inputs()
    assert len(B.join_surfaces(cls, bind, exp)) == 18


def test_check_mode_exits_nonzero_on_drift(tmp_path, monkeypatch) -> None:
    js, md = B.build(ROOT)
    (tmp_path / "CAMPAIGN_C_DOSSIER.json").write_bytes(js.encode("utf-8"))
    (tmp_path / "CAMPAIGN_C_DOSSIER.md").write_bytes(md.encode("utf-8"))
    monkeypatch.setattr(B, "OUT_JSON", tmp_path / "CAMPAIGN_C_DOSSIER.json")
    monkeypatch.setattr(B, "OUT_MD", tmp_path / "CAMPAIGN_C_DOSSIER.md")
    assert B.main(["--check"]) == 0
    (tmp_path / "CAMPAIGN_C_DOSSIER.md").write_bytes((md + "x\n").encode("utf-8"))
    assert B.main(["--check"]) == 1


def test_cosmetic_remarks_of_the_independent_verification_are_settled() -> None:
    """V2-5 wording, the duplicated aborted-attempt line and the stale TOOL-LIFE-X note; no disposition moves."""
    text = (DIR / "CAMPAIGN_C_DOSSIER.md").read_text(encoding="utf-8")
    aborted = [ln for ln in text.splitlines() if ln.startswith("- Aborted attempt of REPLAY_1")]
    assert len(aborted) == 2 and len(set(aborted)) == 2
    assert any("harness error" in ln for ln in aborted) and any("refused because the name" in ln for ln in aborted)
    assert "S5-31 part 2" not in text
    assert '"review NOT ACCEPTED (D-1)" is stale' in text
    assert "**NOT MET (literal).** 0 of 2 findings have every part dispositioned." in text
