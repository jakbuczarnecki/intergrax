# ruff: noqa: E501
"""ECS-S5-42-D: the cross-cutting register. The committed output equals the builder output; the builder fails on bad inputs."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
DIR = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-42"
_spec = importlib.util.spec_from_file_location("build_cross_cutting_register", DIR / "build_cross_cutting_register.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def _register() -> dict:
    return json.loads((DIR / "CROSS_CUTTING_REGISTER.json").read_text(encoding="utf-8"))


def _problems(rows: list[dict]) -> list[str]:
    return B.validate_rows(rows, {}, verify_git=False)


def test_committed_output_equals_builder_output() -> None:
    json_text, md_text = B.build(ROOT, verify_git=False)
    assert (DIR / "CROSS_CUTTING_REGISTER.json").read_bytes().decode("utf-8").replace("\r\n", "\n") == json_text
    assert (DIR / "CROSS_CUTTING_REGISTER.md").read_bytes().decode("utf-8").replace("\r\n", "\n") == md_text


def test_committed_register_is_valid_and_closed_world() -> None:
    register = _register()
    assert _problems(register["rows"]) == []
    sources = register["sources"]
    homes = [set(sources["read"]), set(sources["read_no_row"]), set(sources["not_read"])]
    assert set().union(*homes) == set(sources["matched"])
    assert sum(len(h) for h in homes) == len(sources["matched"])
    summary = register["summary"]
    assert sum(summary["by_status"].values()) == len(register["rows"]) == summary["total"]
    assert set(summary["by_status"]) == set(B.STATUSES)


def test_every_open_ec_row_is_classified_and_never_claims_acceptance() -> None:
    register = _register()
    summary = register["summary"]
    open_ids = {r["id"] for r in register["rows"] if r["status"] == "OPEN_EC"}
    assert open_ids == set(summary["open_ec_now"]) | set(summary["open_ec_waits"])
    assert summary["acceptance"]["clause_3_independent_verification_recorded"] == "OPEN"
    if open_ids:
        assert summary["acceptance"]["clause_1_every_finding_dispositioned_or_exact_blocked"] == "NOT MET"


def test_unknown_status_is_rejected() -> None:
    rows = copy.deepcopy(_register()["rows"])
    rows[0]["status"] = "ACCEPTED"
    assert any("unknown status" in p for p in _problems(rows))


def test_missing_field_is_rejected() -> None:
    rows = copy.deepcopy(_register()["rows"])
    del rows[0]["title"]
    assert any("missing field title" in p for p in _problems(rows))
    rows = copy.deepcopy(_register()["rows"])
    exact = next(r for r in rows if r["status"] == "EXACT_BLOCKED")
    del exact["owner"]
    assert any("missing field owner" in p for p in _problems(rows))


def test_duplicate_id_is_rejected() -> None:
    rows = copy.deepcopy(_register()["rows"])
    rows.append(copy.deepcopy(rows[0]))
    assert any("duplicate id" in p for p in _problems(rows))


def test_stale_quote_is_rejected() -> None:
    rows = copy.deepcopy(_register()["rows"])
    rows[0]["source"]["quote"] = "this text is not on that line anywhere"
    assert any("no longer contains the quoted text" in p for p in _problems(rows))


def test_stale_curated_quote_fails_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = json.loads((DIR / "CURATED_ROWS.json").read_text(encoding="utf-8"))
    data["rows"][0]["q"] = "this text is not on any line of the source"
    bad = tmp_path / "CURATED_ROWS.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(B, "CURATED", bad)
    with pytest.raises(B.RegisterError, match="no line of"):
        B.build(ROOT, verify_git=False)


def test_unlisted_source_file_fails_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = json.loads((DIR / "CURATED_ROWS.json").read_text(encoding="utf-8"))
    data["not_read"].pop(next(iter(data["not_read"])))
    bad = tmp_path / "CURATED_ROWS.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(B, "CURATED", bad)
    with pytest.raises(B.RegisterError, match="listed in neither read_no_row nor not_read"):
        B.build(ROOT, verify_git=False)


def test_open_ec_now_row_needs_files_and_test() -> None:
    rows = copy.deepcopy(_register()["rows"])
    # Any OPEN_EC row is made a "now" row here, so the test does not depend on one being open now.
    now = next(r for r in rows if r["status"] == "OPEN_EC")
    now["work"] = "now"
    now["files"] = []
    assert any("needs files" in p for p in _problems(rows))


def test_check_mode_detects_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
    json_text, md_text = B.build(ROOT, verify_git=False)
    out_json.write_bytes(json_text.encode("utf-8"))
    out_md.write_bytes(md_text.encode("utf-8"))
    monkeypatch.setattr(B, "OUT_JSON", out_json)
    monkeypatch.setattr(B, "OUT_MD", out_md)
    assert B.main(["--check", "--no-git"]) == 0
    out_md.write_bytes((md_text + "drift\n").encode("utf-8"))
    assert B.main(["--check", "--no-git"]) == 1
    out_md.write_bytes(md_text.encode("utf-8"))
    out_json.write_bytes(json_text.replace('"status": "OPEN_EC"', '"status": "OPEN_XX"', 1).encode("utf-8"))
    assert B.main(["--check", "--no-git"]) == 1


def test_check_mode_is_line_ending_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
    json_text, md_text = B.build(ROOT, verify_git=False)
    out_json.write_bytes(json_text.replace("\n", "\r\n").encode("utf-8"))
    out_md.write_bytes(md_text.replace("\n", "\r\n").encode("utf-8"))
    monkeypatch.setattr(B, "OUT_JSON", out_json)
    monkeypatch.setattr(B, "OUT_MD", out_md)
    assert B.main(["--check", "--no-git"]) == 0


def _curated_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit) -> None:
    data = json.loads((DIR / "CURATED_ROWS.json").read_text(encoding="utf-8"))
    edit(data)
    bad = tmp_path / "CURATED_ROWS.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(B, "CURATED", bad)


def test_read_file_without_statement_or_unread_file_without_reason_fails_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _curated_with(
        tmp_path, monkeypatch, lambda data: data["read_no_row"][next(iter(data["read_no_row"]))].update(statement=" ")
    )
    with pytest.raises(B.RegisterError, match="read_no_row without a statement"):
        B.build(ROOT, verify_git=False)
    _curated_with(tmp_path, monkeypatch, lambda data: data["not_read"].update({next(iter(data["not_read"])): " "}))
    with pytest.raises(B.RegisterError, match="not_read without a reason"):
        B.build(ROOT, verify_git=False)


def test_population_file_in_two_homes_or_covering_an_unknown_row_fails_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def both(data: dict) -> None:
        name = next(iter(data["read_no_row"]))
        data["not_read"][name] = "also listed here"

    _curated_with(tmp_path, monkeypatch, both)
    with pytest.raises(B.RegisterError, match="more than one of"):
        B.build(ROOT, verify_git=False)

    def unknown(data: dict) -> None:
        name = next(n for n, e in data["read_no_row"].items() if e["disposition"] == "covered_by_rows")
        data["read_no_row"][name]["rows"] = ["NO-SUCH-ROW"]

    _curated_with(tmp_path, monkeypatch, unknown)
    with pytest.raises(B.RegisterError, match="unknown row NO-SUCH-ROW"):
        B.build(ROOT, verify_git=False)


def test_every_unread_population_file_has_a_reason() -> None:
    sources = _register()["sources"]
    assert sources["not_read"], "the register must still say what was not read"
    assert all(str(reason).strip() for reason in sources["not_read"].values())
    assert all(str(entry["statement"]).strip() for entry in sources["read_no_row"].values())


def test_every_exact_blocker_has_all_four_parts_and_an_external_owner() -> None:
    minimum = {"missing": 10, "owner": 8, "revision": 7, "unblock": 10}
    blocked = [r for r in _register()["rows"] if r["status"] == "EXACT_BLOCKED"]
    assert blocked
    for row in blocked:
        for key, size in minimum.items():
            assert len(str(row.get(key, "")).strip()) >= size, (row["id"], key)
        assert "ECS-S" not in row["owner"], row["id"]
        assert isinstance(row["decision"], list), row["id"]
    rows = copy.deepcopy(_register()["rows"])
    broken = next(r for r in rows if r["status"] == "EXACT_BLOCKED")
    broken["revision"] = ""
    assert [p for p in _problems(rows) if broken["id"] in p] == [
        f"{broken['id']}: EXACT_BLOCKED row missing field revision"
    ]


def test_f1_and_the_default_allow_row_are_fixed_by_the_same_delivered_decision() -> None:
    rows = {r["id"]: r for r in _register()["rows"]}
    f1, default_allow = rows["TLXV3-F1"], rows["MRP-DEFAULT-ALLOW"]
    assert f1["status"] == default_allow["status"] == "FIXED"
    assert f1["commit"] == default_allow["commit"] == "c0c9d75143d93384a1e0c70fa32ef739e0b43a39"
    assert f1["severity"] == "LOW"
    assert f1["note"] == default_allow["note"]


def test_an_answered_campaign_b_blocker_becomes_open_work_without_blocker_fields() -> None:
    row = {r["id"]: r for r in _register()["rows"]}["B:EQOA-A5-015"]
    assert (row["status"], row["work"]) == ("OPEN_EC", "waits")
    assert "OPD-131" in row["settle"]
    assert not {"missing", "owner", "unblock", "revision"} & set(row)


def test_no_open_row_waits_on_a_roadmap_item_that_is_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(B.DONE_ITEMS) == {"ECS-S2-03", "ECS-S5-30", "ECS-S5-31"}
    open_rows = [r for r in _register()["rows"] if r["status"] == "OPEN_EC"]
    assert open_rows
    for row in open_rows:
        assert not B._BARE_DONE_ITEM.search(row["settle"]), row["id"]

    def wait_on_done(data: dict) -> None:
        row = next(r for r in data["rows"] if r["id"] == "A5-007-B1")
        row["settle"] = "ECS-S2-03 is a roadmap item not yet started."

    _curated_with(tmp_path, monkeypatch, wait_on_done)
    with pytest.raises(B.RegisterError, match=r"A5-007-B1: OPEN_EC waits on ECS-S2-03, which is done"):
        B.build(ROOT, verify_git=False)

    def b_row_waits_on_done(data: dict) -> None:
        data["b_overrides"]["B:EQOA-A2-030"]["settle"] = "ECS-S5-31 runs the replay."

    _curated_with(tmp_path, monkeypatch, b_row_waits_on_done)
    with pytest.raises(B.RegisterError, match=r"B:EQOA-A2-030: OPEN_EC waits on ECS-S5-31, which is done"):
        B.build(ROOT, verify_git=False)


def test_the_p8_rows_are_fixed_by_the_merged_pr() -> None:
    rows = {r["id"]: r for r in _register()["rows"]}
    for rid in ("V5-R5-1-TRACE", "V5-R5-1-ADR3"):
        assert rows[rid]["status"] == "FIXED" and rows[rid]["commit"] == "2ca908197dbbd97b7891e7ed5413f693a2dfedf0"
    assert rows["V5-R5-1-CONFIG"]["status"] == "EXACT_BLOCKED" and rows["V5-R5-1-CONFIG"]["owner"].startswith("AHS")
