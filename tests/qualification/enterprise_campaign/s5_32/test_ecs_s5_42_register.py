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
    assert set(sources["read"]) | set(sources["not_read"]) == set(sources["matched"])
    assert not set(sources["read"]) & set(sources["not_read"])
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
    with pytest.raises(B.RegisterError, match="neither cited nor listed"):
        B.build(ROOT, verify_git=False)


def test_open_ec_now_row_needs_files_and_test() -> None:
    rows = copy.deepcopy(_register()["rows"])
    now = next(r for r in rows if r["status"] == "OPEN_EC" and r["work"] == "now")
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
