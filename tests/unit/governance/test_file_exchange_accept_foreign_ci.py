# © Artur Czarnecki. All rights reserved.
"""T-IGX-146-A: foreign CI-only changes after the candidate are tolerated only with a green Regression gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.governance import file_exchange_accept as acc
from tests.unit.governance.test_file_exchange_accept import (
    SPEC,
    _foreign_file,
    _gate_rows,
    _verified,
    detail,
    git,
    make_env,
    merged_env,
    run_cli,
    verdict,
    write_runs,
)

STAMP = "2026-12-01T11:00:00Z"
TOLERATED = [
    "tests/unit/test_x.py",
    ".github/workflows/w.yml",
    "pyproject.toml",
    "uv.lock",
    "sub/conftest.py",
    "scripts/ci/other_ci_helper.py",
    "scripts/docs/d.py",
    "scripts/gates/g.py",
    "scripts/governance/x.py",
    "scripts/maintenance/m.py",
    "scripts/qualification/q.py",
    "scripts/release/r.py",
]
TRUST_ANCHORS = [
    "scripts/governance/file_exchange_accept.py",
    "scripts/governance/check_file_exchange.py",
    "scripts/governance/file_exchange_contract.py",
    "tests/unit/governance/test_file_exchange_accept.py",
    "tests/unit/governance/fixtures/file_exchange_accept/runs_success.json",
    ".github/workflows/file-exchange.yml",
    ".github/workflows/unit-tests.yml",  # Regression gate workflow (D-2 stricter)
    "scripts/ci/run_regression_gate_ci.py",  # Regression gate runner (D-2 stricter)
]


def _two_files(*names: str):
    def make(repo: Path) -> None:
        for name in names:
            _foreign_file(name, "z = 9\n")(repo)

    return make


def _ci_env(tmp_path, monkeypatch, path: str = "tests/unit/test_x.py", field: str = "lib/"):
    return merged_env(tmp_path, monkeypatch, foreign=_foreign_file(path), spec_edit=_verified(field))


@pytest.mark.parametrize("path", TOLERATED)
def test_ci_only_foreign_change_with_green_gate_is_accepted(tmp_path, capsys, monkeypatch, path):
    env = _ci_env(tmp_path, monkeypatch, path)
    rows = _gate_rows(env, [(1, env.mid, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED", out
    d = detail(out)
    assert "FOREIGN_CI_ONLY_TOLERATED" in d["reasons"]
    assert d["foreign_ci"]["paths"] == [path]
    assert d["foreign_ci"]["commits"] == [env.mid]
    assert d["foreign_ci"]["gate_witnesses"] == sorted({env.mid, env.publication})
    assert d["foreign_ci"]["gate"]["state"] == "SUCCESS" and d["foreign_ci"]["gate"]["sha"] == env.mid
    assert env.publication in d["evidence_commits"] and env.mid in d["evidence_commits"]
    assert f"FOREIGN_CI_ONLY: commits={env.mid} paths={path} gate=SUCCESS run=1 sha={env.mid}" in out


def test_green_gate_on_report_commit_itself_counts(tmp_path, capsys, monkeypatch):
    env = _ci_env(tmp_path, monkeypatch)
    rows = _gate_rows(env, [(1, env.publication, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 0 and detail(out)["foreign_ci"]["gate"]["sha"] == env.publication


@pytest.mark.parametrize("path", TRUST_ANCHORS)
def test_trust_anchor_change_still_voids_with_green_gate(tmp_path, capsys, monkeypatch, path):
    env = _ci_env(tmp_path, monkeypatch, path)
    rows = _gate_rows(env, [(1, env.mid, "success", STAMP), (2, env.candidate, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    d = detail(out)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in d["reasons"]
    assert d["foreign_ci"] is None and env.publication not in d["evidence_commits"]


@pytest.mark.parametrize(
    ("field", "foreign"),
    [
        ("tests/unit/test_x.py", ["tests/unit/test_x.py"]),  # Verified product path inside the CI set
        ("tests/", ["tests/unit/test_x.py"]),  # Verified directory covering the CI change
        ("lib/", ["tests/unit/test_x.py", "lib/m.py"]),  # mixed: CI change plus a product change
    ],
)
def test_verified_product_path_change_still_voids_with_green_gate(tmp_path, capsys, monkeypatch, field, foreign):
    env = merged_env(tmp_path, monkeypatch, foreign=_two_files(*foreign), spec_edit=_verified(field))
    rows = _gate_rows(env, [(1, env.mid, "success", STAMP), (2, env.candidate, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    d = detail(out)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in d["reasons"]
    assert d["foreign_ci"] is None


def test_derived_product_path_change_still_voids_with_green_gate(tmp_path, capsys, monkeypatch):
    env = merged_env(tmp_path, monkeypatch, foreign=_two_files("tests/unit/test_x.py", "product.py"))
    rows = _gate_rows(env, [(1, env.mid, "success", STAMP), (2, env.candidate, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in detail(out)["reasons"]


def test_write_path_inside_ci_set_is_never_tolerated(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    spec = git(env.repo, "show", f"{env.publication}:{SPEC}").replace(
        "Product write paths: NONE", "Product write paths: tests/unit/w.py;scripts/ci/"
    )
    product = acc.product_paths(env.repo, spec, env.candidate)
    assert acc.foreign_ci_only(["tests/unit/w.py"], product) is None
    assert acc.foreign_ci_only(["scripts/ci/run.py"], product) is None
    assert acc.foreign_ci_only(["tests/unit/other.py", "docs/x.md"], product) == ["tests/unit/other.py"]


def test_empty_protected_set_keeps_coordination_only_rule_for_ci_changes(tmp_path, capsys, monkeypatch):
    env = merged_env(
        tmp_path, monkeypatch, foreign=_foreign_file("tests/unit/test_x.py"), candidate_changes_product=False
    )
    rows = _gate_rows(env, [(1, env.mid, "success", STAMP), (2, env.candidate, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in detail(out)["reasons"]
    assert detail(out)["foreign_ci"] is None


@pytest.mark.parametrize(
    ("status", "conclusion"),
    [("completed", "failure"), ("completed", "cancelled"), ("in_progress", None), (None, None)],
)
def test_gate_not_green_on_witnesses_stays_open(tmp_path, capsys, monkeypatch, status, conclusion):
    env = _ci_env(tmp_path, monkeypatch)
    rows = _gate_rows(env, [(2, env.candidate, "success", "2026-12-01T09:00:00Z")])
    if status is not None:
        rows += _gate_rows(env, [(1, env.mid, conclusion, STAMP)])[:1]
        rows[-1]["status"] = status
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    d = detail(out)
    assert code == 2 and verdict(out) == "OPEN"
    assert "FOREIGN_CI_CHANGE_GATE_NOT_GREEN:Regression gate" in d["reasons"]
    assert env.publication not in d["evidence_commits"] and d["foreign_ci"]["paths"] == ["tests/unit/test_x.py"]


def test_newer_failure_on_witness_than_success_stays_open(tmp_path, capsys, monkeypatch):
    env = _ci_env(tmp_path, monkeypatch)
    rows = _gate_rows(env, [(1, env.mid, "success", "2026-12-01T10:00:00Z"), (2, env.publication, "failure", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 2 and "FOREIGN_CI_CHANGE_GATE_NOT_GREEN:Regression gate" in detail(out)["reasons"]


def test_gate_on_commit_with_other_ci_content_does_not_count(tmp_path, capsys, monkeypatch):
    env = _ci_env(tmp_path, monkeypatch)
    rows = _gate_rows(env, [(1, env.side, "success", STAMP), (2, env.candidate, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    d = detail(out)
    assert code == 2 and "FOREIGN_CI_CHANGE_GATE_NOT_GREEN:Regression gate" in d["reasons"]
    assert env.side not in d["foreign_ci"]["gate_witnesses"]


def test_witness_success_cannot_hide_candidate_failure(tmp_path, capsys, monkeypatch):
    env = _ci_env(tmp_path, monkeypatch)
    rows = _gate_rows(env, [(1, env.candidate, "failure", "2026-12-01T10:00:00Z"), (2, env.mid, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 3 and "CI_FAILURE:Regression gate" in detail(out)["reasons"]


def test_receipt_and_spec_checks_still_apply_when_tolerated(tmp_path, capsys, monkeypatch):
    env = merged_env(
        tmp_path,
        monkeypatch,
        foreign=_foreign_file("tests/unit/test_x.py"),
        spec_edit=_verified("lib/"),
        spec_commit_override="b" * 40,
    )
    rows = _gate_rows(env, [(1, env.mid, "success", STAMP)])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 3 and "RECEIPT_SPEC_COMMIT_MISMATCH" in detail(out)["reasons"]


def test_default_loader_fetches_runs_for_gate_witnesses(tmp_path, monkeypatch):
    env = _ci_env(tmp_path, monkeypatch)
    seen: list[str] = []

    def loader(shas):
        seen.extend(shas)
        return _gate_rows(env, [(1, env.mid, "success", STAMP)])

    result = acc.reconcile(
        env.repo,
        "coordination/arch-freeze/0001-proof/REPORT.md",
        None,
        acc.DEFAULT_TARGET,
        acc.REQUIRED_WORKFLOWS,
        runs_loader=loader,
    )
    assert env.mid in seen and env.publication in seen
    assert result["verdict"] == "ACCEPTED"
