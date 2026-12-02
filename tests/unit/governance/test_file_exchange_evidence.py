# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.governance import check_file_exchange as fx

SPEC = "coordination/arch-freeze/0001-proof/SPEC.md"
REPORT = SPEC.replace("SPEC.md", "REPORT.md")


def commit(repo: Path) -> str:
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "test",
        ],
        check=True,
    )
    return fx.git(repo, "rev-parse", "HEAD")


@pytest.fixture
def exchange(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "product.py").write_text("x = 1\n", encoding="utf-8")
    baseline = commit(tmp_path)
    tree = fx.git(tmp_path, "rev-parse", "HEAD^{tree}")
    (tmp_path / SPEC).parent.mkdir(parents=True)
    (tmp_path / SPEC).write_text(
        f"Template version: 1.4.2.\n- Product baseline: {baseline} / {tree}\n"
        "- Publication mode: REPORT_ONLY\n- Mandatory evidence IDs: R01; CP01\n"
        "- Mandatory gates: ticket-governance\n| R01 | behavior | evidence |\n",
        encoding="utf-8",
    )
    spec = commit(tmp_path)
    subprocess.run(
        ["git", "-C", str(tmp_path), "update-ref", "refs/remotes/origin/development", spec],
        check=True,
    )
    witness = {
        "status": "PASS",
        "command": "pytest -q",
        "exit_code": 0,
        "observed": "one actual assertion passed",
        "evidence": "test.log",
    }
    evidence = {key: dict(witness) for key in ("R01", "CP01")}
    identity = {"spec_commit": spec, "candidate": baseline, "tree": tree}
    data = {
        **identity,
        "executor_session": "executor",
        "product_commits": [],
        "witnesses": evidence,
        "gates": {"ticket-governance": {"status": "PASS", "evidence": "exit 0, gate.log"}},
        "verifier": {
            "session_id": "reviewer",
            "request_id": "request",
            "result": {**identity, "verdict": "PASS", "witnesses": {key: dict(witness) for key in evidence}},
        },
    }
    return tmp_path, data


def check_range(repo):
    base = fx.git(repo, "rev-parse", "origin/development")
    fx.check_range(repo, base, fx.git(repo, "rev-parse", "HEAD"), reject_mixed=False)


def write_report(repo, data, status="COMPLETE"):
    (repo / REPORT).write_text(
        f"- Status: {status}\n<!-- FILE_EXCHANGE_RECEIPT -->\n"
        + "\x60" * 3
        + "json\n"
        + json.dumps(data)
        + "\n"
        + "\x60" * 3
        + "\n",
        encoding="utf-8",
    )
    return commit(repo)


def test_valid_receipt_and_range(exchange):
    repo, data = exchange
    head = write_report(repo, data)
    fx.check_report(repo, REPORT, head)
    check_range(repo)


@pytest.mark.parametrize(
    "kind",
    [
        "wrong_candidate",
        "wrong_tree",
        "wrong_spec",
        "same_session",
        "missing_witness",
        "gate_failed",
        "verifier_failed",
        "missing_verifier_witness",
    ],
)
def test_inconsistent_complete_rejected(exchange, kind):
    repo, data = exchange
    if kind == "wrong_candidate":
        data["candidate"] = fx.git(repo, "rev-parse", "HEAD")
        data["tree"] = fx.git(repo, "rev-parse", "HEAD^{tree}")
    elif kind == "wrong_tree":
        data["tree"] = "0" * 40
    elif kind == "wrong_spec":
        data["spec_commit"] = "0" * 40
    elif kind == "same_session":
        data["verifier"]["session_id"] = data["executor_session"]
    elif kind == "missing_witness":
        del data["witnesses"]["CP01"]
    elif kind == "gate_failed":
        data["gates"]["ticket-governance"]["status"] = "FAIL"
    elif kind == "verifier_failed":
        data["verifier"]["result"]["verdict"] = "FAIL"
    else:
        del data["verifier"]["result"]["witnesses"]["CP01"]
    with pytest.raises(ValueError):
        fx.check_report(repo, REPORT, write_report(repo, data))


def test_noncomplete_report_not_blocked(exchange):
    repo, _ = exchange
    fx.check_report(repo, REPORT, write_report(repo, {}, "FAILED"))


def test_candidate_rejects_mismatch_and_dirty_tree(exchange):
    repo, _ = exchange
    current = fx.git(repo, "rev-parse", "HEAD")
    tree = fx.git(repo, "rev-parse", "HEAD^{tree}")
    fx.candidate(repo, current, tree)
    with pytest.raises(ValueError, match="Wrong candidate SHA"):
        fx.candidate(repo, "0" * 40, tree)
    (repo / "product.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Dirty tracked"):
        fx.candidate(repo, current, tree)


def test_run_distinguishes_candidate_failure_from_expected_negative_exit(exchange):
    repo, _ = exchange
    current = fx.git(repo, "rev-parse", "HEAD")
    tree = fx.git(repo, "rev-parse", "HEAD^{tree}")
    helper = Path(fx.__file__).resolve()
    command = [sys.executable, str(helper), "--repo", str(repo), "run", "--sha"]
    witness = ["--tree", tree, "--", sys.executable, "-c", "raise SystemExit(1)"]
    assert subprocess.run([*command, current, *witness], check=False).returncode == 1
    assert subprocess.run([*command, "0" * 40, *witness], check=False).returncode == 125


def test_range_checks_actual_report_commit_and_rejects_rewrite(exchange):
    repo, data = exchange
    write_report(repo, data)
    (repo / "unrelated.txt").write_text("later\n", encoding="utf-8")
    commit(repo)
    check_range(repo)
    (repo / REPORT).write_text("- Status: PARTIAL\n", encoding="utf-8")
    commit(repo)
    with pytest.raises(ValueError, match="immutable report publication commit"):
        check_range(repo)
