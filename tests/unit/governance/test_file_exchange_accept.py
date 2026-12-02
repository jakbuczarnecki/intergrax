# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from scripts.governance import file_exchange_accept as acc

FIX = Path(__file__).parent / "fixtures" / "file_exchange_accept"
DIR = "coordination/arch-freeze/0001-proof"
REPORT = f"{DIR}/REPORT.md"
OTHER = "a" * 40


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@example.invalid", *args],
        text=True,
        encoding="utf-8",
    ).strip()


class Env:
    def __init__(self, repo: Path):
        self.repo = repo

    def runs(self, name: str, tmp: Path, text_edit=lambda t: t) -> Path:
        text = (FIX / name).read_text(encoding="utf-8").replace("{CAND}", self.candidate).replace("{OTHER}", OTHER)
        path = tmp / f"{name}"
        path.write_text(text_edit(text), encoding="utf-8")
        return path


def make_env(tmp_path: Path, status: str = "COMPLETE", on_target: bool = True, gates_edit=lambda t: t) -> Env:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "product.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "baseline")
    baseline = git(repo, "rev-parse", "HEAD")
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    (repo / "product.py").write_text("x = 2\n", encoding="utf-8")
    git(repo, "commit", "-qam", "candidate")
    candidate = git(repo, "rev-parse", "HEAD")
    ctree = git(repo, "rev-parse", "HEAD^{tree}")
    if on_target:
        git(repo, "update-ref", "refs/remotes/origin/development", candidate)
    else:
        git(repo, "update-ref", "refs/remotes/origin/development", baseline)
    (repo / DIR).mkdir(parents=True)
    spec = (FIX / "spec.md").read_text(encoding="utf-8").replace("{BASELINE}", baseline).replace("{TREE}", tree)
    (repo / DIR / "SPEC.md").write_text(spec, encoding="utf-8")
    report = (
        (FIX / "exec_REPORT.md")
        .read_text(encoding="utf-8")
        .replace("{STATUS}", status)
        .replace("{SPEC_COMMIT}", baseline)
        .replace("{CAND}", candidate)
        .replace("{TREE}", ctree)
    )
    (repo / REPORT).write_text(gates_edit(report), encoding="utf-8")
    env = Env(repo)
    env.candidate = candidate
    return env


def run_cli(env: Env, runs: Path, capsys, *extra: str):
    code = acc.main(["--repo", str(env.repo), REPORT, "--runs-json", str(runs), "--json", *extra])
    out = capsys.readouterr()
    return code, out.out, out.err


def verdict(out: str) -> str:
    return out.splitlines()[0].split(":")[0]


def detail(out: str) -> dict:
    return json.loads(out[out.index("{") :])


def test_accepted(tmp_path, capsys):
    env = make_env(tmp_path)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"
    d = detail(out)
    assert d["post_gates_settled"] == ["report-publication-governance"]
    assert "ACCEPTANCE_RECORD: RW_PLAN.md FRZ-0.1 row" in out


def test_t16_red_post_ci_prevents_acceptance(tmp_path, capsys):
    env = make_env(tmp_path)
    code, out, _ = run_cli(env, env.runs("runs_failure.json", tmp_path), capsys)
    assert code == 3 and verdict(out) == "RECOVERY"
    reasons = detail(out)["reasons"]
    assert "CI_FAILURE:Regression gate" in reasons
    assert "REPORT_COMPLETE_CONTRADICTED_BY_CI" in reasons


def test_t17_pending_cancelled_not_triggered_cannot_pass(tmp_path, capsys):
    env = make_env(tmp_path)
    code, out, _ = run_cli(env, env.runs("runs_pending.json", tmp_path), capsys)
    assert code == 2 and verdict(out) == "OPEN"
    assert "CI_PENDING:File Exchange" in detail(out)["reasons"]
    assert any(r.startswith("POST_GATE_PENDING") for r in detail(out)["reasons"])

    code, out, _ = run_cli(env, env.runs("runs_cancelled.json", tmp_path), capsys)
    assert code == 3 and "CI_CANCELLED:Regression gate" in detail(out)["reasons"]

    only_regression = env.runs("runs_success.json", tmp_path, lambda t: t.replace("File Exchange", "Other"))
    code, out, _ = run_cli(env, only_regression, capsys)
    assert code == 2 and "CI_MISSING:File Exchange" in detail(out)["reasons"]

    # Reconciliation on proper identity: the same workflow completing later settles it.
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 0


def test_t20_duplicate_observations_reconciled_once(tmp_path, capsys):
    env = make_env(tmp_path)
    single = env.runs("runs_success.json", tmp_path)
    rows = json.loads(single.read_text(encoding="utf-8"))
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps(rows + rows + rows[:1]), encoding="utf-8")
    c1, o1, _ = run_cli(env, single, capsys)
    c2, o2, _ = run_cli(env, dup, capsys)
    assert (c1, c2) == (0, 0)
    assert detail(o1) == detail(o2)
    assert o1 == o2


def test_run_on_other_sha_ignored(tmp_path, capsys):
    env = make_env(tmp_path)
    code, out, _ = run_cli(env, env.runs("runs_other_sha.json", tmp_path), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"


def test_only_other_sha_runs_is_open(tmp_path, capsys):
    env = make_env(tmp_path)
    runs = env.runs("runs_success.json", tmp_path, lambda t: t.replace(env.candidate, OTHER))
    code, out, _ = run_cli(env, runs, capsys)
    assert code == 2 and "CI_MISSING:Regression gate" in detail(out)["reasons"]


def test_latest_attempt_wins(tmp_path, capsys):
    env = make_env(tmp_path)
    code, out, _ = run_cli(env, env.runs("runs_rerun_success.json", tmp_path), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"
    code, out, _ = run_cli(env, env.runs("runs_rerun_failure.json", tmp_path), capsys)
    assert code == 3 and verdict(out) == "RECOVERY"


def test_candidate_not_on_target_is_open(tmp_path, capsys):
    env = make_env(tmp_path, on_target=False)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "CANDIDATE_NOT_ON_TARGET" in detail(out)["reasons"]


def test_custom_target(tmp_path, capsys):
    env = make_env(tmp_path, on_target=False)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys, "--target", "HEAD")
    assert code == 0


def test_candidate_unreachable_is_recovery(tmp_path, capsys):
    env = make_env(tmp_path)
    path = env.repo / REPORT
    path.write_text(path.read_text(encoding="utf-8").replace(env.candidate, OTHER), encoding="utf-8")
    runs = env.runs("runs_success.json", tmp_path)
    code, out, _ = run_cli(env, runs, capsys)
    assert code == 3 and "CANDIDATE_UNREACHABLE" in detail(out)["reasons"]


def test_non_complete_report_is_open(tmp_path, capsys):
    env = make_env(tmp_path, status="PARTIAL")
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "REPORT_NOT_COMPLETE" in detail(out)["reasons"]


def test_require_workflow_override(tmp_path, capsys):
    env = make_env(tmp_path)
    runs = env.runs("runs_success.json", tmp_path)
    code, out, _ = run_cli(env, runs, capsys, "--require-workflow", "Regression gate")
    assert code == 0
    code, out, _ = run_cli(env, runs, capsys, "--require-workflow", "Nightly")
    assert code == 2 and "CI_MISSING:Nightly" in detail(out)["reasons"]


def test_invalid_contract_exits_1(tmp_path, capsys):
    env = make_env(tmp_path)
    (env.repo / REPORT).write_text("not a report\n", encoding="utf-8")
    code, _, err = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 1 and "[ERROR]" in err


def test_bad_arguments_and_bad_json_exit_1(tmp_path, capsys):
    env = make_env(tmp_path)
    assert acc.main(["--bogus"]) == 1
    capsys.readouterr()
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    code, _, _ = run_cli(env, bad, capsys)
    assert code == 1


def test_unknown_target_exits_1(tmp_path, capsys):
    env = make_env(tmp_path)
    code, _, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys, "--target", "nope/branch")
    assert code == 1


def test_default_uses_gh_via_subprocess_without_shell(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path)
    runs = env.runs("runs_success.json", tmp_path).read_text(encoding="utf-8")
    seen = {}

    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[0] != "gh":
            return real_run(cmd, **kwargs)
        seen["cmd"], seen["kwargs"] = cmd, kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout=runs, stderr="")

    monkeypatch.setattr(acc.subprocess, "run", fake_run)
    code = acc.main(["--repo", str(env.repo), REPORT, "--target", "HEAD"])
    capsys.readouterr()
    assert code == 0
    assert seen["cmd"][:5] == ["gh", "run", "list", "--commit", env.candidate]
    assert "--limit" in seen["cmd"] and "50" in seen["cmd"]
    assert not seen["kwargs"].get("shell")


def test_idempotent_and_writes_nothing(tmp_path, capsys):
    env = make_env(tmp_path)
    runs = env.runs("runs_success.json", tmp_path)

    def snapshot():
        return (
            git(env.repo, "status", "--porcelain", "--ignored"),
            git(env.repo, "rev-parse", "HEAD"),
            {
                p.relative_to(env.repo).as_posix(): p.read_bytes()
                for p in env.repo.rglob("*")
                if p.is_file() and ".git" not in p.relative_to(env.repo).parts
            },
        )

    before = snapshot()
    first = run_cli(env, runs, capsys)
    second = run_cli(env, runs, capsys)
    assert first == second
    assert snapshot() == before


@pytest.mark.parametrize("name", ["runs_success.json", "runs_pending.json", "runs_failure.json"])
def test_fixtures_are_valid_json(name):
    json.loads((FIX / name).read_text(encoding="utf-8").replace("{CAND}", OTHER))
