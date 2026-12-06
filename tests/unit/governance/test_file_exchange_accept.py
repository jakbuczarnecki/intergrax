# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.governance import file_exchange_accept as acc

FIX = Path(__file__).parent / "fixtures" / "file_exchange_accept"
DIR = "coordination/arch-freeze/0001-proof"
REPORT = f"{DIR}/REPORT.md"
SPEC = f"{DIR}/SPEC.md"
OTHER = "a" * 40
RUN_KEYS = {
    "databaseId",
    "headSha",
    "status",
    "conclusion",
    "workflowName",
    "event",
    "attempt",
    "updatedAt",
    "url",
}


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@example.invalid", *args],
        text=True,
        encoding="utf-8",
    ).strip()


class Env:
    repo: Path
    baseline: str
    spec_commit: str
    candidate: str
    publication: str
    mid: str
    side: str

    def runs(self, name: str, tmp: Path, text_edit=lambda t: t) -> Path:
        text = (
            (FIX / name)
            .read_text(encoding="utf-8")
            .replace("{CAND}", self.candidate)
            .replace("{P}", self.publication)
            .replace("{OTHER}", OTHER)
        )
        path = tmp / f"{name}"
        path.write_text(text_edit(text), encoding="utf-8")
        return path


def make_env(
    tmp_path: Path,
    monkeypatch,
    status: str = "COMPLETE",
    on_target: bool = True,
    between: str = "",
    commit_report: bool = True,
    side_report: bool = False,
    activation: bool = True,
    spec_edit=lambda t: t,
    report_edit=lambda t: t,
    cand_override: str | None = None,
    tree_override: str | None = None,
    spec_commit_override: str | None = None,
    candidate_changes_product: bool = True,
) -> Env:
    repo = tmp_path / "repo"
    repo.mkdir()
    env = Env()
    env.repo = repo
    git(repo, "init", "-q")
    (repo / "product.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "baseline")
    env.baseline = git(repo, "rev-parse", "HEAD")
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    (repo / DIR).mkdir(parents=True)
    spec = (FIX / "spec.md").read_text(encoding="utf-8").replace("{BASELINE}", env.baseline).replace("{TREE}", tree)
    (repo / SPEC).write_text(spec_edit(spec), encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "spec")
    env.spec_commit = git(repo, "rev-parse", "HEAD")
    if candidate_changes_product:
        (repo / "product.py").write_text("x = 2\n", encoding="utf-8")
    git(repo, "commit", "-qam", "candidate", "--allow-empty")
    env.candidate = git(repo, "rev-parse", "HEAD")
    ctree = git(repo, "rev-parse", "HEAD^{tree}")
    for step in filter(None, between.split(",")):
        if step == "coord":
            (repo / "coordination" / "arch-freeze" / "note.md").write_text("n\n", encoding="utf-8")
        else:
            (repo / "product.py").write_text("x = 3\n", encoding="utf-8")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", f"between {step}")
        env.mid = git(repo, "rev-parse", "HEAD")
    if side_report:
        git(repo, "checkout", "-q", "--detach", env.spec_commit)
    report = (
        (FIX / "exec_REPORT.md")
        .read_text(encoding="utf-8")
        .replace("{STATUS}", status)
        .replace("{SPEC_COMMIT}", spec_commit_override or env.spec_commit)
        .replace("{CAND}", cand_override or env.candidate)
        .replace("{TREE}", tree_override or ctree)
    )
    (repo / REPORT).write_text(report_edit(report), encoding="utf-8")
    if commit_report:
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "report")
    env.publication = git(repo, "rev-parse", "HEAD")
    target = env.publication if on_target else env.baseline
    git(repo, "update-ref", "refs/remotes/origin/development", target)
    if activation:
        monkeypatch.setattr(acc.fxc, "CONTRACT_1_5_ACTIVATION", env.baseline)
    return env


def run_cli(env: Env, runs: Path, capsys, *extra: str):
    code = acc.main(["--repo", str(env.repo), REPORT, "--runs-json", str(runs), "--json", *extra])
    out = capsys.readouterr()
    return code, out.out, out.err


def verdict(out: str) -> str:
    return out.splitlines()[0].split(":")[0]


def detail(out: str) -> dict:
    return json.loads(out[out.index("{") :])


def write_runs(tmp: Path, rows: list[dict], name: str = "inline.json") -> Path:
    path = tmp / name
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def test_accepted_two_commit_flow(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    assert env.publication != env.candidate
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"
    d = detail(out)
    assert d["post_gates_settled"] == ["file-exchange-ci"]
    assert d["report_commit"] == env.publication
    assert "ACCEPTANCE_RECORD: RW_PLAN.md FRZ-FRZ-01 row" in out


def test_accepted_combined_push_regression_ran_on_report_commit(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    code, out, _ = run_cli(env, env.runs("runs_combined.json", tmp_path), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"
    assert env.publication in detail(out)["evidence_commits"]


def test_coordination_only_commit_between_is_evidence(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, between="coord")
    runs = env.runs("runs_success.json", tmp_path, lambda t: t.replace(env.candidate, env.mid))
    code, out, _ = run_cli(env, runs, capsys)
    assert code == 0
    assert set(detail(out)["evidence_commits"]) == {env.candidate, env.mid, env.publication}


def test_product_commit_between_candidate_and_report_is_open(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, between="product")
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and verdict(out) == "OPEN"
    reasons = detail(out)["reasons"]
    assert "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in reasons
    assert detail(out)["evidence_commits"] == [env.candidate]
    # A Regression gate run on the report commit tests a different product tree: it does not count.
    code, out, _ = run_cli(env, env.runs("runs_combined.json", tmp_path), capsys)
    assert code == 2 and "CI_MISSING:Regression gate" in detail(out)["reasons"]


def test_file_exchange_missing_on_report_commit_is_open(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    code, out, _ = run_cli(env, env.runs("runs_no_file_exchange.json", tmp_path), capsys)
    assert code == 2 and "CI_MISSING:File Exchange" in detail(out)["reasons"]
    on_candidate = env.runs("runs_success.json", tmp_path, lambda t: t.replace(env.publication, env.candidate))
    code, out, _ = run_cli(env, on_candidate, capsys)
    assert code == 2 and "CI_MISSING:File Exchange" in detail(out)["reasons"]


def test_t16_red_post_ci_prevents_acceptance(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    code, out, _ = run_cli(env, env.runs("runs_failure.json", tmp_path), capsys)
    assert code == 3 and verdict(out) == "RECOVERY"
    reasons = detail(out)["reasons"]
    assert "CI_FAILURE:Regression gate" in reasons
    assert "REPORT_COMPLETE_CONTRADICTED_BY_CI" in reasons


def test_t17_pending_missing_cannot_pass(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    code, out, _ = run_cli(env, env.runs("runs_pending.json", tmp_path), capsys)
    assert code == 2 and verdict(out) == "OPEN"
    assert "CI_PENDING:File Exchange" in detail(out)["reasons"]
    assert any(r.startswith("POST_GATE_PENDING") for r in detail(out)["reasons"])

    only_regression = env.runs("runs_success.json", tmp_path, lambda t: t.replace("File Exchange", "Other"))
    code, out, _ = run_cli(env, only_regression, capsys)
    assert code == 2 and "CI_MISSING:File Exchange" in detail(out)["reasons"]

    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 0


@pytest.mark.parametrize("conclusion", ["cancelled", "startup_failure", "skipped", "neutral", "stale"])
def test_non_run_conclusions_require_rerun_not_recovery(tmp_path, capsys, monkeypatch, conclusion):
    env = make_env(tmp_path, monkeypatch)
    runs = env.runs("runs_cancelled.json", tmp_path, lambda t: t.replace("cancelled", conclusion))
    code, out, _ = run_cli(env, runs, capsys)
    assert code == 2 and verdict(out) == "OPEN"
    assert "CI_RERUN_REQUIRED:Regression gate" in detail(out)["reasons"]


def test_t20_duplicate_observations_reconciled_once(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    single = env.runs("runs_success.json", tmp_path)
    rows = json.loads(single.read_text(encoding="utf-8"))
    dup = write_runs(tmp_path, rows + rows + rows[:1], "dup.json")
    c1, o1, _ = run_cli(env, single, capsys)
    c2, o2, _ = run_cli(env, dup, capsys)
    assert (c1, c2) == (0, 0)
    assert detail(o1) == detail(o2)
    assert o1 == o2


def test_run_on_other_sha_ignored(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    code, out, _ = run_cli(env, env.runs("runs_other_sha.json", tmp_path), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"


def test_only_other_sha_runs_is_open(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    runs = env.runs("runs_success.json", tmp_path, lambda t: t.replace(env.candidate, OTHER))
    code, out, _ = run_cli(env, runs, capsys)
    assert code == 2 and "CI_MISSING:Regression gate" in detail(out)["reasons"]


def test_pull_request_runs_never_count(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    runs = env.runs("runs_pull_request.json", tmp_path)
    code, out, _ = run_cli(env, runs, capsys)
    assert code == 2 and "CI_MISSING:Regression gate" in detail(out)["reasons"]
    code, out, _ = run_cli(env, runs, capsys, "--allow-dispatch")
    assert code == 2


def test_dispatch_counts_only_with_flag(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    runs = env.runs("runs_dispatch.json", tmp_path)
    code, out, _ = run_cli(env, runs, capsys)
    assert code == 2 and "CI_MISSING:Regression gate" in detail(out)["reasons"]
    code, out, _ = run_cli(env, runs, capsys, "--allow-dispatch")
    assert code == 0


def test_latest_attempt_wins_both_directions(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    code, out, _ = run_cli(env, env.runs("runs_rerun_success.json", tmp_path), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"
    code, out, _ = run_cli(env, env.runs("runs_rerun_failure.json", tmp_path), capsys)
    assert code == 3 and verdict(out) == "RECOVERY"
    assert "REPORT_COMPLETE_CONTRADICTED_BY_CI" in detail(out)["reasons"]


def test_updated_at_orders_before_database_id(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    rows = json.loads(env.runs("runs_rerun_success.json", tmp_path).read_text(encoding="utf-8"))
    for row in rows:
        if row["databaseId"] == 13:  # higher id but older update than the failure: failure is the latest
            row["updatedAt"] = "2026-12-01T09:00:00Z"
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 3 and "CI_FAILURE:Regression gate" in detail(out)["reasons"]


def test_newer_failure_on_evidence_sha_than_success_is_recovery(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, between="coord")
    rows = json.loads(env.runs("runs_success.json", tmp_path).read_text(encoding="utf-8"))
    for row in rows:
        if row["workflowName"] == "Regression gate":
            row["updatedAt"] = "2026-12-01T10:30:00Z"
    failed = {
        **rows[1],
        "databaseId": 5,
        "headSha": env.mid,
        "conclusion": "failure",
        "updatedAt": "2026-12-01T11:00:00Z",
    }
    code, out, _ = run_cli(env, write_runs(tmp_path, [*rows, failed]), capsys)
    assert code == 3 and "REPORT_COMPLETE_CONTRADICTED_BY_CI" in detail(out)["reasons"]
    older = {**failed, "updatedAt": "2026-12-01T10:00:00Z"}
    code, out, _ = run_cli(env, write_runs(tmp_path, [*rows, older]), capsys)
    assert code == 0


def test_unsettled_post_gate_is_open(tmp_path, capsys, monkeypatch):
    env = make_env(
        tmp_path,
        monkeypatch,
        spec_edit=lambda t: t.replace("file-exchange-ci:post", "file-exchange-ci:post; other-signoff:post"),
        report_edit=lambda t: t.replace(
            '"file-exchange-ci": {"status": "PENDING"}',
            '"file-exchange-ci": {"status": "PENDING"}, "other-signoff": {"status": "PENDING"}',
        ),
    )
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and verdict(out) == "OPEN"
    assert "POST_GATE_UNSETTLED:other-signoff" in detail(out)["reasons"]


def test_receipt_tree_mismatch_is_recovery(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, tree_override=OTHER)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 3 and "RECEIPT_TREE_MISMATCH" in detail(out)["reasons"]


def test_receipt_spec_commit_mismatch_is_recovery(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, spec_commit_override=OTHER)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 3 and "RECEIPT_SPEC_COMMIT_MISMATCH" in detail(out)["reasons"]


def test_candidate_not_fetched_is_open(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, cand_override=OTHER)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and verdict(out) == "OPEN"
    assert "CANDIDATE_NOT_FETCHED" in detail(out)["reasons"]


def test_candidate_not_ancestor_of_report_commit_is_open(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, side_report=True)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "CANDIDATE_NOT_ON_TARGET" in detail(out)["reasons"]


def test_report_not_on_target_is_open(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, on_target=False)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and detail(out)["reasons"] == ["REPORT_NOT_PUBLISHED"]


def test_custom_target(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, on_target=False)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys, "--target", "HEAD")
    assert code == 0


def test_uncommitted_report_is_not_accepted(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, commit_report=False)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and detail(out)["reasons"] == ["REPORT_NOT_PUBLISHED"]


def test_edited_working_tree_report_is_not_read(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, status="PARTIAL")
    path = env.repo / REPORT
    path.write_text(path.read_text(encoding="utf-8").replace("PARTIAL", "COMPLETE"), encoding="utf-8")
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "REPORT_NOT_COMPLETE" in detail(out)["reasons"]


def test_legacy_artifact_exits_1(tmp_path, capsys, monkeypatch):
    env = make_env(
        tmp_path,
        monkeypatch,
        spec_edit=lambda t: t.replace("Template version: 1.5.", "Template version: 1.4.2."),
        activation=False,
    )
    code, _, err = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 1
    assert "legacy artifact: acceptance reconcile requires File Exchange 1.5" in err


def test_header_claiming_1_5_before_activation_is_rejected_like_checker(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, activation=False)
    code, _, err = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 1 and "SPEC declares contract 1.5 without activation ancestry" in err
    # Activation that is not an ancestor of the SPEC introducing commit gives the same rejection.
    monkeypatch.setattr(acc.fxc, "CONTRACT_1_5_ACTIVATION", env.candidate)
    code, _, err = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 1 and "without activation ancestry" in err


def test_non_complete_report_is_open(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, status="PARTIAL")
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "REPORT_NOT_COMPLETE" in detail(out)["reasons"]


def test_require_workflow_override(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    runs = env.runs("runs_success.json", tmp_path)
    both = ("--require-workflow", "Regression gate", "--require-workflow", "File Exchange")
    code, out, _ = run_cli(env, runs, capsys, *both)
    assert code == 0
    # The post gate names File Exchange; without that workflow required it is not CI-settled.
    code, out, _ = run_cli(env, runs, capsys, "--require-workflow", "Regression gate")
    assert code == 2 and "POST_GATE_UNSETTLED:file-exchange-ci" in detail(out)["reasons"]
    code, out, _ = run_cli(env, runs, capsys, "--require-workflow", "Nightly")
    assert code == 2 and "CI_MISSING:Nightly" in detail(out)["reasons"]


def test_invalid_contract_exits_1(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, report_edit=lambda t: "not a report\n")
    code, _, err = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 1 and "[ERROR]" in err


def test_bad_arguments_and_bad_json_exit_1(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    assert acc.main(["--bogus"]) == 1
    capsys.readouterr()
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    code, _, _ = run_cli(env, bad, capsys)
    assert code == 1


def test_unknown_target_exits_1(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    code, _, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys, "--target", "nope/branch")
    assert code == 1


def test_default_uses_gh_per_evidence_sha_without_shell(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, between="coord")
    rows = json.loads(env.runs("runs_success.json", tmp_path).read_text(encoding="utf-8"))
    seen = []
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[0] != "gh":
            return real_run(cmd, **kwargs)
        seen.append((cmd, kwargs))
        mine = [r for r in rows if r["headSha"] == cmd[4]]
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(mine), stderr="")

    monkeypatch.setattr(acc.subprocess, "run", fake_run)
    code = acc.main(["--repo", str(env.repo), REPORT, "--target", "HEAD"])
    capsys.readouterr()
    assert code == 0
    assert {c[4] for c, _ in seen} == {env.candidate, env.mid, env.publication}
    for cmd, kwargs in seen:
        assert cmd[:4] == ["gh", "run", "list", "--commit"]
        assert "--limit" in cmd and "50" in cmd
        assert acc.RUN_FIELDS in cmd
        assert not kwargs.get("shell")


def test_idempotent_and_writes_nothing(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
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


def merged_env(tmp_path: Path, monkeypatch, foreign=None, spec_edit=lambda t: t, **kwargs) -> Env:
    """Report lands through a merge commit; `foreign` is a commit made on the target after the candidate."""
    env = make_env(tmp_path, monkeypatch, commit_report=False, spec_edit=spec_edit, **kwargs)
    repo = env.repo
    main = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "side")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "report on pr branch")
    env.side = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", main)
    if foreign is not None:
        foreign(repo)
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "foreign")
        env.mid = git(repo, "rev-parse", "HEAD")
    git(repo, "merge", "-q", "--no-ff", "-m", "merge pr", "side")
    env.publication = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/remotes/origin/development", env.publication)
    return env


def _foreign_file(name: str, text: str = "y\n"):
    def make(repo: Path) -> None:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")

    return make


def _verified(value: str):
    return lambda t: t.replace("- New files: NONE", f"- New files: NONE\n- Verified product paths: {value}")


def test_merge_commit_report_resolves_publication_to_merge_commit(tmp_path, capsys, monkeypatch):
    env = merged_env(tmp_path, monkeypatch)
    assert env.publication != env.side
    runs = env.runs("runs_success.json", tmp_path)  # File Exchange push run is on the merge commit
    code, out, _ = run_cli(env, runs, capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"
    assert detail(out)["report_commit"] == env.publication
    on_side = env.runs("runs_success.json", tmp_path, lambda t: t.replace(env.publication, env.side))
    code, out, _ = run_cli(env, on_side, capsys)
    assert code == 2 and "CI_MISSING:File Exchange" in detail(out)["reasons"]


def test_foreign_change_outside_protected_paths_is_still_evidence(tmp_path, capsys, monkeypatch):
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file("other/unrelated.txt"), spec_edit=_verified("lib/"))
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"
    assert env.publication in detail(out)["evidence_commits"]


@pytest.mark.parametrize(
    ("field", "foreign_path"),
    [
        (None, "product.py"),  # baseline-diff derivation: the candidate changed product.py
        ("lib/", "lib/deep/mod.py"),  # directory prefix
        ("lib/a.py, lib/b.py", "lib/b.py"),  # exact entry in the field
    ],
)
def test_foreign_change_to_protected_path_is_open(tmp_path, capsys, monkeypatch, field, foreign_path):
    edit = _verified(field) if field else (lambda t: t)
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file(foreign_path, "z = 9\n"), spec_edit=edit)
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and verdict(out) == "OPEN"
    assert "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in detail(out)["reasons"]
    assert env.publication not in detail(out)["evidence_commits"]


def test_rename_away_from_protected_path_is_detected(tmp_path, capsys, monkeypatch):
    def rename(repo: Path) -> None:
        git(repo, "mv", "product.py", "moved.py")

    env = merged_env(tmp_path, monkeypatch, foreign=rename, spec_edit=_verified("product.py"))
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in detail(out)["reasons"]


def test_empty_protected_set_does_not_widen_to_everything(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    spec = git(env.repo, "show", f"{env.publication}:{SPEC}")
    assert acc.protected_paths(env.repo, spec, env.baseline) == set()  # candidate == baseline: nothing derived
    assert acc.protected_paths(env.repo, spec, env.candidate) == {"product.py", *acc.CI_DEFINING_PATHS}


def test_empty_protected_set_keeps_coordination_only_rule(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, between="product")
    monkeypatch.setattr(acc, "protected_paths", lambda *_a, **_k: set())
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in detail(out)["reasons"]


@pytest.mark.parametrize(
    "value",
    [
        "../x",
        "/abs/x",
        "C:/x",
        "*",
        "lib/*.py",
        "a,,b",
        ".",
        "NONE",
        "",
        "a" + chr(92) + "b",
        "./x",
        "a//b",
        "a/./b",
        "lib/.",
    ],
)
def test_malformed_verified_product_paths_is_invalid_input(tmp_path, capsys, monkeypatch, value):
    env = make_env(tmp_path, monkeypatch, spec_edit=_verified(value))
    code, _out, err = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 1, err


def test_malformed_product_write_paths_is_invalid_input(tmp_path, capsys, monkeypatch):
    def edit(t: str) -> str:
        return t.replace("Product write paths: NONE", "Product write paths: ../x")

    env = make_env(tmp_path, monkeypatch, spec_edit=edit)
    code, _out, err = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 1, err


@pytest.mark.parametrize(
    "path", ["tests/unit/test_x.py", ".github/workflows/w.yml", "pyproject.toml", "uv.lock", "sub/conftest.py"]
)
def test_ci_defining_paths_are_always_protected(tmp_path, capsys, monkeypatch, path):
    # T-IGX-146-A: a foreign CI-only change no longer voids by itself; without a green Regression gate on P's
    # CI content it still stays OPEN and P is not evidence. Trust anchors (e.g. workflow files) still void.
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file(path), spec_edit=_verified("lib/"))
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    reason = (
        "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT"
        if acc.is_trust_anchor(path)
        else "FOREIGN_CI_CHANGE_GATE_NOT_GREEN:Regression gate"
    )
    assert code == 2 and reason in detail(out)["reasons"]
    assert env.publication not in detail(out)["evidence_commits"]


def _gate_rows(env: Env, rows: Sequence[tuple[int, str, str | None, str]]) -> list[dict]:
    base = {"status": "completed", "workflowName": "Regression gate", "event": "push", "attempt": 1, "url": "u"}
    out = [
        {**base, "databaseId": i, "headSha": sha, "conclusion": concl, "updatedAt": stamp}
        for i, sha, concl, stamp in rows
    ]
    out.append(
        {
            **base,
            "databaseId": 99,
            "headSha": env.publication,
            "conclusion": "success",
            "workflowName": "File Exchange",
            "updatedAt": "2026-12-01T12:00:00Z",
        }
    )
    return out


def test_wider_evidence_success_cannot_hide_candidate_failure(tmp_path, capsys, monkeypatch):
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file("other/unrelated.txt"), spec_edit=_verified("lib/"))
    rows = _gate_rows(
        env,
        [(1, env.candidate, "failure", "2026-12-01T10:00:00Z"), (2, env.mid, "success", "2026-12-01T11:00:00Z")],
    )
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 3 and verdict(out) == "RECOVERY"
    assert "CI_FAILURE:Regression gate" in detail(out)["reasons"]


@pytest.mark.parametrize("status,conclusion", [("in_progress", ""), ("completed", "cancelled")])
def test_unfinished_candidate_run_cannot_be_hidden_by_foreign_success(
    tmp_path, capsys, monkeypatch, status, conclusion
):
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file("other/unrelated.txt"), spec_edit=_verified("lib/"))
    rows = _gate_rows(
        env,
        [
            (1, env.candidate, conclusion or None, "2026-12-01T10:00:00Z"),
            (2, env.mid, "success", "2026-12-01T11:00:00Z"),
        ],
    )
    rows[0]["status"] = status
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code in (2, 3) and verdict(out) != "ACCEPTED"


@pytest.mark.parametrize(
    "path", ["scripts/ci/run_regression_gate_ci.py", "scripts/governance/x.py", "scripts/gates/g.py"]
)
def test_ci_script_paths_are_protected(tmp_path, capsys, monkeypatch, path):
    # T-IGX-146-A: see test_ci_defining_paths_are_always_protected; all of scripts/ci/ is a trust anchor
    # (D-2 stricter variant), so a foreign change to it still voids as before.
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file(path), spec_edit=_verified("lib/"))
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    anchor = acc.is_trust_anchor(path)
    reason = (
        "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" if anchor else "FOREIGN_CI_CHANGE_GATE_NOT_GREEN:Regression gate"
    )
    assert code == 2 and reason in detail(out)["reasons"]
    assert env.publication not in detail(out)["evidence_commits"]


def test_directory_entry_without_trailing_slash_covers_children(tmp_path, capsys, monkeypatch):
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file("lib/sub/m.py"), spec_edit=_verified("lib"))
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in detail(out)["reasons"]


def test_quoted_names_are_matched_literally(tmp_path, capsys, monkeypatch):
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file("lib/zażółć b.py"), spec_edit=_verified("lib/"))
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in detail(out)["reasons"]


def test_product_write_paths_uses_semicolon_fields(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    spec = git(env.repo, "show", f"{env.publication}:{SPEC}").replace(
        "Product write paths: NONE", "Product write paths: a.py;b/"
    )
    assert {"a.py", "b/"} <= acc.protected_paths(env.repo, spec, env.candidate)


def test_wider_evidence_success_counts_when_candidate_has_no_failure(tmp_path, capsys, monkeypatch):
    env = merged_env(tmp_path, monkeypatch, foreign=_foreign_file("other/unrelated.txt"), spec_edit=_verified("lib/"))
    rows = _gate_rows(env, [(2, env.mid, "success", "2026-12-01T11:00:00Z")])
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"


def test_same_tree_rerun_success_supersedes_candidate_failure(tmp_path, capsys, monkeypatch):
    env = make_env(tmp_path, monkeypatch, between="coord")
    rows = _gate_rows(
        env,
        [(1, env.candidate, "failure", "2026-12-01T10:00:00Z"), (2, env.mid, "success", "2026-12-01T11:00:00Z")],
    )
    code, out, _ = run_cli(env, write_runs(tmp_path, rows), capsys)
    assert code == 0 and verdict(out) == "ACCEPTED"


def test_report_only_spec_without_field_is_fail_closed_end_to_end(tmp_path, capsys, monkeypatch):
    """Real REPORT_ONLY SPEC (write paths NONE), candidate tree == baseline tree: foreign product change is blocked."""
    env = merged_env(
        tmp_path, monkeypatch, foreign=_foreign_file("product.py", "x = 9\n"), candidate_changes_product=False
    )
    code, out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 2 and "PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT" in detail(out)["reasons"]


def test_report_only_spec_without_field_accepts_foreign_coordination_change(tmp_path, capsys, monkeypatch):
    env = merged_env(
        tmp_path,
        monkeypatch,
        foreign=_foreign_file("coordination/arch-freeze/n.md"),
        candidate_changes_product=False,
    )
    code, _out, _ = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 0


def test_missing_product_baseline_commit_is_invalid_input(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    spec = git(env.repo, "show", f"{env.publication}:{SPEC}").replace(env.baseline, "b" * 40)
    with pytest.raises(ValueError):
        acc.protected_paths(env.repo, spec, env.candidate)


def test_verified_field_regex_does_not_span_lines(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    spec = git(env.repo, "show", f"{env.publication}:{SPEC}") + "\n-\nVerified product paths: ../x\n"
    assert "product.py" in acc.protected_paths(env.repo, spec, env.candidate)  # field ignored, no error


def test_duplicate_verified_product_paths_field_is_invalid_input(tmp_path, capsys, monkeypatch):
    edit = lambda t: _verified("lib/")(_verified("src/")(t))  # noqa: E731
    env = make_env(tmp_path, monkeypatch, spec_edit=edit)
    code, _out, err = run_cli(env, env.runs("runs_success.json", tmp_path), capsys)
    assert code == 1, err


@pytest.mark.parametrize("path", sorted(FIX.glob("runs_*.json")), ids=lambda p: p.name)
def test_fixtures_are_valid_json_with_required_keys(path):
    rows = json.loads(path.read_text(encoding="utf-8").replace("{CAND}", OTHER).replace("{P}", OTHER))
    assert isinstance(rows, list) and rows
    for row in rows:
        assert RUN_KEYS <= set(row)
