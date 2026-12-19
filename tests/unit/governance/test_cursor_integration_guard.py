"""T-IGX-058-A: Cursor shell guard covers git/gh global-option and destructive variants."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
GUARD = ROOT / "scripts/hooks/igx_cursor_integration_guard.py"


def _load():
    spec = importlib.util.spec_from_file_location("igx_cursor_integration_guard_test", GUARD)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load()

PUSH_HELPER = ROOT / "scripts/hooks/cursor_development_push.py"


def _load_push():
    spec = importlib.util.spec_from_file_location("cursor_development_push_t", PUSH_HELPER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


push_target_is_allowed_development = _load_push().push_target_is_allowed_development


def _permission(cmd: str) -> str:
    return guard.decide({"command": cmd})["permission"]


@pytest.mark.parametrize(
    "cmd",
    [
        # push and push equivalents, literal and with global options
        "git push origin HEAD",
        "git -C D:/Projekty/_wt/x push origin HEAD",
        'git -C "D:/Projekty/my repo" push',
        "git -C 'D:/x y' push",
        "git --git-dir=D:/x/.git push",
        "git --git-dir D:/x/.git --work-tree D:/x push",
        "git.exe -c core.askPass=x push origin b",
        "GIT.EXE -c http.extraHeader=x push",
        "git.cmd push",
        "git --no-pager push --force-with-lease",
        "git -c a=b -c c=d --no-pager -C x push",
        "& 'C:\\Program Files\\Git\\cmd\\git.exe' -C x push",
        "git status && git -C x push",
        "git status; git push",
        "git -C x send-pack origin refs/heads/b",
        "git http-push https://example.invalid/r b",
        "git subtree push --prefix=docs origin b",
        "git -C x subtree push -P docs origin b",
        # reset --hard
        "git reset --hard origin/development",
        "git -C x reset --hard",
        "git reset -q --hard HEAD~1",
        "git --git-dir=x reset HEAD --hard",
        # force branch deletion
        "git branch -D feat/x",
        "git -C x branch -D feat/x",
        "git branch -rD origin/x",
        "git branch --delete --force feat/x",
        "git branch -d -f feat/x",
        "git branch -df feat/x",
        "git branch --force --delete feat/x",
        "git branch -d --force feat/x",
        # forced worktree removal
        "git worktree remove --force D:/_wt/x",
        "git -C x worktree remove -f D:/_wt/x",
        "git worktree remove D:/_wt/x --force",
        "git worktree remove -ff D:/_wt/x",
        # ref deletion
        "git update-ref -d refs/heads/feat/x",
        "git -C x update-ref --delete refs/heads/feat/x",
        # gh pr create / merge
        "gh pr merge 17 --admin",
        "gh -R owner/repo pr merge 17",
        "gh pr --repo owner/repo merge 17 --squash",
        # gh api mutating
        "gh api repos/a/b/pulls -X POST",
        "gh api -XPOST repos/a/b/pulls",
        "gh api --method=PATCH repos/a/b/pulls/1",
        "gh api --method DELETE repos/a/b/git/refs/heads/x",
        "gh api repos/a/b/pulls -f title=x -f head=b",
        "gh api repos/a/b/issues/1/comments -F body=@x.md",
        "gh api repos/a/b/pulls --raw-field title=x",
        "gh api repos/a/b/pulls --input body.json",
        "gh api graphql -f query='mutation { mergePullRequest(input: {}) { clientMutationId } }'",
        "gh api graphql -F query=@q.graphql",
        "gh api graphql --input q.json",
        "gh pr create --base main",
        "gh.exe pr create -B main",
        "gh pr create --base=master",
    ],
)
def test_guard_denies_variants(cmd: str) -> None:
    assert _permission(cmd) == "deny", cmd


@pytest.mark.parametrize(
    "cmd",
    [
        "git status --short",
        "git -C D:/_wt/x status",
        "git diff --check",
        "git log --oneline -5",
        "git -C x log --grep=push",
        "git show HEAD",
        "git rev-parse HEAD",
        "git add -A",
        'git commit -m "Tighten guard"',
        "git -C x commit -m wip",
        "git merge --no-ff feat/x",
        'git -C D:/_wt/int merge --no-ff -m "merge S1" igx/s1',
        "git worktree list",
        "git worktree remove D:/_wt/x",
        "git branch feat/x",
        "git branch -d feat/x",
        "git branch --delete feat/x",
        "git branch -f feat/x HEAD",
        "git branch --list --format=%(refname)",
        "git reset --soft HEAD~1",
        "git reset HEAD file.py",
        "git update-ref refs/heads/feat/x HEAD",
        "git fetch origin development",
        "gh pr view 17",
        '"C:\\Program Files\\Git\\bin\\git.exe" push origin b',
        'git "push" origin b',
        "git -C x `\npush origin b",
        "gh pr create --base development --fill",
        "gh.exe pr new --fill",
        "git push -u origin claude/cursor-autonomy-parity-22ec96",
        "git -C D:/_wt/x push origin feat/x",
        "gh pr list --state open",
        "gh -R owner/repo pr checks 17",
        "gh api repos/a/b/pulls/17",
        "gh api repos/a/b/pulls -X GET -f state=open",
        "gh api --method GET repos/a/b/pulls -f state=open",
        "gh api graphql -f query='query { viewer { login } }'",
        "python scripts/cursor/igx_integrator.py merge --packet .tmp/proof/packet.json",
        "python scripts/cursor/igx_factory.py integrate --step S1 --run-tests",
        "uv run pytest tests/unit/governance -q",
    ],
)
def test_guard_allows_local_and_read_commands(cmd: str) -> None:
    assert _permission(cmd) == "allow", cmd


def _canonical_wt(slug: str) -> str:
    """Canonical worktree destination for this checkout, built from the real repo root (OS-independent)."""
    layout = guard._layout
    root = layout.git_toplevel(ROOT) or ROOT
    return layout.worktree_destination(root, slug).as_posix()


@pytest.mark.parametrize(
    "template",
    [
        "git worktree add -b feat/x {dest} HEAD",
        "git -C {root} worktree add --detach {dest}",
    ],
)
def test_guard_allows_canonical_worktree_add(template: str) -> None:
    layout = guard._layout
    root = (layout.git_toplevel(ROOT) or ROOT).as_posix()
    cmd = template.format(root=root, dest=_canonical_wt("feat-x"))
    assert guard.decide({"command": cmd, "cwd": str(ROOT)})["permission"] == "allow", cmd


@pytest.mark.parametrize("value", [None, [], {}, {"command": 7}])
def test_guard_fails_closed_on_invalid_payload(value: object) -> None:
    assert guard.decide(value)["permission"] == "deny"


def test_guard_long_flag_list_does_not_backtrack() -> None:
    cmd = "git " + " ".join(f"-c k{i}=v{i} --opt{i}" for i in range(400)) + " status"
    started = time.perf_counter()
    assert _permission(cmd) == "allow"
    assert time.perf_counter() - started < 2.0


def test_guard_cli_contract_stdin_to_json() -> None:
    def run(payload: str) -> dict[str, str]:
        done = subprocess.run(
            [sys.executable, str(GUARD)], input=payload, capture_output=True, text=True, check=True, timeout=30
        )
        return json.loads(done.stdout)

    assert run(json.dumps({"command": "git -C x push"}))["permission"] == "deny"
    assert run(json.dumps({"command": "git -C x status"}))["permission"] == "allow"
    assert run("not json")["permission"] == "deny"


def test_push_target_allows_only_origin_development() -> None:
    assert push_target_is_allowed_development("origin development")
    assert push_target_is_allowed_development("origin HEAD:refs/heads/development")
    assert not push_target_is_allowed_development("origin HEAD")
    assert not push_target_is_allowed_development("origin feature/x")
    assert not push_target_is_allowed_development("origin development --force-with-lease")


@pytest.fixture(autouse=True)
def _skip_push_precheck(monkeypatch):
    monkeypatch.setenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", "1")


@pytest.mark.parametrize(
    "cmd",
    [
        "git push origin development",
        "git -C D:/Projekty/intergrax push origin development",
        "git push origin HEAD:refs/heads/development",
    ],
)
def test_guard_allows_scoped_development_push(cmd: str) -> None:
    assert _permission(cmd) == "allow", cmd


def test_development_push_resolves_shell_cwd_and_explicit_checkout(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(guard, "validate_development_push", lambda root: seen.append(root) or None)
    cwd = tmp_path / "workspace"
    for command, expected in [
        ("git push origin development", cwd),
        ('git -C "checkout with spaces" push origin development', cwd / "checkout with spaces"),
        (f'git -C "{tmp_path}" push origin development', tmp_path),
    ]:
        assert guard.decide({"command": command, "cwd": str(cwd)})["permission"] == "allow"
        assert seen[-1] == expected


def test_development_push_falls_back_to_actual_process_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(guard, "validate_development_push", lambda root: seen.append(root) or None)
    assert _permission("git push origin development") == "allow"
    assert seen == [tmp_path]


@pytest.mark.parametrize(
    "cmd",
    [
        "git -c core.hooksPath=x push origin development",
        "git --git-dir=x --work-tree=y push origin development",
        "git -C x -C y push origin development",
        "git push --no-verify origin development",
        "Set-Location D:/other; git push origin development",
        "git status && git push origin development",
        "git push origin development; git push origin development",
    ],
)
def test_push_rejects_ambiguous_context_or_unapproved_options(monkeypatch, cmd):
    monkeypatch.setattr(
        guard, "validate_development_push", lambda _: pytest.fail("invalid command must not reach preflight")
    )
    assert _permission(cmd) == "deny"


def test_short_head_ref_is_report_only(monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "validate_development_push", lambda _: pytest.fail("product preflight"))
    monkeypatch.setattr(guard, "artifact_kind", lambda _root: "REPORT")
    seen = []
    monkeypatch.setattr(
        guard, "validate_coordination_push", lambda root, artifact="REPORT": seen.append((root, artifact)) or None
    )
    assert guard.decide({"command": "git push origin HEAD:development", "cwd": str(tmp_path)})["permission"] == "allow"
    assert seen == [(tmp_path, "REPORT")]
    monkeypatch.setattr(guard, "artifact_kind", lambda _root: "SPEC")
    assert guard.decide({"command": "git push origin HEAD:development", "cwd": str(tmp_path)})["permission"] == "allow"
    assert seen[-1] == (tmp_path, "SPEC")
    monkeypatch.setattr(guard, "artifact_kind", lambda _root: None)  # product or mixed range
    assert guard.decide({"command": "git push origin HEAD:development", "cwd": str(tmp_path)})["permission"] == "deny"
    monkeypatch.setattr(guard, "artifact_kind", lambda _root: "REPORT")
    monkeypatch.setattr(guard, "validate_coordination_push", lambda _root, artifact="REPORT": "not a report")
    assert guard.decide({"command": "git push origin HEAD:development", "cwd": str(tmp_path)})["permission"] == "deny"


@pytest.mark.parametrize(
    "cmd",
    [
        "git push -u origin development",
        "git push -u origin main",
        "git push -u origin feat/x --force",
        "git push -u origin +feat/x",
        "git push -u origin feat/x:development",
        "git push origin :feat/x",
        "git push --delete origin feat/x",
        "git push -u origin feat/x --no-verify",
        "git push -u origin refs/heads/development",
        "git push -u origin HEAD",
        "git status && git push -u origin feat/x",
        "git -c core.hooksPath=x push -u origin feat/x",
        "gh pr merge 5 --squash",
        "uv run python -m scripts.governance.igx_gov authorize --pr 5",
    ],
)
def test_own_branch_publication_stays_bounded(cmd: str) -> None:
    assert _permission(cmd) == "deny", cmd
