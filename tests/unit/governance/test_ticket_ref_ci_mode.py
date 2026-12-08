# © Artur Czarnecki. All rights reserved.

"""Commit-Ref gate, ``--ci`` mode (EQO-A PT-E02): skip env ignored, git failures and empty ranges are errors."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from scripts.governance import verify_commit_ticket_refs as refs

REF_OK = "Ref: governance/tickets/T-IGX-900-A.md"


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            "-c",
            f"core.hooksPath={root.parent / 'nohooks'}",
            *args,
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _commit(root: Path, files: dict[str, str], message: str) -> None:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (tmp_path / "nohooks").mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, {"README.md": "base\n", "governance/tickets/T-IGX-900-A.md": "# t\n"}, "base")
    _git(root, "checkout", "-q", "-b", "feature")
    monkeypatch.setattr(refs, "_REPO", root)
    monkeypatch.delenv("INTERGRAX_SKIP_TICKET_REF_GATE", raising=False)
    monkeypatch.delenv("PRE_COMMIT_REMOTE_URL", raising=False)
    return root


def _args(*extra: str) -> list[str]:
    return ["--mode", "range", "--rev-range", "main..HEAD", *extra]


def test_product_commit_without_ref_fails_in_ci_mode(repo: Path) -> None:
    _commit(repo, {"scripts/x.py": "x = 1\n"}, "product commit without a trailer")
    assert refs.main(_args("--ci")) == 1


def test_product_commit_with_ref_to_a_tracked_ticket_passes_in_ci_mode(repo: Path) -> None:
    _commit(repo, {"scripts/x.py": "x = 1\n"}, f"product commit\n\n{REF_OK}")
    assert refs.main(_args("--ci")) == 0


def test_ref_to_a_ticket_that_is_not_tracked_fails_in_ci_mode_only(repo: Path) -> None:
    _commit(repo, {"scripts/x.py": "x = 1\n"}, "product commit\n\nRef: governance/tickets/T-IGX-999-Z.md")
    assert refs.main(_args("--ci")) == 1
    assert refs.main(_args()) == 0  # default mode is unchanged: only the shape of the line is checked


def test_skip_env_is_ignored_in_ci_mode(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(repo, {"scripts/x.py": "x = 1\n"}, "product commit without a trailer")
    monkeypatch.setenv("INTERGRAX_SKIP_TICKET_REF_GATE", "1")
    assert refs.main(_args("--ci")) == 1
    assert "IGNORED in --ci mode" in capsys.readouterr().err


def test_skip_env_still_skips_in_default_mode(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _commit(repo, {"scripts/x.py": "x = 1\n"}, "product commit without a trailer")
    monkeypatch.setenv("INTERGRAX_SKIP_TICKET_REF_GATE", "1")
    assert refs.main(_args()) == 0


def test_unreadable_range_is_an_error_in_ci_mode_and_silent_otherwise(repo: Path) -> None:
    argv = ["--mode", "range", "--rev-range", "no-such-base..HEAD"]
    assert refs.main([*argv, "--ci"]) == 1
    assert refs.main(argv) == 0  # documents the unchanged legacy behaviour that CI mode closes


def test_empty_range_argument_is_an_error_in_ci_mode(repo: Path) -> None:
    assert refs.main(["--mode", "range", "--rev-range", "", "--ci"]) == 1
    assert refs.main(["--mode", "range", "--rev-range", ""]) == 0


def test_non_product_commit_needs_no_ref(repo: Path) -> None:
    _commit(repo, {"docs/a.md": "doc\n"}, "docs only")
    assert refs.main(_args("--ci")) == 0


# Push mode (T-IGX-396-A): history already published on the remote integration branch is not re-checked.

_PUSH = ["--mode", "push"]
_STRICT_NOTE = "fetch and retry"
_EXCLUDED_NOTE = "excluding history published on origin development"


def _publish_bad_commit(repo: Path) -> str:
    """Bare ``origin`` whose ``development`` holds a Ref-less product commit that ``feature`` then merges."""

    origin = repo.parent / "origin.git"
    _git(repo, "init", "-q", "--bare", str(origin))
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-q", "origin", "main:development")
    _commit(repo, {"docs/f.md": "f\n"}, "feature work")
    _git(repo, "push", "-q", "-u", "origin", "feature")
    _git(repo, "checkout", "-q", "-b", "development", "main")
    _commit(repo, {"scripts/inherited.py": "x = 1\n"}, "squash commit without a trailer")
    bad = _git(repo, "rev-parse", "HEAD")
    _git(repo, "push", "-q", "origin", "development")
    _git(repo, "checkout", "-q", "feature")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge development", "development")
    return bad


def test_push_passes_for_inherited_commit_published_on_remote_development(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = _publish_bad_commit(repo)
    assert refs.main(_PUSH) == 0
    assert f"{_EXCLUDED_NOTE}: {bad}" in capsys.readouterr().out


def test_push_without_upstream_excludes_published_history(repo: Path) -> None:
    _publish_bad_commit(repo)
    _git(repo, "branch", "--unset-upstream")
    _git(repo, "update-ref", "refs/remotes/origin/development", "main")  # stale tracking ref
    assert refs.main(_PUSH) == 0


def test_push_still_fails_for_a_new_commit_without_ref(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = _publish_bad_commit(repo)
    _commit(repo, {"scripts/new.py": "y = 1\n"}, "new product commit without a trailer")
    new = _git(repo, "rev-parse", "HEAD")
    assert refs.main(_PUSH) == 1
    err = capsys.readouterr().err
    assert new[:12] in err
    assert bad[:12] not in err


def test_push_new_merge_commit_touching_product_paths_needs_ref(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _publish_bad_commit(repo)
    _git(repo, "reset", "-q", "--hard", "HEAD^1")
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "development")
    _commit(repo, {"scripts/evil.py": "z = 1\n"}, "merge development with an extra change")
    merge = _git(repo, "rev-parse", "HEAD")
    assert len(_git(repo, "rev-list", "--parents", "-n", "1", "HEAD").split()) == 3
    assert refs.main(_PUSH) == 1
    captured = capsys.readouterr()
    assert merge[:12] in captured.err
    assert _EXCLUDED_NOTE in captured.out


def test_push_ignores_a_locally_moved_tracking_ref_and_replace_refs(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = _publish_bad_commit(repo)
    _commit(repo, {"scripts/new.py": "y = 1\n"}, "new product commit without a trailer")
    new = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/development", "HEAD")
    assert refs.main(_PUSH) == 1
    _git(repo, "replace", published, new)
    assert refs.main(_PUSH) == 1
    assert capsys.readouterr().err.count(new[:12]) == 2


@pytest.mark.parametrize(
    ("upstream", "moved"),
    [
        (None, "refs/remotes/origin/development"),
        ("origin/development", "refs/remotes/origin/development"),
        ("origin/feature", "refs/remotes/origin/feature"),
    ],
)
def test_push_takes_no_exemption_from_a_moved_tracking_ref(
    repo: Path, capsys: pytest.CaptureFixture[str], upstream: str | None, moved: str
) -> None:
    _publish_bad_commit(repo)
    if upstream is None:
        _git(repo, "branch", "--unset-upstream")
    else:
        _git(repo, "branch", f"--set-upstream-to={upstream}")
    _commit(repo, {"scripts/new.py": "y = 1\n"}, "new product commit without a trailer")
    new = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", moved, "HEAD")
    assert refs.main(_PUSH) == 1
    assert new[:12] in capsys.readouterr().err


def test_push_reads_no_historical_evidence_through_a_moved_tracking_ref(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _publish_bad_commit(repo)
    _commit(repo, {"scripts/new.py": "y = 1\n"}, "new product commit without a trailer")
    new = _git(repo, "rev-parse", "HEAD")
    forged = {"schema": refs.HISTORICAL_EVIDENCE_SCHEMA, "kind": refs.HISTORICAL_EVIDENCE_KIND}
    _commit(repo, {refs.HISTORICAL_EVIDENCE_PATH: json.dumps({**forged, "entries": [{"sha": new}]})}, "forged list")
    _git(repo, "update-ref", "refs/remotes/origin/development", "HEAD")
    assert refs.main(_PUSH) == 1
    assert new[:12] in capsys.readouterr().err


def test_push_does_not_exempt_history_that_is_only_on_the_remote_upstream_branch(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _publish_bad_commit(repo)
    _commit(repo, {"scripts/old.py": "y = 1\n"}, "already pushed on the feature branch")
    pushed = _git(repo, "rev-parse", "HEAD")
    _git(repo, "push", "-q", "origin", "feature")
    assert refs.main(_PUSH) == 1
    assert pushed[:12] in capsys.readouterr().err


def test_push_stays_strict_when_the_remote_is_unreachable(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _publish_bad_commit(repo)
    _git(repo, "reset", "-q", "--hard", "HEAD^1")  # nothing wrong on the branch itself
    _git(repo, "remote", "set-url", "origin", str(repo.parent / "missing.git"))
    assert refs.main(_PUSH) == 1
    assert _STRICT_NOTE in capsys.readouterr().err


def test_push_stays_strict_when_the_remote_sha_is_missing_locally(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _publish_bad_commit(repo)
    _git(repo, "reset", "-q", "--hard", "HEAD^1")
    other = repo.parent / "other"
    _git(repo.parent, "clone", "-q", "-b", "development", str(repo.parent / "origin.git"), str(other))
    _commit(other, {"docs/remote_only.md": "r\n"}, "advance development elsewhere")
    _git(other, "push", "-q", "origin", "development")
    assert refs.main(_PUSH) == 1
    assert _STRICT_NOTE in capsys.readouterr().err


@pytest.mark.parametrize("hidden", ["message", "content"])
def test_push_ignores_a_replacement_of_a_new_bad_commit(
    repo: Path, capsys: pytest.CaptureFixture[str], hidden: str
) -> None:
    _publish_bad_commit(repo)
    _commit(repo, {"scripts/new.py": "y = 1\n"}, "new product commit without a trailer")
    new = _git(repo, "rev-parse", "HEAD")
    tree, message = ("HEAD^{tree}", f"clean\n\n{REF_OK}") if hidden == "message" else ("HEAD^^{tree}", "clean")
    _git(repo, "replace", new, _git(repo, "commit-tree", tree, "-p", "HEAD^", "-m", message))
    assert refs.main(_PUSH) == 1
    assert new[:12] in capsys.readouterr().err


def test_push_ignores_a_graft_that_hides_a_new_bad_commit(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _publish_bad_commit(repo)
    base = _git(repo, "rev-parse", "HEAD")
    _commit(repo, {"scripts/new.py": "y = 1\n"}, "new product commit without a trailer")
    new = _git(repo, "rev-parse", "HEAD")
    _commit(repo, {"docs/later.md": "l\n"}, "later docs commit")
    grafts = repo / ".git" / "info" / "grafts"
    grafts.parent.mkdir(exist_ok=True)
    grafts.write_text(f"{_git(repo, 'rev-parse', 'HEAD')} {base}\n", encoding="ascii")
    assert refs.main(_PUSH) == 1
    assert new[:12] in capsys.readouterr().err


def test_push_verifies_against_the_push_url(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = _publish_bad_commit(repo)
    destination = repo.parent / "destination.git"
    _git(repo, "init", "-q", "--bare", str(destination))
    _git(repo, "push", "-q", str(destination), "main:refs/heads/development")
    _git(repo, "remote", "set-url", "--push", "origin", str(destination))
    assert refs.main(_PUSH) == 1
    assert bad[:12] in capsys.readouterr().err


def test_push_fails_closed_when_the_hook_destination_is_not_the_push_url(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _publish_bad_commit(repo)
    monkeypatch.setenv("PRE_COMMIT_REMOTE_URL", str(repo.parent / "elsewhere.git"))
    assert refs.main(_PUSH) == 1
    assert "PRE_COMMIT_REMOTE_URL" in capsys.readouterr().err
    monkeypatch.setenv("PRE_COMMIT_REMOTE_URL", _git(repo, "remote", "get-url", "--push", "origin"))
    assert refs.main(_PUSH) == 0


def test_push_fails_when_git_log_fails(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _publish_bad_commit(repo)
    real = refs._run_git

    def broken_log(*args: str) -> subprocess.CompletedProcess[str]:
        if "--not" in args:
            return subprocess.CompletedProcess(args, 128, "", "boom")
        return real(*args)

    monkeypatch.setattr(refs, "_run_git", broken_log)
    assert refs.main(_PUSH) == 1
    assert "git log failed" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], ["--ci"]])
def test_range_mode_never_excludes_published_history(
    repo: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    _publish_bad_commit(repo)
    assert refs.main(_args(*extra)) == 1
    assert _EXCLUDED_NOTE not in capsys.readouterr().out
