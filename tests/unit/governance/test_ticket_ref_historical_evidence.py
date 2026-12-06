# © Artur Czarnecki. All rights reserved.

"""Commit-Ref gate historical evidence (T-IGX-172-A): exact full SHAs read from the trusted ref only."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from scripts.governance import verify_commit_ticket_refs as refs

EVIDENCE = refs.HISTORICAL_EVIDENCE_PATH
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


def _commit(root: Path, files: dict[str, str], message: str) -> str:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def _evidence(*shas: str) -> str:
    return json.dumps(
        {
            "schema": refs.HISTORICAL_EVIDENCE_SCHEMA,
            "kind": refs.HISTORICAL_EVIDENCE_KIND,
            "entries": [{"sha": sha} for sha in shas],
        }
    )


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
    return root


def _args(*extra: str) -> list[str]:
    return ["--mode", "range", "--rev-range", "main..HEAD", *extra]


def _trust_head(root: Path) -> None:
    """Point the trusted ref (origin/development) at the current HEAD."""

    _git(root, "update-ref", refs.TRUSTED_EVIDENCE_REF, "HEAD")


def test_listed_sha_without_ref_passes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    listed = _commit(repo, {"scripts/x.py": "x = 1\n"}, "historical product commit without a trailer")
    _commit(repo, {EVIDENCE: _evidence(listed)}, "evidence list")
    _trust_head(repo)
    assert refs.main(_args("--ci")) == 0
    assert refs.main(_args()) == 0
    assert f"[INFO] historical Ref evidence: {listed}" in capsys.readouterr().out


def test_unlisted_sha_without_ref_fails(repo: Path) -> None:
    listed = _commit(repo, {"scripts/x.py": "x = 1\n"}, "historical product commit without a trailer")
    _commit(repo, {EVIDENCE: _evidence(listed)}, "evidence list")
    _commit(repo, {"scripts/y.py": "y = 1\n"}, "new product commit without a trailer")
    _trust_head(repo)
    assert refs.main(_args("--ci")) == 1
    assert refs.main(_args()) == 1


def test_list_present_only_at_the_pr_head_is_ignored(repo: Path) -> None:
    listed = _commit(repo, {"scripts/x.py": "x = 1\n"}, "product commit without a trailer")
    _commit(repo, {EVIDENCE: _evidence(listed)}, "evidence list added by the PR head")
    # No origin/development: the trusted ref is merge-base(main, HEAD), which has no list.
    assert refs.load_historical_evidence("main..HEAD") == frozenset()
    assert refs.main(_args("--ci")) == 1
    # origin/development that is not an ancestor of HEAD is not trusted either.
    _git(repo, "update-ref", refs.TRUSTED_EVIDENCE_REF, "main")
    _git(repo, "checkout", "-q", "-b", "other", "main")
    _commit(repo, {"README.md": "diverged\n"}, "diverged trusted ref")
    _git(repo, "update-ref", refs.TRUSTED_EVIDENCE_REF, "HEAD")
    _git(repo, "checkout", "-q", "feature")
    assert refs.main(_args("--ci")) == 1


@pytest.mark.parametrize("entry_of", [lambda sha: sha[:12], lambda sha: f"{sha}..{sha}", lambda sha: sha.upper()])
def test_prefix_or_range_entry_is_rejected(repo: Path, entry_of: Callable[[str], str]) -> None:
    listed = _commit(
        repo, {"scripts/x.py": "x = 1\n"}, "product commit with a trailer\n\nRef: governance/tickets/T-IGX-900-A.md"
    )
    _commit(repo, {EVIDENCE: _evidence(entry_of(listed))}, "malformed evidence list")
    _trust_head(repo)
    with pytest.raises(refs.HistoricalEvidenceError):
        refs.load_historical_evidence("main..HEAD")
    assert refs.main(_args("--ci")) == 1  # fail-closed even though every commit carries a valid Ref
    assert refs.main(_args()) == 0  # default mode warns and applies no evidence


def test_listed_sha_only_skips_that_exact_commit_not_a_prefix_match(repo: Path) -> None:
    other = _commit(repo, {"scripts/x.py": "x = 1\n"}, "product commit without a trailer")
    fake = ("0" if other[0] != "0" else "1") + other[1:]
    _commit(repo, {EVIDENCE: _evidence(fake)}, "evidence list naming another sha")
    _trust_head(repo)
    assert refs.main(_args("--ci")) == 1


def test_tag_named_origin_development_cannot_shadow_the_trusted_ref(repo: Path) -> None:
    listed = _commit(repo, {"scripts/x.py": "x = 1\n"}, "historical product commit without a trailer")
    _commit(repo, {EVIDENCE: _evidence(listed)}, "trusted evidence list")
    _trust_head(repo)
    unlisted = _commit(repo, {"scripts/y.py": "y = 1\n"}, "new product commit without a trailer")
    _commit(repo, {EVIDENCE: _evidence(listed, unlisted)}, "PR widens the list")
    _git(repo, "tag", "origin/development", "HEAD")  # PR-controlled tag with the short name of the trusted ref
    assert refs.load_historical_evidence("main..HEAD") == frozenset({listed})
    assert refs.main(_args("--ci")) == 1


def test_tag_shadow_without_a_remote_ref_gives_no_evidence(repo: Path) -> None:
    pr_commit = _commit(repo, {"scripts/x.py": "x = 1\n"}, "PR product commit without a trailer")
    _commit(repo, {EVIDENCE: _evidence(pr_commit)}, "PR adds its own list")
    _git(repo, "tag", "origin/development", "HEAD")
    assert refs.load_historical_evidence("main..HEAD") == frozenset()
    assert refs.main(_args("--ci")) == 1


def test_pr_head_extension_of_the_trusted_list_is_ignored(repo: Path) -> None:
    a_sha = _commit(repo, {"scripts/a.py": "a = 1\n"}, "historical commit A without a trailer")
    _commit(repo, {EVIDENCE: _evidence(a_sha)}, "trusted evidence list {A}")
    _trust_head(repo)
    b_sha = _commit(repo, {"scripts/b.py": "b = 1\n"}, "commit B without a trailer")
    _commit(repo, {EVIDENCE: _evidence(a_sha, b_sha)}, "PR head extends the list to {A, B}")
    historical = refs.load_historical_evidence("main..HEAD")
    assert historical == frozenset({a_sha})
    errors = refs.verify_range("main..HEAD", refs.load_config(), strict=True, historical=historical)
    assert len(errors) == 1
    assert errors[0].startswith(f"{b_sha[:12]}: missing or invalid ticket Ref line")
    assert refs.main(_args("--ci")) == 1


def test_no_trusted_ref_keeps_every_commit_strict(repo: Path) -> None:
    listed = _commit(repo, {"scripts/x.py": "x = 1\n"}, "product commit without a trailer")
    _commit(repo, {EVIDENCE: _evidence(listed)}, "evidence list")
    # No origin/development and a range without a base: there is no trusted ref at all.
    assert refs.trusted_evidence_ref("HEAD") is None
    assert refs.load_historical_evidence("HEAD") == frozenset()
    assert refs.main(["--mode", "range", "--rev-range", "HEAD", "--ci"]) == 1
