"""Guard parity (T-IGX-100-A W2.2): Cursor, Codex and pre-push share one File Exchange contract.

Covers roadmap T04, T05, T13, T14 and T18 (single host) as far as they are expressible
in the guards' own scope, plus one parity test over the same fixture ranges.

T13 covers product-only versus mixed ranges and bound File Exchange product pushes that require
``independent-pass:pre`` (local guard routes only). Operator server-side git push is not enforced by these hooks.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = "coordination/arch-freeze/0001-demo/SPEC.md"
REPORT = "coordination/arch-freeze/0001-demo/REPORT.md"
PARITY_PRODUCT = "scripts/governance/parity_product.py"
ZERO = "0" * 40
VALID_SPEC = (
    "## Execution Directive\ndo it\n## 1. Identity & References\nx\n## 2. Objective\nx\n"
    "## 3. Implementation\nx\n## 4. Acceptance\nx\n## 5. Constraints & Delivery\nx\n"
)


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cursor = _load("parity_cursor_push", "scripts/hooks/cursor_development_push.py")
codex = _load("parity_codex_guard", ".codex/hooks/igx_codex_guard.py")
gate = _load("parity_run_push_gate", "scripts/ci/run_push_gate.py")
fx = _load("parity_check_file_exchange", "scripts/governance/check_file_exchange.py")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def commit(repo: Path, files: dict[str, str | None], message: str = "step") -> str:
    for rel, text in files.items():
        target = repo / rel
        if text is None:
            git(repo, "rm", "-q", rel)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        git(repo, "add", rel)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "development")
    commit(root, {"scripts/governance/parity_product.py": "x = 1\n", SPEC: "spec\n"}, "base")
    git(root, "update-ref", "refs/remotes/origin/development", "HEAD")
    return root


def _scenarios(repo: Path):
    base = git(repo, "rev-parse", "HEAD")
    out = {}
    out["product_ok"] = (base, commit(repo, {"scripts/governance/parity_product.py": "x = 2\n"}), "PRODUCT", True)
    out["spec_modified"] = (base, commit(repo, {SPEC: "changed\n"}), "PRODUCT", False)
    git(repo, "checkout", "-q", "--detach", out["product_ok"][1])
    mixed_base = out["product_ok"][1]
    commit(repo, {"scripts/governance/parity_product.py": "x = 3\n"})
    out["spec_added_to_product_range"] = (
        mixed_base,
        commit(repo, {"coordination/arch-freeze/0002-x/SPEC.md": "s\n"}),
        "PRODUCT",
        False,
    )
    out["spec_deleted"] = (mixed_base, commit(repo, {SPEC: None}), "PRODUCT", False)
    out["unknown_base"] = ("1" * 40, git(repo, "rev-parse", "HEAD"), "PRODUCT", False)
    out["missing_base"] = (ZERO, git(repo, "rev-parse", "HEAD"), "PRODUCT", False)
    out["foreign_range"] = (git(repo, "rev-parse", "HEAD"), out["product_ok"][1], "PRODUCT", False)
    return out


def _verdicts(repo, base, tip, expect):
    cursor_ok = cursor.range_error(repo, base, tip, expect) is None
    helper = codex._publication_helper()
    codex_ok = helper.range_error(repo, base, tip, expect) is None
    gate_ok = gate.file_exchange_error(repo, [(base, tip)]) is None
    return cursor_ok, codex_ok, gate_ok


def test_parity_same_fixture_ranges_give_identical_verdicts(repo):
    for name, (base, tip, expect, allowed) in _scenarios(repo).items():
        assert _verdicts(repo, base, tip, expect) == (allowed,) * 3, name


def test_t13_product_only_and_exact_push(repo):
    base = git(repo, "rev-parse", "HEAD")
    tip = commit(repo, {"scripts/governance/parity_product.py": "x = 2\n"})
    assert _verdicts(repo, base, tip, "PRODUCT") == (True, True, True)
    mixed = commit(repo, {REPORT.replace("0001-demo", "0003-z"): "r\n", "PARITY_PRODUCT": "x = 4\n"})
    assert _verdicts(repo, tip, mixed, "PRODUCT") == (False, False, False)


def test_t14_hidden_commit_rename_delete_and_foreign_range_denied(repo):
    base = git(repo, "rev-parse", "HEAD")
    commit(repo, {"scripts/governance/parity_product.py": "x = 2\n"}, "visible")
    commit(repo, {SPEC: "rewritten\n"}, "hidden spec rewrite")
    tip = commit(repo, {"scripts/governance/parity_product.py": "x = 3\n"}, "tail")
    assert _verdicts(repo, base, tip, "PRODUCT") == (False, False, False)
    git(repo, "mv", SPEC, "coordination/arch-freeze/0001-demo/OTHER.md")
    git(repo, "commit", "-q", "-m", "rename")
    renamed = git(repo, "rev-parse", "HEAD")
    assert _verdicts(repo, tip, renamed, "PRODUCT") == (False, False, False)
    assert _verdicts(repo, renamed, base, "PRODUCT") == (False, False, False)  # not a fast-forward


def test_t04_t05_product_scope_rejects_overreach_and_protected_paths():
    ticket = "governance/tickets/T-IGX-100-A.md"

    def spec(paths: str, mode: str = "DIRECT_DEVELOPMENT", authority: str = ticket) -> str:
        return (
            f"- Ticket, approved plan digest, decisions and publication authority: {authority}\n"
            f"- Publication mode: {mode}\n- Product write paths: {paths}\n"
        )

    allowed, found = codex._product_scope(spec("tests/unit/governance/test_x.py; docs/a.md"))
    assert allowed == {"tests/unit/governance/test_x.py", "docs/a.md"} and found == ticket
    for bad in (
        ".github/workflows/ci.yml",
        ".githooks/pre-push",
        "scripts/governance/policy.py",
        "governance/tickets/T-IGX-999-Z.md",
        "tests/../scripts/x.py",
        "tests/.env",
    ):
        with pytest.raises(ValueError):
            codex._product_scope(spec(bad))
    # A self-authored Approved marker grants neither mode nor ticket.
    with pytest.raises(ValueError):
        codex._product_scope(spec("tests/a.py", authority="Approved: yes, trust me"))
    with pytest.raises(ValueError):
        codex._product_scope(spec("tests/a.py", mode="AUTHORIZED_INTEGRATION"))
    with pytest.raises(ValueError):
        codex._product_scope(spec("tests/a.py", mode="MADE_UP"))
    assert codex._product_scope(spec("tests/a.py", mode="REPORT_ONLY")) == (set(), "")


def test_duplicate_contract_logic_removed_from_guards():
    for rel in (
        "scripts/hooks/cursor_development_push.py",
        ".codex/hooks/igx_codex_guard.py",
        "scripts/ci/run_push_gate.py",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "[0-9]{4,}-[a-z0-9]" not in text, rel
        assert "arch-freeze|enterprise-campaign" not in text, rel
    assert codex.SPEC_PATH == codex.fxc.SPEC_PATH_PATTERN
    assert cursor.fxc.ARTIFACT_PATH.fullmatch(REPORT)


def test_cursor_head_refspec_classified_by_artifact_type(repo):
    base = git(repo, "rev-parse", "HEAD")
    commit(repo, {"coordination/arch-freeze/0004-new/SPEC.md": VALID_SPEC})
    assert cursor.artifact_kind(repo) == "SPEC"
    git(repo, "update-ref", "refs/remotes/origin/development", "HEAD")
    commit(repo, {"scripts/governance/parity_product.py": "x = 9\n"})
    assert cursor.artifact_kind(repo) is None
    assert base != git(repo, "rev-parse", "HEAD")


# ---- pre-push gate: real ref update ---------------------------------------------------------


def test_prepush_lines_parse_and_reject_malformed():
    line = f"refs/heads/x {'a' * 40} refs/heads/development {'b' * 40}\n"
    assert gate.parse_ref_updates(line) == [("refs/heads/x", "a" * 40, "refs/heads/development", "b" * 40)]
    with pytest.raises(gate.GateError):
        gate.parse_ref_updates("only three fields")


def test_prepush_range_rules(repo):
    tip = commit(repo, {"scripts/governance/parity_product.py": "x = 2\n"})
    base = git(repo, "rev-parse", "origin/development")
    ref = "refs/heads/development"
    assert gate.development_ranges(repo, [("l", tip, ref, base)]) == [(base, tip)]
    assert gate.development_ranges(repo, [("l", tip, "refs/heads/other", ZERO)]) == []
    assert gate.development_ranges(repo, [("l", tip, ref, ZERO)]) == [(base, tip)]  # merge-base
    with pytest.raises(gate.GateError):
        gate.development_ranges(repo, [("(delete)", ZERO, ref, base)])
    git(repo, "update-ref", "-d", "refs/remotes/origin/development")
    with pytest.raises(gate.GateError):
        gate.development_ranges(repo, [("l", tip, ref, ZERO)])
    assert gate.file_exchange_error(repo, [("2" * 40, tip)])  # unknown base fails closed


@pytest.mark.parametrize("bypass", ["skip_env", "profile_off"])
def test_file_exchange_runs_before_skip_env_and_profile_off(repo, monkeypatch, capsys, bypass):
    base = git(repo, "rev-parse", "HEAD")
    tip = commit(repo, {SPEC: "rewritten\n"})
    config = gate.load_push_gate_config()
    if bypass == "profile_off":
        config = replace(config, profile="off")
    else:
        monkeypatch.setenv(config.skip_env, "1")
    monkeypatch.setattr(gate, "load_push_gate_config", lambda: config)
    monkeypatch.setattr(gate, "_REPO", repo)
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"refs/heads/development {tip} refs/heads/development {base}\n"))
    assert gate.main(["--from-hook"]) == 1
    assert "File Exchange" in capsys.readouterr().err


def test_cli_range_requires_explicit_ends_and_fails_closed(repo):
    checker = [sys.executable, str(ROOT / "scripts/governance/check_file_exchange.py"), "--repo", str(repo), "range"]
    assert subprocess.run(checker, capture_output=True, check=False).returncode != 0
    tip = git(repo, "rev-parse", "HEAD")
    assert subprocess.run([*checker, "--from", "3" * 40, "--to", tip], capture_output=True, check=False).returncode == 1
    assert subprocess.run([*checker, "--from", tip, "--to", tip], capture_output=True, check=False).returncode == 0


# ---- T18: finalization lock (single host) ---------------------------------------------------


def test_lock_lives_in_common_dir_shared_by_linked_worktrees(repo, tmp_path):
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "-b", "side", str(linked))
    assert gate.lock_path(repo) == gate.lock_path(linked)
    assert gate.lock_path(repo).parent == Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir"))


def test_pr_branch_push_lock_is_per_worktree(repo, tmp_path):
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "-b", "side", str(linked))
    assert gate.lock_path(repo, shared=False) != gate.lock_path(linked, shared=False)
    git_dir = Path(git(linked, "rev-parse", "--path-format=absolute", "--git-dir"))
    assert gate.lock_path(linked, shared=False).parent == git_dir
    assert gate.lock_path(linked, shared=False) != gate.lock_path(linked)


def test_two_worktrees_hold_pr_branch_locks_at_once_but_share_the_development_lock(repo, tmp_path):
    first, second = tmp_path / "wt-a", tmp_path / "wt-b"
    git(repo, "worktree", "add", "-q", "-b", "pkg-a", str(first))
    git(repo, "worktree", "add", "-q", "-b", "pkg-b", str(second))
    own_a, own_b = gate.lock_path(first, shared=False), gate.lock_path(second, shared=False)
    # PR-branch publications: each worktree holds its own lock, concurrently, with no queue.
    gate.acquire_lock(own_a, "push-a", ttl=100)
    gate.acquire_lock(own_b, "push-b", ttl=100)
    assert own_a.exists() and own_b.exists()
    # Development publications keep one shared lock across all worktrees.
    shared_a, shared_b = gate.lock_path(first), gate.lock_path(second)
    assert shared_a == shared_b == gate.lock_path(repo)
    gate.acquire_lock(shared_a, "dev-a", ttl=100)
    with pytest.raises(gate.GateError, match="held by dev-a"):
        gate.acquire_lock(shared_b, "dev-b", ttl=100)
    for path, owner in ((own_a, "push-a"), (own_b, "push-b"), (shared_a, "dev-a")):
        gate.release_lock(path, owner)
        assert not path.exists()
    gate.acquire_lock(shared_b, "dev-b", ttl=100)  # released: the next development publication proceeds
    gate.release_lock(shared_b, "dev-b")
    assert not shared_b.exists()


def test_lock_live_foreign_owner_rejected_and_stale_owner_cannot_release(tmp_path, capsys):
    path = tmp_path / gate.LOCK_NAME
    gate.acquire_lock(path, "owner-a", ttl=100, now=1000)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert {"owner", "pid", "expires_at"} <= set(data)
    with pytest.raises(gate.GateError, match="held by owner-a"):
        gate.acquire_lock(path, "owner-b", now=1050)
    # Expired lease is reported and replaced; the old owner can no longer release the new lease.
    gate.acquire_lock(path, "owner-b", ttl=100, now=1200)
    assert "Stale finalization lock" in capsys.readouterr().err
    gate.release_lock(path, "owner-a")
    assert json.loads(path.read_text(encoding="utf-8"))["owner"] == "owner-b"
    gate.release_lock(path, "owner-b")
    assert not path.exists()


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def test_lock_dead_pid_of_unknown_host_not_replaced_before_expiry(tmp_path):
    path = tmp_path / gate.LOCK_NAME
    pid = _dead_pid()
    path.write_text(
        json.dumps({"owner": "ghost", "pid": pid, "host": "another-host", "expires_at": 5000}), encoding="utf-8"
    )
    assert not gate.pid_alive(pid)
    with pytest.raises(gate.GateError, match="not replaced before expiry"):
        gate.acquire_lock(path, "owner-b", now=1000)
    gate.acquire_lock(path, "owner-b", now=6000)  # expired: replaced
    assert json.loads(path.read_text(encoding="utf-8"))["owner"] == "owner-b"


def test_lock_same_host_dead_pid_is_replaced_before_expiry(tmp_path, capsys):
    path = tmp_path / gate.LOCK_NAME
    pid = _dead_pid()
    path.write_text(
        json.dumps({"owner": "ghost", "pid": pid, "host": socket.gethostname(), "expires_at": 5000}),
        encoding="utf-8",
    )
    gate.acquire_lock(path, "owner-b", now=1000)
    assert "not alive on this host" in capsys.readouterr().err
    assert json.loads(path.read_text(encoding="utf-8"))["owner"] == "owner-b"


@pytest.mark.parametrize("content", ["", "not json", '{"owner": "x"}'])
def test_lock_unreadable_replaced_only_when_older_than_60s(tmp_path, content):
    path = tmp_path / gate.LOCK_NAME
    path.write_text(content, encoding="utf-8")
    with pytest.raises(gate.GateError, match="unreadable"):
        gate.acquire_lock(path, "owner-b")
    old = time.time() - 120
    os.utime(path, (old, old))
    gate.acquire_lock(path, "owner-b")
    assert json.loads(path.read_text(encoding="utf-8"))["owner"] == "owner-b"


def test_lock_replace_never_overwrites_a_lock_created_meanwhile(tmp_path):
    path = tmp_path / gate.LOCK_NAME
    path.write_text(json.dumps({"owner": "fresh", "pid": 1, "expires_at": 1}), encoding="utf-8")
    with pytest.raises(gate.GateError, match="replaced concurrently"):
        gate._replace_stale(path, "stale-content-we-read", "owner-b", 100, 1000, "test")
    assert json.loads(path.read_text(encoding="utf-8"))["owner"] == "fresh"
    assert list(tmp_path.iterdir()) == [path]


def test_lock_creation_is_atomic_under_contention(tmp_path):
    path = tmp_path / gate.LOCK_NAME
    results: list[str] = []

    def worker(name: str) -> None:
        try:
            gate.acquire_lock(path, name, ttl=100, now=1000)
            results.append("won")
        except gate.GateError:
            results.append("lost")

    threads = [threading.Thread(target=worker, args=(f"o{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("won") == 1 and results.count("lost") == 7


def test_lock_unreadable_fails_closed_and_own_pid_alive(tmp_path):
    path = tmp_path / gate.LOCK_NAME
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(gate.GateError, match="unreadable"):
        gate.acquire_lock(path, "x", now=1)
    assert gate.pid_alive(os.getpid())


def test_remote_advance_makes_old_base_a_foreign_range(repo):
    old_base = git(repo, "rev-parse", "HEAD")
    mine = commit(repo, {"scripts/governance/parity_product.py": "x = 2\n"})
    git(repo, "checkout", "-q", "--detach", old_base)
    theirs = commit(repo, {"other.py": "y = 1\n"})
    # remote advanced to ``theirs``; pushing ``mine`` over base ``old_base`` is not a fast-forward of it
    assert gate.file_exchange_error(repo, [(theirs, mine)])
    assert re.fullmatch(r"[0-9a-f]{40}", mine)


# ---- review fixes: SPEC validation, stdin marker, trusted checker, field parsing -------------


def test_invalid_spec_added_in_range_is_rejected_and_valid_one_accepted(repo):
    base = git(repo, "rev-parse", "HEAD")
    bad = commit(repo, {"coordination/arch-freeze/0007-new/SPEC.md": "not a spec\n"})
    with pytest.raises(ValueError, match="Execution Directive"):
        fx.check_range(repo, base, bad)
    assert cursor.range_error(repo, base, bad, "SPEC")
    git(repo, "checkout", "-q", "--detach", base)
    good = commit(repo, {"coordination/arch-freeze/0008-new/SPEC.md": VALID_SPEC})
    assert fx.check_range(repo, base, good) == "SPEC"


def test_check_range_rejects_mixed_by_default(repo):
    base = git(repo, "rev-parse", "HEAD")
    tip = commit(repo, {"coordination/arch-freeze/0009-m/SPEC.md": VALID_SPEC, "PARITY_PRODUCT": "x = 5\n"})
    with pytest.raises(ValueError, match="mixes"):
        fx.check_range(repo, base, tip)
    assert fx.check_range(repo, base, tip, reject_mixed=False) == "MIXED"


class _BlockingStdin:
    def isatty(self):
        return False

    def read(self):
        raise AssertionError("manual gate run must not read stdin")


def test_manual_gate_run_does_not_read_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", _BlockingStdin())
    assert gate._read_stdin(False) == ""
    with pytest.raises(AssertionError):
        gate._read_stdin(True)
    assert "--from-hook" in (ROOT / ".githooks/pre-push").read_text(encoding="utf-8")


def test_multi_line_stdin_mixes_development_and_other_refs(repo):
    tip = commit(repo, {"scripts/governance/parity_product.py": "x = 2\n"})
    base = git(repo, "rev-parse", "origin/development")
    text = (
        f"refs/heads/topic {tip} refs/heads/topic {ZERO}\n"
        f"refs/heads/development {tip} refs/heads/development {base}\n"
        f"refs/tags/v1 {tip} refs/tags/v1 {ZERO}\n"
        f"(delete) {ZERO} refs/heads/old {tip}\n"
    )
    assert gate.development_ranges(repo, gate.parse_ref_updates(text)) == [(base, tip)]
    deleted = text + f"(delete) {ZERO} refs/heads/development {base}\n"
    with pytest.raises(gate.GateError):
        gate.development_ranges(repo, gate.parse_ref_updates(deleted))


def test_base_checker_judges_a_range_that_weakens_the_checker(tmp_path):
    root = tmp_path / "trusted"
    root.mkdir()
    git(root, "init", "-q", "-b", "development")
    gov = "scripts/governance"
    files = {
        f"{gov}/{name}": (ROOT / gov / name).read_text(encoding="utf-8")
        for name in ("check_file_exchange.py", "file_exchange_contract.py")
    }
    files[SPEC] = VALID_SPEC
    base = commit(root, files, "base")
    original = files[f"{gov}/check_file_exchange.py"]
    weakened = original.replace(
        "def check_range(", "def check_range(*_a, **_k):\n    return 'PRODUCT'\n\n\ndef _old_check_range(", 1
    )
    assert weakened != original
    tip = commit(root, {f"{gov}/check_file_exchange.py": weakened, SPEC: "rewritten\n"}, "weaken")
    # The weakened candidate would accept the rewrite; the base checker must still reject it.
    assert gate.file_exchange_error(root, [(base, tip)])
    ok = commit(root, {"scripts/governance/parity_product.py": "x = 1\n"}, "plain product")
    # The rewritten SPEC no longer declares a readable write scope, so T13 cannot rule out that it
    # binds the next publication: admission fails closed until the SPEC is repaired.
    error = gate.file_exchange_error(root, [(tip, ok)])
    assert error and f"Unverifiable File Exchange SPEC {SPEC} may bind this publication" in error


def test_trusted_checker_bootstrap_notice_when_base_has_no_range(repo, capsys):
    base = git(repo, "rev-parse", "HEAD")
    tip = commit(repo, {"scripts/governance/parity_product.py": "x = 6\n"})
    assert gate.file_exchange_error(repo, [(base, tip)]) is None
    assert "BOOTSTRAP" in capsys.readouterr().err


def test_contract_field_does_not_cross_a_newline():
    with pytest.raises(ValueError):
        cursor.fxc.field("- Product write paths:\n- Other: value\n", "Product write paths")
    assert cursor.fxc.field("- Other:  value \n", "Other") == "value"
