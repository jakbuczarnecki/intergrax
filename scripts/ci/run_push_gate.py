#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Pre-push gate entrypoint (reads [tool.intergrax.push_gate], runs regression profile).

Git passes ``<local_ref> <local_sha> <remote_ref> <remote_sha>`` lines on stdin. For every update
of ``refs/heads/development`` the File Exchange range ``remote_sha..local_sha`` is checked
BEFORE the skip env or ``profile = off`` are honoured; those bypasses never skip it.

Finalization lock: a push that updates development takes ``<git-common-dir>/igx-finalize.lock``
(shared by linked worktrees); any other push (an own PR branch) takes ``<git-dir>/igx-finalize.lock``
of its worktree, so parallel PR-branch pushes from separate worktrees never collide. It holds JSON
``{owner, pid, host, expires_at}``, is created atomically (O_EXCL) and is held across the final
test. LIMITATION: single host only. It is a local lease, not a distributed lock, and does not
protect against a privileged or remote writer; a multi-host profile needs a shared arbiter.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))

from push_gate_config import load_push_gate_config, push_gate_skipped  # noqa: E402

_CHECKER = _REPO / "scripts" / "governance" / "check_file_exchange.py"
ZERO_SHA = "0" * 40
DEVELOPMENT_REF = "refs/heads/development"
LOCK_NAME = "igx-finalize.lock"
LOCK_TTL_SECONDS = 3600
UNREADABLE_STALE_SECONDS = 60


class GateError(Exception):
    """Fail-closed rejection of the pushed ref update."""


def parse_ref_updates(text: str) -> list[tuple[str, str, str, str]]:
    updates = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 4:
            raise GateError(f"Malformed pre-push line: {line!r}")
        updates.append((parts[0], parts[1], parts[2], parts[3]))
    return updates


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=False, capture_output=True, text=True, encoding="utf-8"
    )


def development_ranges(repo: Path, updates: list[tuple[str, str, str, str]]) -> list[tuple[str, str]]:
    """Return ``(base, tip)`` for each update of refs/heads/development; reject deletes, unknown bases."""
    ranges = []
    for _local_ref, local_sha, remote_ref, remote_sha in updates:
        if remote_ref != DEVELOPMENT_REF:
            continue
        if local_sha == ZERO_SHA:
            raise GateError("Deleting refs/heads/development is rejected")
        base = remote_sha
        if remote_sha == ZERO_SHA:  # new remote ref
            found = _git(repo, "merge-base", "origin/development", local_sha)
            if found.returncode or not found.stdout.strip():
                raise GateError("New development ref and origin/development is unknown: failing closed")
            base = found.stdout.strip()
        ranges.append((base, local_sha))
    return ranges


def _trusted_checker(repo: Path, base: str, tmp: Path) -> Path:
    """Extract the File Exchange checker from the range base so the pushed range cannot weaken it."""
    names = ("check_file_exchange.py", "file_exchange_contract.py")
    texts = []
    for name in names:
        shown = _git(repo, "show", f"{base}:scripts/governance/{name}")
        if shown.returncode:
            texts = []
            break
        texts.append(shown.stdout)
    if texts and '"--from"' in texts[0] and 'add_parser("range")' in texts[0]:
        for name, text in zip(names, texts, strict=True):
            (tmp / name).write_text(text, encoding="utf-8", newline="\n")
        return tmp / names[0]
    print("[WARN] BOOTSTRAP: range base has no trusted range checker; using the candidate.", file=sys.stderr)
    return _CHECKER


def file_exchange_error(repo: Path, ranges: list[tuple[str, str]]) -> str | None:
    for base, tip in ranges:
        if _git(repo, "rev-parse", "--verify", "-q", f"{base}^{{commit}}").returncode:
            return f"Unknown range base {base}: failing closed"
        with tempfile.TemporaryDirectory(prefix="igx-fx-") as raw:
            tmp = Path(raw)
            checker = _trusted_checker(repo, base, tmp)
            result = subprocess.run(
                [sys.executable, "-E", "-s", str(checker), "--repo", str(repo), "range", "--from", base, "--to", tip],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=tmp,
            )
            if result.returncode:
                return (result.stderr + result.stdout).strip() or "File Exchange range check failed"
            admission = _publication_admission_module()
            if admission is None:
                return "File Exchange publication admission module is unavailable"
            prepublication = admission.trusted_product_publication_admission_error(repo, base, tip, host_root=_REPO)
            if prepublication:
                return f"File Exchange prepublication check failed: {prepublication}"
    return None


def _publication_admission_module():
    import importlib.util

    path = _REPO / "scripts" / "governance" / "file_exchange_publication_admission.py"
    spec = importlib.util.spec_from_file_location("igx_fx_publication_admission", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_stdin(from_hook: bool) -> str:
    if not from_hook or sys.stdin is None or sys.stdin.isatty():
        return ""
    return sys.stdin.read()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":  # os.kill(pid, 0) would terminate the process on Windows
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = wintypes.DWORD()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_path(repo: Path, shared: bool = True) -> Path:
    """Shared lock (git common dir) for development updates; per-worktree lock (git dir) otherwise."""
    result = _git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir" if shared else "--git-dir")
    if result.returncode or not result.stdout.strip():
        raise GateError("Cannot resolve the git dir for the finalization lock")
    return Path(result.stdout.strip()) / LOCK_NAME


def _create_lock(path: Path, owner: str, ttl: float, now: float) -> None:
    payload = {"owner": owner, "pid": os.getpid(), "host": socket.gethostname(), "expires_at": now + ttl}
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def _replace_stale(path: Path, raw: str, owner: str, ttl: float, now: float, reason: str) -> None:
    """Replace the stale lock whose content is ``raw``; fail closed if it changed or a lock reappears."""
    print(f"[WARN] Stale finalization lock ({reason}); replacing.", file=sys.stderr)
    tombstone = path.with_name(f"{LOCK_NAME}.stale-{uuid.uuid4().hex}")
    try:
        os.replace(path, tombstone)
    except OSError as exc:
        raise GateError(f"Finalization lock changed while replacing: {exc}") from exc
    if tombstone.read_text(encoding="utf-8", errors="replace") != raw:  # grabbed a fresh lock instead
        try:
            os.link(tombstone, path)  # never overwrite a lock another process created meanwhile
        except OSError:
            pass
        tombstone.unlink(missing_ok=True)
        raise GateError("Finalization lock was replaced concurrently")
    tombstone.unlink(missing_ok=True)
    try:
        _create_lock(path, owner, ttl, now)
    except FileExistsError as exc:
        raise GateError("Finalization lock was taken concurrently") from exc


def acquire_lock(path: Path, owner: str, ttl: float = LOCK_TTL_SECONDS, now: float | None = None) -> None:
    """Atomically take the finalization lock or raise GateError.

    Rejects a live foreign lease. Replaces an expired lease, a same-host lease whose pid is dead,
    and an empty or unparsable lock file older than UNREADABLE_STALE_SECONDS.
    """
    now = time.time() if now is None else now
    try:
        _create_lock(path, owner, ttl, now)
        return
    except FileExistsError:
        pass
    raw = ""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        held = json.loads(raw)
        expires, pid, holder = float(held["expires_at"]), int(held["pid"]), str(held["owner"])
        host = held.get("host")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        try:
            age = time.time() - path.stat().st_mtime
        except OSError as stat_exc:
            raise GateError(f"Finalization lock exists but is unreadable: {stat_exc}") from exc
        if age <= UNREADABLE_STALE_SECONDS:
            raise GateError(f"Finalization lock exists but is unreadable: {exc}") from exc
        _replace_stale(path, raw, owner, ttl, now, f"unreadable for {int(age)}s")
        return
    if holder == owner:
        path.unlink(missing_ok=True)
        _create_lock(path, owner, ttl, now)
        return
    dead_here = host == socket.gethostname() and not pid_alive(pid)
    if expires > now and not dead_here:
        raise GateError(f"Finalization lock held by {holder} (pid {pid}); not replaced before expiry")
    reason = f"{holder} pid {pid} not alive on this host" if dead_here else f"{holder} pid {pid} expired"
    _replace_stale(path, raw, owner, ttl, now, reason)


def release_lock(path: Path, owner: str) -> None:
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("owner") == owner:
            path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    from_hook = "--from-hook" in args
    config = load_push_gate_config()
    try:
        ranges = development_ranges(_REPO, parse_ref_updates(_read_stdin(from_hook)))
    except GateError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    problem = file_exchange_error(_REPO, ranges)
    if problem:
        print(f"[ERROR] File Exchange receipt validation failed: {problem}", file=sys.stderr)
        return 1
    if push_gate_skipped(config):
        print(
            f"[WARN] Push gate skipped ({config.skip_env} is set). Use only for emergencies.",
            file=sys.stderr,
        )
        return 0
    if config.profile == "off":
        print("[INFO] Push gate profile is off ([tool.intergrax.push_gate]).")
        return 0

    if config.diff_scoped_gates:
        rules = "extras" if config.profile == "fast" else "all"
        diff = subprocess.run(
            [
                sys.executable,
                "-u",
                str(_CI_DIR / "diff_scoped_gates.py"),
                "--mode",
                "push",
                "--rules",
                rules,
            ],
            cwd=_REPO,
            check=False,
        )
        if diff.returncode != 0:
            print("[ERROR] Diff-scoped gates failed before push gate.", file=sys.stderr)
            return diff.returncode

    print(f"[INFO] Running push gate profile={config.profile} ...", flush=True)
    regression = _REPO / "scripts" / "ci" / "run_regression_gate_ci.py"
    command = [sys.executable, "-u", str(regression), "--profile", config.profile]
    if config.skip_uv_sync_on_push and config.profile in {"fast", "smoke", "enterprise"}:
        command.append("--skip-uv-sync")
        print("[INFO] Pre-push smoke skips uv sync (run uv sync --extra dev-ci after lock changes).", flush=True)
    owner = f"{os.environ.get('USERNAME') or os.environ.get('USER') or 'user'}@{socket.gethostname()}:{os.getpid()}"
    try:
        lock = lock_path(_REPO, shared=bool(ranges))
        acquire_lock(lock, owner)
    except GateError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    had_checkpoint = "IGX_TEST_CHECKPOINT" in os.environ
    os.environ.setdefault("IGX_TEST_CHECKPOINT", "push-gate")  # the hook's own run is the agreed checkpoint
    try:
        completed = subprocess.run(command, cwd=_REPO, check=False)
    finally:
        if not had_checkpoint:
            os.environ.pop("IGX_TEST_CHECKPOINT", None)
        release_lock(lock, owner)
    if completed.returncode != 0:
        print("[ERROR] Push gate failed. Fix issues or set bypass only in emergencies.", file=sys.stderr)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
