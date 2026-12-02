#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Pre-push gate entrypoint (reads [tool.intergrax.push_gate], runs regression profile).

Git passes ``<local_ref> <local_sha> <remote_ref> <remote_sha>`` lines on stdin. For every update
of ``refs/heads/development`` the File Exchange range ``remote_sha..local_sha`` is checked
BEFORE the skip env or ``profile = off`` are honoured; those bypasses never skip it.

Finalization lock: ``<git-common-dir>/igx-finalize.lock`` (shared by linked worktrees) holds JSON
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


def file_exchange_error(repo: Path, ranges: list[tuple[str, str]]) -> str | None:
    for base, tip in ranges:
        result = subprocess.run(
            [sys.executable, "-u", str(_CHECKER), "--repo", str(repo), "range", "--from", base, "--to", tip],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            return (result.stderr + result.stdout).strip() or "File Exchange range check failed"
    return None


def _read_stdin() -> str:
    return "" if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":  # os.kill(pid, 0) would terminate the process on Windows
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_path(repo: Path) -> Path:
    result = _git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if result.returncode or not result.stdout.strip():
        raise GateError("Cannot resolve the git common dir for the finalization lock")
    return Path(result.stdout.strip()) / LOCK_NAME


def _create_lock(path: Path, owner: str, ttl: float, now: float) -> None:
    payload = {"owner": owner, "pid": os.getpid(), "host": socket.gethostname(), "expires_at": now + ttl}
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def acquire_lock(path: Path, owner: str, ttl: float = LOCK_TTL_SECONDS, now: float | None = None) -> None:
    """Atomically take the finalization lock or raise GateError (live foreign lock, unreadable lock)."""
    now = time.time() if now is None else now
    try:
        _create_lock(path, owner, ttl, now)
        return
    except FileExistsError:
        pass
    try:
        raw = path.read_text(encoding="utf-8")
        held = json.loads(raw)
        expires, pid, holder = float(held["expires_at"]), int(held["pid"]), str(held["owner"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise GateError(f"Finalization lock exists but is unreadable: {exc}") from exc
    if holder == owner:
        path.unlink(missing_ok=True)
        _create_lock(path, owner, ttl, now)
        return
    if expires > now:
        state = "live" if pid_alive(pid) else "owner pid not alive but lease not expired"
        raise GateError(f"Finalization lock held by {holder} (pid {pid}, {state}); not replaced before expiry")
    print(f"[WARN] Stale finalization lock of {holder} (pid {pid}) expired; replacing.", file=sys.stderr)
    tombstone = path.with_name(f"{LOCK_NAME}.stale-{uuid.uuid4().hex}")
    try:
        os.replace(path, tombstone)
    except OSError as exc:
        raise GateError(f"Finalization lock changed while replacing: {exc}") from exc
    if tombstone.read_text(encoding="utf-8") != raw:  # we grabbed a fresh lock, not the stale one
        os.replace(tombstone, path)
        raise GateError("Finalization lock was replaced concurrently")
    tombstone.unlink(missing_ok=True)
    try:
        _create_lock(path, owner, ttl, now)
    except FileExistsError as exc:
        raise GateError("Finalization lock was taken concurrently") from exc


def release_lock(path: Path, owner: str) -> None:
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("owner") == owner:
            path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def main() -> int:
    config = load_push_gate_config()
    try:
        ranges = development_ranges(_REPO, parse_ref_updates(_read_stdin()))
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

    ticket_ref = subprocess.run(
        [
            sys.executable,
            "-u",
            str(_REPO / "scripts" / "governance" / "verify_commit_ticket_refs.py"),
            "--mode",
            "push",
        ],
        cwd=_REPO,
        check=False,
    )
    if ticket_ref.returncode != 0:
        print("[ERROR] Ticket Ref gate failed before push gate.", file=sys.stderr)
        return ticket_ref.returncode

    print(f"[INFO] Running push gate profile={config.profile} ...", flush=True)
    regression = _REPO / "scripts" / "ci" / "run_regression_gate_ci.py"
    command = [sys.executable, "-u", str(regression), "--profile", config.profile]
    if config.skip_uv_sync_on_push and config.profile in {"fast", "smoke", "enterprise"}:
        command.append("--skip-uv-sync")
        print("[INFO] Pre-push smoke skips uv sync (run uv sync --extra dev-ci after lock changes).", flush=True)
    owner = f"{os.environ.get('USERNAME') or os.environ.get('USER') or 'user'}@{socket.gethostname()}:{os.getpid()}"
    try:
        lock = lock_path(_REPO)
        acquire_lock(lock, owner)
    except GateError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    try:
        completed = subprocess.run(command, cwd=_REPO, check=False)
    finally:
        release_lock(lock, owner)
    if completed.returncode != 0:
        print("[ERROR] Push gate failed. Fix issues or set bypass only in emergencies.", file=sys.stderr)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
