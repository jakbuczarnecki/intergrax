# © Artur Czarnecki. All rights reserved.
"""``SubagentStop`` / ``SessionEnd`` hook: release the worktrees the finished subagent or session proved done.

Reads the hook payload, starts ``igx_worktree_lifecycle reclaim`` detached for the session (and the subagent) and
returns at once with exit 0: cleanup never blocks, never prompts and never fails the hook. The worker applies every
safety proof of ``igx_worktree_lifecycle``; an unproven worktree is left in place for a later run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

WORKER = Path(__file__).resolve().with_name("igx_worktree_lifecycle.py")


def command(payload: dict) -> list[str] | None:
    session = str(payload.get("session_id") or "")
    if not session or not WORKER.is_file():
        return None
    argv = [
        sys.executable,
        str(WORKER),
        "reclaim",
        "--scope",
        "session",
        "--session",
        session,
        "--quiet",
        "--delay-s",
        "5",
    ]
    agent = str(payload.get("agent_id") or "")
    if agent and payload.get("hook_event_name") == "SubagentStop":
        argv += ["--agent", agent]
    return argv


def main_checkout(directory: str) -> str:
    """Root of the main checkout (the worker must not run inside a worktree it may remove)."""
    try:
        done = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],  # noqa: S607
            cwd=directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return directory
    out = done.stdout.strip()
    return str(Path(out).parent) if done.returncode == 0 and out else directory


def main() -> int:
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
        return 0
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        argv = command(payload if isinstance(payload, dict) else {})
        if argv is None:
            return 0
        cwd = main_checkout(str(payload.get("cwd") or os.getcwd()))
        # Detached: the finishing process may still hold its directory for a moment; the worker waits briefly.
        # Hidden console, not DETACHED_PROCESS: a console-less worker makes each git/gh child open a visible window.
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(  # noqa: S603
            argv,
            cwd=cwd if Path(cwd).is_dir() else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
    except Exception:  # noqa: BLE001, S110 - a hook must never fail the session
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
