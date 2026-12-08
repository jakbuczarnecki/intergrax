"""Session identities of the tickets this branch changes, checked before publication.

The same validator as the ``ticket-governance`` CI check, plus one local fact CI cannot see: a newly written
``Implementer session: local_<uuid>`` must name a desktop session that exists on this host.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

BASE = "origin/development"
_LINE = re.compile(r"^\+Implementer session:[ \t]*(local_\S+)[ \t]*$", re.MULTILINE)


def record_roots(env: dict[str, str] | None = None) -> list[Path]:
    env = dict(os.environ) if env is None else env
    roots: list[Path] = []
    if appdata := env.get("APPDATA"):
        roots.append(Path(appdata) / "Claude" / "claude-code-sessions")
    if local := env.get("LOCALAPPDATA"):
        roots.extend((Path(local) / "ClaudeDesktopProfiles").glob("*/desktop/claude-code-sessions"))
    return [r for r in roots if r.is_dir()]


def unknown_sessions(diff: str, roots: list[Path]) -> list[str]:
    """Newly written local ids with no desktop record; nothing to compare with on a host without records."""
    if not roots:
        return []
    return [s for s in _LINE.findall(diff) if not any(any(r.glob(f"*/*/{s}.json")) for r in roots)]


def check(repo: Path) -> int:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            ["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )

    if git("rev-parse", "--verify", "--quiet", BASE).returncode != 0:
        return 0
    validator = repo / "scripts/governance/verify_ticket_approvals.py"
    done = subprocess.run([sys.executable, str(validator), "--since", BASE], cwd=repo, check=False)  # noqa: S603
    if done.returncode != 0:
        print(
            "[ERROR] ticket session check failed (CI ticket-governance would fail). A session id is the literal "
            "host id local_<uuid> (value of CLAUDE_CODE_HOST_SESSION_ID); fix the ticket and rerun.",
            file=sys.stderr,
        )
        return done.returncode
    diff = git("diff", "--unified=0", f"{BASE}...HEAD", "--", "governance/tickets").stdout
    if missing := unknown_sessions(diff or "", record_roots()):
        print(f"[ERROR] 'Implementer session:' names no session of this host: {missing}", file=sys.stderr)
        return 1
    return 0
