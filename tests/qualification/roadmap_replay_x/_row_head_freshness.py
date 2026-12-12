# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-GATE-R1 (F2): a ledger row's head must contain the latest change of its path.

``scoped_prod_delta_disposition_violations`` only asks whether a path has some row with an allowed
head. A later change to a path that already has a row stayed green. This check closes that gap
without touching the existing gate: for every path changed in the window, at least one of its rows
must carry a head that covers the path's latest commit in the window.

A row head covers the latest commit when either
  1. the latest commit is an ancestor of (or equal to) the row head, or
  2. the path has the same blob at the row head and at ``HEAD`` (decidable equivalent for a row head
     that is a squashed pull-request branch tip, which is never an ancestor of the squash commit).
A row head whose object is not present in the repository cannot be decided; it is reported, never
assumed covering.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

from tests.qualification.roadmap_replay_x._prod_delta_disposition import (
    REPLAY_X_L2_SCOPED_PROD_DELTA,
    ProdDeltaDisposition,
)

PRODUCT_ROOTS = ("intergrax", "agents", "applications")

# Window base: the base of the ECS-S2-01 RP3 production delta (docs/.../ECS-S2-01/REPIN_3.md). Rows written
# before it were accepted under earlier windows and are not re-judged here.
FRESHNESS_WINDOW_BASE = "d0f2a205eba21aa52e36baac7816b1afe5bf15bc"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)


def latest_change_commits(repo: Path, base: str = FRESHNESS_WINDOW_BASE) -> dict[str, str]:
    """Latest commit in ``base..HEAD`` that changed each product path with a net diff (a path added and
    reverted inside the window has no net change and is not listed)."""
    net = {
        n.strip().replace("\\", "/")
        for n in subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", f"{base}..HEAD", "--", *PRODUCT_ROOTS],
            cwd=repo,
            text=True,
        ).splitlines()
        if n.strip()
    }
    out = subprocess.check_output(
        ["git", "log", "--no-renames", "--format=%x00%H", "--name-only", f"{base}..HEAD", "--", *PRODUCT_ROOTS],
        cwd=repo,
        text=True,
    )
    latest: dict[str, str] = {}
    for chunk in out.split("\x00")[1:]:
        lines = [ln.strip().replace("\\", "/") for ln in chunk.splitlines() if ln.strip()]
        if not lines:
            continue
        sha, *paths = lines
        for path in paths:
            if path in net:
                latest.setdefault(path, sha)
    return latest


def _blob(repo: Path, rev: str, path: str) -> str | None:
    proc = _git(repo, "rev-parse", "--verify", "-q", f"{rev}:{path}")
    return proc.stdout.strip() if proc.returncode == 0 else None


def head_covers(repo: Path, head: str, latest: str, path: str) -> str:
    """'ancestor', 'blob', 'stale' or 'unavailable' for one (row head, latest commit, path)."""
    if _git(repo, "cat-file", "-e", f"{head}^{{commit}}").returncode != 0:
        return "unavailable"
    if _git(repo, "merge-base", "--is-ancestor", latest, head).returncode == 0:
        return "ancestor"
    at_head = _blob(repo, head, path)
    now = _blob(repo, "HEAD", path)
    if at_head is not None and at_head == now:
        return "blob"
    return "stale"


def row_head_freshness_violations(
    repo: Path,
    rows: Iterable[ProdDeltaDisposition] = REPLAY_X_L2_SCOPED_PROD_DELTA,
    latest: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Violations ``stale_row_head:<path>``, ``row_head_unavailable:<path>``; a path without any row is
    reported by the existing unscoped-delta gate and is not repeated here."""
    changed = dict(latest) if latest is not None else latest_change_commits(repo)
    heads_by_path: dict[str, list[str]] = {}
    for row in rows:
        heads_by_path.setdefault(row.path, []).append(row.qualification_head_sha)
    violations: list[str] = []
    for path in sorted(changed):
        heads = heads_by_path.get(path)
        if not heads:
            continue
        verdicts = [head_covers(repo, head, changed[path], path) for head in heads]
        if any(v in {"ancestor", "blob"} for v in verdicts):
            continue
        if "unavailable" in verdicts:
            violations.append(f"row_head_unavailable:{path}")
        else:
            violations.append(f"stale_row_head:{path}")
    return tuple(violations)


def rows_missing_for_changed_paths(
    repo: Path,
    rows: Iterable[ProdDeltaDisposition] = REPLAY_X_L2_SCOPED_PROD_DELTA,
    latest: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Informational: paths changed in the window with no row at all."""
    changed = dict(latest) if latest is not None else latest_change_commits(repo)
    have = {row.path for row in rows}
    return tuple(sorted(p for p in changed if p not in have))
