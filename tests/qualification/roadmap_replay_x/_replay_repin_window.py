# © Artur Czarnecki. All rights reserved.

"""ECS-S2-03: validation of the inventory of the production window that was not replayed.

The window runs from the last recorded replay head to the re-pin base. Its production delta is listed path by
path with origin commits. The record must never claim a replay PASS.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Final

from tests.qualification.roadmap_replay_x._replay_constants import (
    REPLAY_X_LAST_REPLAYED_HEAD_SHA,
    REPLAY_X_REPIN_BASE_SHA,
)

_REPO: Final[Path] = Path(__file__).resolve().parents[3]
REPLAY_REPIN_WINDOW_REL: Final[str] = (
    "docs/project/maintainers/qualification/enterprise_campaign/ECS-S2-03/REPLAY_REPIN_WINDOW.json"
)
_ROOTS: Final[tuple[str, ...]] = ("intergrax", "agents", "applications")


def load_window_record(repo: Path | None = None) -> dict[str, Any]:
    root = _REPO if repo is None else repo
    return json.loads((root / REPLAY_REPIN_WINDOW_REL).read_text(encoding="utf-8"))


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True, encoding="utf-8")


def replay_repin_window_violations(record: dict[str, Any], repo: Path | None = None) -> tuple[str, ...]:
    root = _REPO if repo is None else repo
    violations: list[str] = []
    if record.get("replay_status") != "INDEPENDENT_REPLAY_NOT_RUN" or record.get("pass_claimed") is not False:
        violations.append("window_claims_replay_pass_or_status")
    if record.get("last_replayed_head") != REPLAY_X_LAST_REPLAYED_HEAD_SHA:
        violations.append("window_last_replayed_head_mismatch")
    if record.get("repin_base") != REPLAY_X_REPIN_BASE_SHA:
        violations.append("window_repin_base_mismatch")
    base, end = REPLAY_X_LAST_REPLAYED_HEAD_SHA, REPLAY_X_REPIN_BASE_SHA
    actual = {n for n in _git(root, "diff", "--name-only", f"{base}..{end}", "--", *_ROOTS).splitlines() if n}
    rows = record.get("paths", [])
    listed = [row.get("path") for row in rows]
    if len(listed) != len(set(listed)):
        violations.append("window_duplicate_path")
    for path in sorted(actual - set(listed)):
        violations.append(f"window_path_missing:{path}")
    for path in sorted(set(listed) - actual):
        violations.append(f"window_path_not_in_delta:{path}")
    in_window = set(_git(root, "rev-list", f"{base}..{end}").split())
    for row in rows:
        for key in ("first_commit", "last_commit"):
            if row.get(key) not in in_window:
                violations.append(f"window_origin_commit_outside_window:{row.get('path')}:{key}")
        if not isinstance(row.get("commit_count"), int) or row["commit_count"] < 1:
            violations.append(f"window_commit_count_invalid:{row.get('path')}")
    counts = record.get("counts", {})
    if counts.get("paths") != len(rows):
        violations.append("window_count_paths_mismatch")
    if counts.get("unscoped_by_existing_rows") != sum(1 for r in rows if not r.get("scoped_by_existing_rows")):
        violations.append("window_count_unscoped_mismatch")
    return tuple(violations)
