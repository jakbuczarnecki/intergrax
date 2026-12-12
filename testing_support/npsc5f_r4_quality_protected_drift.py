# © Artur Czarnecki. All rights reserved.

"""NPSC-5F/R4 Final — reconstruction quality production drift classification (qualification only)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

# OBS-ASOF-REBASE-R1: lineage enrichment resolver + NOT_APPLICABLE discovery metadata at E.
# AFS-W2-08-P19: advanced to ``933af5845136e66bea78d75792fa414bea0e0beb``
# after a per-commit disposition of every drift commit
# (``HARDENING_9_NPSC5F_PROTECTED_DRIFT_REQUALIFICATION_V5.md``); no guarantee weakened.
R4_QUALITY_IMPLEMENTATION_SHA = "933af5845136e66bea78d75792fa414bea0e0beb"

_R4_QUALITY_PROTECTED_EXACT_PATHS: frozenset[str] = frozenset(
    {
        "intergrax/runtime/observability/reconstruction/execution_reconstruction.py",
        "intergrax/runtime/observability/reconstruction/execution_lineage_reconstruction.py",
    },
)

_R4_QUALITY_EXPLICITLY_NOT_FILE_FROZEN_PREFIXES: tuple[str, ...] = (
    "intergrax/runtime/observability/historical_reconstruction.py",
    "intergrax/contracts/historical_reconstruction.py",
    "intergrax/runtime/events/",
)


def _normalize_repo_path(path: str) -> str:
    return path.strip().replace("\\", "/")


def is_r4_quality_protected_production_path(path: str) -> bool:
    """True when ``path`` is an R4 reconstruction-quality owned surface."""
    normalized = _normalize_repo_path(path)
    if not normalized:
        return False
    for prefix in _R4_QUALITY_EXPLICITLY_NOT_FILE_FROZEN_PREFIXES:
        if normalized.startswith(prefix) or normalized == prefix:
            return False
    return normalized in _R4_QUALITY_PROTECTED_EXACT_PATHS


def protected_r4_quality_paths() -> frozenset[str]:
    return _R4_QUALITY_PROTECTED_EXACT_PATHS


def classify_r4_quality_protected_drift(changed_paths: Iterable[str]) -> list[str]:
    drift = {_normalize_repo_path(path) for path in changed_paths if is_r4_quality_protected_production_path(path)}
    return sorted(drift)


def git_changed_paths(
    repo_root: Path,
    *,
    from_sha: str,
    to_ref: str = "HEAD",
) -> list[str]:
    completed = subprocess.run(
        ["git", "diff", "--name-only", f"{from_sha}..{to_ref}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"git diff failed ({completed.returncode}): {completed.stderr.strip() or completed.stdout.strip()}",
        )
    return [_normalize_repo_path(line) for line in completed.stdout.splitlines() if line.strip()]


def collect_r4_quality_protected_production_drift(
    repo_root: Path,
    *,
    from_sha: str = R4_QUALITY_IMPLEMENTATION_SHA,
    to_ref: str = "HEAD",
) -> list[str]:
    return classify_r4_quality_protected_drift(
        git_changed_paths(repo_root, from_sha=from_sha, to_ref=to_ref),
    )
