"""Source-file enumeration shared by the RW gates (AFS-W3-07).

The gates must read repository sources, not gitignored copies such as the build-context mirrors under
``applications/*/docker/runtime-context``. Files are taken from ``git ls-files --cached --others
--exclude-standard``: tracked files plus new, not yet added ones, never ignored ones. Without git the
walk falls back to the filesystem and drops the ``docker/runtime-context`` mirrors.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path


def _is_generated_copy(relative: Path) -> bool:
    parts = relative.parts
    return any(parts[i : i + 2] == ("docker", "runtime-context") for i in range(len(parts) - 1))


def _git_files(repo: Path) -> frozenset[Path] | None:
    if not (repo / ".git").exists():  # not a checkout root: a parent repository would answer instead
        return None
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.py"],
            cwd=repo,
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    names = (n for n in result.stdout.decode("utf-8").split("\0") if n)
    return frozenset(repo / n for n in names if (repo / n).is_file())


def scanned_python_files(repo: Path) -> frozenset[Path]:
    """Every ``*.py`` the gates may read in ``repo``: tracked or new, never gitignored."""
    listed = _git_files(repo)
    if listed is not None:
        return listed
    return frozenset(p for p in repo.rglob("*.py") if not _is_generated_copy(p.relative_to(repo)))


def rglob_py(root: Path, repo: Path) -> list[Path]:
    """Replacement for ``root.rglob("*.py")`` that skips gitignored copies."""
    return sorted(p for p in scanned_python_files(repo) if root in p.parents)


def keep_scanned(paths: Iterable[Path], repo: Path) -> list[Path]:
    """Filter ``paths`` (for example ``glob`` results) down to scanned sources."""
    allowed = scanned_python_files(repo)
    return sorted(p for p in paths if p in allowed)
