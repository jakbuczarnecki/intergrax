# © Artur Czarnecki. All rights reserved.

"""Backtick-quoted `.py` repository paths in selected architecture docs must exist."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
ARCHITECTURE = REPO / "docs" / "project" / "architecture"

DOCS = (
    "TOOLS.md",
    "NEXUS_EXECUTION_FLOW.md",
    "PLATFORM_FOUNDATION.md",
    "OBSERVABILITY.md",
    "SKILLS.md",
    "MEMORY_ARCHITECTURE.md",
)

# Paths quoted as a historical record (state at a past commit), not as current files.
HISTORICAL_PATHS = {
    # DP-13 operator ruling, recorded at 2ab57e36d; the module has since moved.
    ("PLATFORM_FOUNDATION.md", "intergrax/runtime/architecture/obs_diag_x3_ast_gates.py"),
}

_INLINE_CODE = re.compile(r"`([^`\n]+)`")
# A repository path has at least one directory; bare file names are not checked.
_PY_PATH = re.compile(r"(?<![\w.*/-])(?:[\w.*-]+/)+[\w.*-]+\.py(?!\w)")


def _cited_paths(doc: str) -> set[str]:
    text = (ARCHITECTURE / doc).read_text(encoding="utf-8")
    return {path for span in _INLINE_CODE.findall(text) for path in _PY_PATH.findall(span)}


def _exists(path: str) -> bool:
    if "*" in path:
        return any(REPO.glob(path))
    return (REPO / path).is_file()


@pytest.mark.parametrize("doc", DOCS)
def test_cited_python_paths_exist(doc: str) -> None:
    missing = sorted(path for path in _cited_paths(doc) if (doc, path) not in HISTORICAL_PATHS and not _exists(path))

    assert not missing, f"{doc} cites missing files: {missing}"


def test_historical_exceptions_are_still_needed() -> None:
    stale = sorted((doc, path) for doc, path in HISTORICAL_PATHS if path not in _cited_paths(doc) or _exists(path))

    assert not stale, f"Remove stale historical exceptions: {stale}"
