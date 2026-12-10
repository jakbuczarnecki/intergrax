#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Fail when lower-layer packages import Tier-3 application composition.

Two checks run:

* The named lower-layer roots must import neither the top-level ``applications``
  package nor ``intergrax.applications`` (host composition).
* Every other production module under ``intergrax/`` must not import the top-level
  ``applications`` package (Tier-3). The scan is fail-closed: a new ``intergrax``
  subpackage is covered without being listed. ``intergrax.applications`` stays
  allowed outside the named roots because it is the Tier-1 composition package.

Limitation: only static ``import`` / ``from ... import`` statements are detected; a
dynamic ``importlib.import_module("applications...")`` is not.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN = re.compile(
    r"^\s*(?:from|import)\s+(?:intergrax\.applications|applications)\b",
    re.MULTILINE,
)
FORBIDDEN_TIER3 = re.compile(r"^\s*(?:from|import)\s+applications\b", re.MULTILINE)

SCAN_ROOTS = (
    REPO_ROOT / "agents",
    REPO_ROOT / "intergrax" / "agents",
    REPO_ROOT / "intergrax" / "runtime",
    REPO_ROOT / "intergrax" / "contracts",
    REPO_ROOT / "intergrax" / "rag",
    REPO_ROOT / "intergrax" / "tools",
    REPO_ROOT / "intergrax" / "skills",
    REPO_ROOT / "intergrax" / "llm_adapters",
)

TIER0_ROOT = REPO_ROOT / "intergrax"


def _is_production(path: Path) -> bool:
    return "tests" not in path.parts


def collect_violations(
    scan_roots: tuple[Path, ...] = SCAN_ROOTS,
    tier0_root: Path = TIER0_ROOT,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    violations: list[str] = []
    for scan_root in scan_roots:
        if not scan_root.is_dir():
            continue
        for path in scan_root.rglob("*.py"):
            if not _is_production(path):
                continue
            rel = path.relative_to(repo_root).as_posix()
            if FORBIDDEN.search(path.read_text(encoding="utf-8")):
                violations.append(rel)
    if tier0_root.is_dir():
        for path in tier0_root.rglob("*.py"):
            if not _is_production(path):
                continue
            rel = path.relative_to(repo_root).as_posix()
            if FORBIDDEN_TIER3.search(path.read_text(encoding="utf-8")):
                violations.append(f"{rel} (imports top-level `applications`)")
    return sorted(set(violations))


def main() -> int:
    violations = collect_violations()
    if violations:
        print("Lower layers must not import applications/ or intergrax.applications:")
        for item in violations:
            print(f"  - {item}")
        return 1
    print("intergrax tier-3 applications import audit: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
