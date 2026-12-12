"""Modules AFS-W3G-09 moved out of ``intergrax/applications`` into Tier-0 packages.

A gate or inventory that scans ``intergrax/applications`` (or its ``_shared`` package) covered these
modules before the move and must keep covering them.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Final

RELOCATED_APPLICATION_MODULES: Final[tuple[str, ...]] = (
    "intergrax/application_runtime_graph.py",
    "intergrax/http_auth/__init__.py",
    "intergrax/http_auth/harness_auth.py",
    "intergrax/http_auth/harness_principal.py",
    "intergrax/scaffold/build_deploy_doc.py",
    "intergrax/scaffold/docker_templates.py",
)


def python_files(root: Path) -> Iterable[Path]:
    """Python files of a scan root, which is either a directory or a single module."""
    return (root,) if root.is_file() else root.rglob("*.py")


def relocated_application_module_paths(repo_root: Path) -> tuple[Path, ...]:
    """Absolute paths of the relocated modules; a missing one fails the caller instead of shrinking its scan."""
    paths = tuple(repo_root / relative for relative in RELOCATED_APPLICATION_MODULES)
    missing = [path.as_posix() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"relocated application modules missing: {missing}")
    return paths
