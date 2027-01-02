# © Artur Czarnecki. All rights reserved.

"""Identity of the COMPAT-X classifier sources (ECS-S2-01-CLX, S2-F7).

The pins are git blob ids of the classifier modules and of every repository helper they import. A change of one
of them is red until its pin is replaced in the same change, and an import of a helper that is not pinned is red.
Re-pin: ``git hash-object <path>``, recorded with the reason in the ECS-S2-01 records.
"""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_PACKAGE: Final = "tests.qualification.compat_x"
_LOCAL_ROOTS: Final = ("tests", "testing_support")

CLASSIFIER_SOURCE_BLOBS: Final[Mapping[str, str]] = {
    "testing_support/relocated_application_modules.py": "522140d2ad71226cff6ec5533fc883c566ce7389",
    "tests/qualification/compat_x/_compat_x_ast_signals.py": "2047e4f7907f5590f97817ca03db89e90c204e20",
    "tests/qualification/compat_x/_compat_x_classifiers.py": "f50480340abe48a21f945bc2d4d34026b28c034c",
    "tests/qualification/compat_x/_compat_x_clean_registry_state.py": "26f9fb031b0ca72a7222330b01a222c47b78a220",
    "tests/qualification/compat_x/_compat_x_closed_world.py": "83d6ced38922d1111649db8cb8c75f33bc4aabcb",
    "tests/qualification/compat_x/_compat_x_discovery.py": "8d3c5e934466098d102ba40bedbab4839896dde3",
    "tests/qualification/compat_x/_compat_x_inventory.py": "a6f390f2413d2f2f8cab4ac16d1503de43a5419c",
    "tests/qualification/compat_x/_compat_x_registry_analysis.py": "7e830dd0a114b3ed690e4bda262343996e050cdf",
    "tests/qualification/compat_x/_compat_x_shim_authority.py": "275c735fa424d85994d0c5747c7f037205845564",
    "tests/qualification/compat_x/_compat_x_types.py": "bd5926983f7951ee35884e48afc559d46b7a628d",
}


def read_source_bytes(path: str) -> bytes:
    return (_REPO_ROOT / path).read_bytes()


def blob_id(path: str, data: bytes) -> str:
    """The id git would store for ``data`` at ``path``: the line-ending rules of that path apply, as on commit."""
    done = subprocess.run(
        ["git", "hash-object", "--stdin", f"--path={path}"],
        cwd=_REPO_ROOT,
        input=data,
        capture_output=True,
        check=True,
        timeout=60,
    )
    return done.stdout.decode("ascii").strip()


def _imported_modules(tree: ast.Module) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module in (_PACKAGE, "testing_support"):
                yield from (f"{node.module}.{alias.name}" for alias in node.names)
            else:
                yield node.module


def _local_dependencies(source: bytes) -> Iterator[str]:
    for module in _imported_modules(ast.parse(source)):
        if module.split(".")[0] in _LOCAL_ROOTS:
            yield module.replace(".", "/") + ".py"


def identity_violations(
    *,
    pins: Mapping[str, str] = CLASSIFIER_SOURCE_BLOBS,
    read_bytes: Callable[[str], bytes] = read_source_bytes,
) -> list[str]:
    """Every way the sources and the pins disagree; empty means identical."""
    found: set[str] = set()
    for path, pinned in pins.items():
        try:
            data = read_bytes(path)
        except OSError:
            found.add(f"missing_source:{path}")
            continue
        if blob_id(path, data) != pinned:
            found.add(f"changed_without_re_pin:{path}")
        found.update(f"unpinned_dependency:{dep}" for dep in _local_dependencies(data) if dep not in pins)
    return sorted(found)
