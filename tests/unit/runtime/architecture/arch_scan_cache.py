# © Artur Czarnecki. All rights reserved.

"""Shared read-only cache of small facts from repository scans of the architecture gates.

Parsed ASTs are never retained: a full product tree held as ``ast`` nodes costs
about 1.2 GB per process, and the allocator does not give it back. The helpers
here cache only small derived facts (a file listing, the imported module names
of a file); each file is parsed transiently and the tree is dropped at once.

Entries are keyed by absolute path plus file size and mtime, so a file in a
``tmp_path`` or a rewritten seeded tree is never served from a stale entry or
from the entry of the real tree. Returned values are immutable.
"""

from __future__ import annotations

import ast
from pathlib import Path

_LISTINGS: dict[tuple[str, str], tuple[Path, ...]] = {}
_IMPORTS: dict[tuple[str, int, int], tuple[str, ...]] = {}


def rglob_files(root: Path, pattern: str = "*.py") -> tuple[Path, ...]:
    """Return ``root.rglob(pattern)`` in its original order (cached per process).

    Only use this for the real repository tree; a tree that a test creates or
    changes must be listed with ``Path.rglob`` directly.
    """
    key = (str(root), pattern)
    cached = _LISTINGS.get(key)
    if cached is None:
        cached = tuple(root.rglob(pattern))
        _LISTINGS[key] = cached
    return cached


def import_modules(path: Path) -> tuple[str, ...]:
    """Return the module names of every ``import`` / ``from ... import`` in ``path`` (cached).

    The order is that of ``ast.walk``. The file is parsed once; the tree is not kept.
    """
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    cached = _IMPORTS.get(key)
    if cached is None:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
        cached = tuple(modules)
        _IMPORTS[key] = cached
    return cached
