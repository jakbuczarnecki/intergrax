# © Artur Czarnecki. All rights reserved.

"""Shared read-only cache of repository scans for the architecture gates.

Each gate that walks the product tree used to list, read and parse every file
again. This module reads, decodes and parses a file once per process. Entries
are keyed by the absolute path together with the file size and modification
time, so a file in a ``tmp_path`` or a rewritten seeded tree is never served
from a stale entry and never from the entry of the real tree.

Callers must treat the returned ``ast`` trees and lists as read-only. The
listing helper returns an immutable tuple; trees are shared, so a caller must
not mutate nodes (no parent links, no transformers).
"""

from __future__ import annotations

import ast
from pathlib import Path

_SOURCE: dict[tuple[str, int, int, str], str] = {}
_TREES: dict[tuple[str, int, int, str], ast.AST] = {}
_LISTINGS: dict[tuple[str, str], tuple[Path, ...]] = {}


def _key(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return (str(path), st.st_size, st.st_mtime_ns)


def read_source(path: Path, encoding: str = "utf-8-sig") -> str:
    """Return the text of ``path`` decoded with ``encoding`` (cached per encoding)."""
    key = (*_key(path), encoding)
    cached = _SOURCE.get(key)
    if cached is None:
        cached = path.read_text(encoding=encoding)
        _SOURCE[key] = cached
    return cached


def parse_tree(path: Path) -> ast.AST:
    """Return the shared, read-only AST of ``path`` (cached)."""
    key = (*_key(path), str(path))
    cached = _TREES.get(key)
    if cached is None:
        cached = ast.parse(read_source(path), filename=str(path))
        _TREES[key] = cached
    return cached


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
