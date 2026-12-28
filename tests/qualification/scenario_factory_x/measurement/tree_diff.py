# © Artur Czarnecki. All rights reserved.

"""The G-4b observation: a text numstat between the generated and the certified tree."""

from __future__ import annotations

import difflib
from pathlib import Path

from agents.scenario_factory.engineering.tree_digest import generated_tree_digest, tree_files

from .records import TreeDiff
from .values import MeasurementRefused


def _lines(content: bytes) -> list[str] | None:
    """``None`` marks a binary file."""
    if b"\0" in content:
        return None
    try:
        return content.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return None


def diff_trees(generated: Path, certified: Path) -> TreeDiff:
    before, after = tree_files(generated), tree_files(certified)
    added = deleted = total = binaries = 0
    for name in sorted(before.keys() | after.keys()):
        old = before[name].read_bytes() if name in before else b""
        new = after[name].read_bytes() if name in after else b""
        old_lines, new_lines = _lines(old), _lines(new)
        if old_lines is None or new_lines is None:
            binaries += old != new
            continue
        total += len(old_lines)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False).get_opcodes():
            if tag != "equal":
                deleted += i2 - i1
                added += j2 - j1
    if total == 0:
        raise MeasurementRefused("the generated tree holds no text line")
    return TreeDiff(
        generated_tree_digest=generated_tree_digest(generated),
        certified_tree_digest=generated_tree_digest(certified),
        added_lines=added,
        deleted_lines=deleted,
        generated_total_lines=total,
        binary_files_changed=binaries,
    )
