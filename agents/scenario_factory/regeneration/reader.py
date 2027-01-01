# © Artur Czarnecki. All rights reserved.

"""The file access of a generating run: everything but the hand-built version (HP-8).

The host hands a generating run this reader instead of the file system. A run that reads files
by other means is outside what this class can refuse; such a host also removes ``hidden_paths``
from the working tree of the run.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path, PurePosixPath

from agents.scenario_factory.persistence import SfxScope

from .comparison import find_run
from .errors import RegenerationRefusalCode, RegenerationRefused
from .service import RegenerationComparisons


class GeneratingRunReader:
    def __init__(
        self,
        comparisons: RegenerationComparisons,
        scope: SfxScope,
        scenario_id: str,
        *,
        run_id: str,
        root: Path,
        clock: Callable[[], datetime],
    ) -> None:
        self._comparisons = comparisons
        self._scope = scope
        self._scenario_id = scenario_id
        self._run_id = run_id
        self._root = root.resolve()
        self._clock = clock
        # Fails now when the run was never started.
        find_run(comparisons.record(scope, scenario_id), run_id)

    def read_bytes(self, path: str) -> bytes:
        """``path`` is relative to the root; a refused attempt is recorded on the run."""
        record = self._comparisons.record(self._scope, self._scenario_id)
        hidden = [_folded(PurePosixPath(item).parts) for item in record.frozen.hidden_paths]
        requested = PurePosixPath(path.replace("\\", "/"))
        if _is_hidden(_folded(requested.parts), hidden):
            raise self._refused(path, RegenerationRefusalCode.HAND_BUILT_ACCESS)
        if not _is_plain(requested):
            raise self._refused(path, RegenerationRefusalCode.OUTSIDE_TREE)
        target = (self._root / requested).resolve()
        if not target.is_relative_to(self._root):
            raise self._refused(path, RegenerationRefusalCode.OUTSIDE_TREE)
        # Again after links are followed.
        if _is_hidden(_folded(target.relative_to(self._root).parts), hidden):
            raise self._refused(path, RegenerationRefusalCode.HAND_BUILT_ACCESS)
        if find_run(record, self._run_id).finished_at is not None:
            raise RegenerationRefused(RegenerationRefusalCode.RUN_STATE, f"run {self._run_id!r} is finished")
        if not target.is_file():
            raise RegenerationRefused(RegenerationRefusalCode.NOT_FOUND, f"{path!r}: no such file in the run tree")
        return target.read_bytes()

    def _refused(self, path: str, code: RegenerationRefusalCode) -> RegenerationRefused:
        reason = "HAND_BUILT" if code is RegenerationRefusalCode.HAND_BUILT_ACCESS else "OUTSIDE_TREE"
        self._comparisons.record_refused_read(
            self._scope, self._scenario_id, run_id=self._run_id, path=path, reason=reason, clock=self._clock
        )
        return RegenerationRefused(code, f"{path!r}: a generating run may not read this; the attempt is recorded")


def _folded(parts: tuple[str, ...]) -> tuple[str, ...]:
    # Windows opens "Name", "name." and "name " as the same file.
    return tuple(part.rstrip(". ").casefold() or part for part in parts)


def _is_hidden(parts: tuple[str, ...], hidden: list[tuple[str, ...]]) -> bool:
    """Also a copy of the folder deeper in the tree, and the history that holds it."""
    if ".git" in parts:
        return True
    return any(
        parts[start : start + len(item)] == item for item in hidden for start in range(len(parts) - len(item) + 1)
    )


def _is_plain(path: PurePosixPath) -> bool:
    if path.is_absolute() or not path.parts or "\x00" in str(path):
        return False
    return all(part != ".." and ":" not in part and not part.endswith((".", " ")) for part in path.parts)
