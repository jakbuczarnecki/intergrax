# © Artur Czarnecki. All rights reserved.

"""Read-only contamination check of a sealed set against the open populations.

For the custodian. The result holds counts and digests only: no task id, no content.
It writes nothing; a custody log entry, if wanted, is the custodian's ``log`` command.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

from benchmarks.intelligence_x.contamination import find_overlaps, fingerprint
from benchmarks.intelligence_x.custody import CustodyError, commitment, require_outside_git, verify_seal
from benchmarks.intelligence_x.loader import load_open_population, load_task_directory
from benchmarks.intelligence_x.manifest import load_manifest, manifest_path
from benchmarks.intelligence_x.schema import StrictModel
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, Population


class SealedCheck(StrictModel):
    population: Population
    sealed_manifest_hash: str
    open_manifest_hashes: dict[Population, str]
    sealed_tasks: int
    open_tasks: int
    overlaps_with_open: dict[str, int]
    overlaps_within_sealed: dict[str, int]
    overlapping_commitments: tuple[str, ...]
    """Salted commitments, as published in the manifest, of the sealed tasks that overlap."""
    control_detected: bool
    """A renamed copy of an open task was injected in memory and found."""

    @property
    def clean(self) -> bool:
        return self.control_detected and not self.overlaps_with_open and not self.overlaps_within_sealed


def check_sealed(store: Path, public_manifest: Path) -> SealedCheck:
    target = require_outside_git(store)
    try:
        manifest = load_manifest(public_manifest)
        verify_seal(target, manifest)
        sealed = load_task_directory(target / "tasks")
        salt = (target / "salt").read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise CustodyError(f"the sealed store cannot be read ({type(exc).__name__})") from None
    open_tasks = [task for population in OPEN_POPULATIONS for task in load_open_population(population)]
    open_prints = [fingerprint(task) for task in open_tasks]
    sealed_prints = [fingerprint(task) for task in sealed]
    # Sides are tagged by position, so a sealed task that reuses an open id stays recognizable.
    tagged = [replace(p, task_id=f"s{i}") for i, p in enumerate(sealed_prints)]
    tagged += [replace(p, task_id=f"o{i}") for i, p in enumerate(open_prints)]
    across: Counter[str] = Counter()
    within: Counter[str] = Counter()
    hit: set[int] = set()
    for overlap in find_overlaps(tagged):
        sides = [name for name in (overlap.left, overlap.right) if name.startswith("s")]
        if not sides:
            continue
        (within if len(sides) == 2 else across)[overlap.reason] += 1
        hit.update(int(name[1:]) for name in sides)
    same_ids = Counter(task.task_id for task in open_tasks)
    reused = [i for i, task in enumerate(sealed) if task.task_id in same_ids]
    if reused:
        across["same_task_id"] += len(reused)
        hit.update(reused)
    probe = replace(open_prints[0], task_id="probe")
    return SealedCheck(
        population=manifest.population,
        sealed_manifest_hash=manifest.manifest_hash,
        open_manifest_hashes={p: load_manifest(manifest_path(p)).manifest_hash for p in OPEN_POPULATIONS},
        sealed_tasks=len(sealed),
        open_tasks=len(open_tasks),
        overlaps_with_open=dict(across),
        overlaps_within_sealed=dict(within),
        overlapping_commitments=tuple(sorted(commitment(salt, sealed[i]) for i in hit)),
        control_detected=bool(find_overlaps([open_prints[0], probe])),
    )
