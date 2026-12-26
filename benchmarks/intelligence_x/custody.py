# © Artur Czarnecki. All rights reserved.

"""Sealing tool and hash-chained reveal log for the independent custodian.

Sealed content never enters a Git work tree and no error message quotes it.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from benchmarks.intelligence_x import SUITE_VERSION
from benchmarks.intelligence_x.contamination import find_overlaps, fingerprint
from benchmarks.intelligence_x.loader import load_open_population, load_task_directory
from benchmarks.intelligence_x.manifest import Manifest, SealedEntry
from benchmarks.intelligence_x.schema import StrictModel, TaskSpec
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, SEALED_POPULATIONS, Population
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import Field

GENESIS_HASH = "sha256:" + "0" * 64


class CustodyError(Exception):
    pass


class CustodyAction(StrEnum):
    SEALED = "sealed"
    ACCESSED = "accessed"
    BASELINE_RUN = "baseline_run"
    REVEALED = "revealed"
    AGGREGATE_RELEASED = "aggregate_released"
    INVALIDATED = "invalidated"


class LogEntry(StrictModel):
    sequence: int = Field(ge=1)
    at: datetime
    actor: str = Field(min_length=1)
    action: CustodyAction
    population: Population
    manifest_hash: str
    purpose: str = Field(min_length=1)
    authority: str = Field(min_length=1)
    previous_hash: str
    entry_hash: str

    def computed_hash(self) -> str:
        return stable_payload_hash(self.model_dump(mode="json", exclude={"entry_hash"}))


def read_log(path: Path) -> tuple[LogEntry, ...]:
    """Parse and verify the chain: order, links and every entry hash."""
    if not path.exists():
        return ()
    entries: list[LogEntry] = []
    previous = GENESIS_HASH
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        entry = LogEntry.model_validate_json(line)
        if entry.sequence != number or entry.previous_hash != previous or entry.entry_hash != entry.computed_hash():
            raise CustodyError(f"reveal log broken at line {number}")
        entries.append(entry)
        previous = entry.entry_hash
    return tuple(entries)


def append_log(
    path: Path,
    *,
    actor: str,
    action: CustodyAction,
    population: Population,
    manifest_hash: str,
    purpose: str,
    authority: str,
) -> LogEntry:
    existing = read_log(path)
    draft = LogEntry(
        sequence=len(existing) + 1,
        at=datetime.now(UTC),
        actor=actor,
        action=action,
        population=population,
        manifest_hash=manifest_hash,
        purpose=purpose,
        authority=authority,
        previous_hash=existing[-1].entry_hash if existing else GENESIS_HASH,
        entry_hash="",
    )
    entry = draft.model_copy(update={"entry_hash": draft.computed_hash()})
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(entry.model_dump_json() + "\n")
    return entry


def require_outside_git(directory: Path) -> Path:
    resolved = directory.resolve()
    if any((candidate / ".git").exists() for candidate in (resolved, *resolved.parents)):
        raise CustodyError("sealed material must be kept outside any Git work tree")
    return resolved


def _commitment(salt: str, task: TaskSpec) -> str:
    return stable_payload_hash({"salt": salt, "task": task.model_dump(mode="json")})


def _sealed_manifest(
    population: Population, tasks: Sequence[TaskSpec], salt: str, custodian: str, sealed_at: datetime
) -> Manifest:
    entries = sorted(
        (SealedEntry(family=t.family, commitment=_commitment(salt, t)) for t in tasks), key=lambda e: e.commitment
    )
    return Manifest(
        population=population,
        suite_version=SUITE_VERSION,
        state="sealed",
        sealed_entries=tuple(entries),
        custodian=custodian,
        sealed_at=sealed_at,
    )


def seal(
    *,
    population: Population,
    tasks_directory: Path,
    store: Path,
    public_manifest: Path,
    custodian: str,
    authority: str,
    other_sealed_tasks: Sequence[Path] = (),
) -> Manifest:
    """Validate, prove disjointness, commit with a secret salt and log the sealing."""
    if population not in SEALED_POPULATIONS:
        raise CustodyError("only wave qualification and final held-out are sealed")
    source = require_outside_git(tasks_directory)
    target = require_outside_git(store)
    if (target / "salt").exists():
        raise CustodyError("store already sealed; re-sealing needs a new store")
    try:
        tasks = load_task_directory(source)
        against = [t for path in other_sealed_tasks for t in load_task_directory(require_outside_git(path))]
    except ValueError as exc:
        raise CustodyError(f"invalid sealed task files ({type(exc).__name__}); validate them locally") from None
    if not tasks:
        raise CustodyError("no tasks to seal")
    open_tasks = [t for p in OPEN_POPULATIONS for t in load_open_population(p)]
    mine = {t.task_id for t in tasks}
    overlaps = [
        o
        for o in find_overlaps([fingerprint(t) for t in (*tasks, *open_tasks, *against)])
        if o.left in mine or o.right in mine
    ]
    if overlaps:
        raise CustodyError(
            f"{len(overlaps)} overlaps with this or another population: {sorted({o.reason for o in overlaps})}"
        )
    salt = secrets.token_hex(32)
    manifest = _sealed_manifest(population, tasks, salt, custodian, datetime.now(UTC))
    target.mkdir(parents=True, exist_ok=True)
    (target / "salt").write_text(salt, encoding="utf-8")
    bundle = [t.model_dump(mode="json") for t in tasks]
    (target / "tasks").mkdir()
    (target / "tasks" / "sealed.json").write_text(json.dumps(bundle), encoding="utf-8")
    public_manifest.write_text(manifest.serialized(), encoding="utf-8", newline="\n")
    append_log(
        target / "reveal_log.jsonl",
        actor=custodian,
        action=CustodyAction.SEALED,
        population=population,
        manifest_hash=manifest.manifest_hash,
        purpose="seal population",
        authority=authority,
    )
    return manifest


def verify_seal(store: Path, manifest: Manifest) -> None:
    """Recompute every commitment from the store against the public manifest."""
    salt = (store / "salt").read_text(encoding="utf-8")
    tasks = load_task_directory(store / "tasks")
    if manifest.state != "sealed" or manifest.custodian is None or manifest.sealed_at is None:
        raise CustodyError("manifest is not sealed")
    recomputed = _sealed_manifest(manifest.population, tasks, salt, manifest.custodian, manifest.sealed_at)
    if recomputed.manifest_hash != manifest.manifest_hash:
        raise CustodyError("sealed store does not match the public manifest")
    read_log(store / "reveal_log.jsonl")
