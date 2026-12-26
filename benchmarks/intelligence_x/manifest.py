# © Artur Czarnecki. All rights reserved.

"""Versioned population manifests with content hashes."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from benchmarks.intelligence_x import SUITE_VERSION
from benchmarks.intelligence_x.contamination import fingerprint
from benchmarks.intelligence_x.loader import SUITE_ROOT
from benchmarks.intelligence_x.schema import StrictModel, TaskSpec
from benchmarks.intelligence_x.vocabulary import OPEN_POPULATIONS, SEALED_POPULATIONS, Family, Population
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import Field, model_validator


class OpenEntry(StrictModel):
    task_id: str
    version: int
    family: Family
    content_hash: str
    skeleton_hash: str


class SealedEntry(StrictModel):
    """Salted commitment only: no id, content or fingerprint of a sealed task."""

    family: Family
    commitment: str


class Manifest(StrictModel):
    population: Population
    suite_version: str
    state: Literal["open", "empty_slot", "sealed"]
    open_entries: tuple[OpenEntry, ...] = ()
    sealed_entries: tuple[SealedEntry, ...] = ()
    custodian: str | None = None
    sealed_at: datetime | None = None
    declared_hash: str = Field(default="")

    @model_validator(mode="after")
    def _coherent(self) -> Manifest:
        sealed = self.population in SEALED_POPULATIONS
        if sealed == (self.state == "open") or (sealed and self.open_entries):
            raise ValueError("sealed populations never carry open entries")
        if not sealed and self.sealed_entries:
            raise ValueError("open populations carry no sealed entries")
        if self.state == "empty_slot" and (self.sealed_entries or self.custodian):
            raise ValueError("an empty slot holds nothing")
        if self.state == "sealed" and not (self.sealed_entries and self.custodian and self.sealed_at):
            raise ValueError("a sealed manifest needs entries, custodian and time")
        if self.declared_hash and self.declared_hash != self.manifest_hash:
            raise ValueError("manifest hash mismatch")
        return self

    @property
    def manifest_hash(self) -> str:
        return stable_payload_hash(self.model_dump(mode="json", exclude={"declared_hash"}))

    def serialized(self) -> str:
        return self.model_copy(update={"declared_hash": self.manifest_hash}).model_dump_json(indent=2) + "\n"


def open_manifest(population: Population, tasks: Sequence[TaskSpec]) -> Manifest:
    if population not in OPEN_POPULATIONS:
        raise ValueError("only development and tuning are open")
    entries = tuple(
        OpenEntry(
            task_id=t.task_id,
            version=t.version,
            family=t.family,
            content_hash=t.content_hash,
            skeleton_hash=fingerprint(t).skeleton_hash,
        )
        for t in sorted(tasks, key=lambda t: t.task_id)
    )
    return Manifest(population=population, suite_version=SUITE_VERSION, state="open", open_entries=entries)


def manifest_path(population: Population) -> Path:
    return SUITE_ROOT / "manifests" / f"{population.value}.json"


def load_manifest(path: Path) -> Manifest:
    manifest = Manifest.model_validate_json(path.read_bytes())
    if not manifest.declared_hash:
        raise ValueError("manifest has no declared hash")
    return manifest
