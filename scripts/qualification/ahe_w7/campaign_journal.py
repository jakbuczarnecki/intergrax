# © Artur Czarnecki. All rights reserved.

"""Append-only W7 campaign journal: one JSON record per line, each digest chained to the one before."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

JOURNAL_SCHEMA_VERSION = "ahe_w7_journal.v1"


class JournalCorruptError(RuntimeError):
    """The journal cannot be trusted; the campaign does not continue on it."""


class JournalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ahe_w7_journal.v1"] = JOURNAL_SCHEMA_VERSION
    seq: int = Field(ge=0)
    kind: str
    key: str
    payload: dict[str, JsonValue]
    digest: str


def _digest(previous: str, seq: int, kind: str, key: str, payload: dict[str, JsonValue]) -> str:
    return stable_payload_hash({"previous": previous, "seq": seq, "kind": kind, "key": key, "payload": payload})


class CampaignJournal:
    """Records survive a restart; a changed, reordered or removed record refuses the whole journal.

    A last line without its newline was never acknowledged (the process died while writing it) and
    is dropped.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._records: list[JournalRecord] = []
        self._load()

    def _load(self) -> None:
        if not self._path.is_file():
            return
        data = self._path.read_bytes()
        complete = data[: data.rfind(b"\n") + 1]
        previous = ""
        for number, line in enumerate(complete.splitlines()):
            try:
                record = JournalRecord.model_validate_json(line)
            except ValidationError as exc:
                raise JournalCorruptError(f"journal line {number} is unreadable") from exc
            expected = _digest(previous, number, record.kind, record.key, record.payload)
            if record.seq != number or record.digest != expected:
                raise JournalCorruptError(f"journal line {number} does not match its digest chain")
            self._records.append(record)
            previous = record.digest
        if len(complete) != len(data):
            with self._path.open("r+b") as handle:
                handle.truncate(len(complete))

    def append(self, kind: str, key: str, payload: dict[str, JsonValue]) -> JournalRecord:
        previous = self._records[-1].digest if self._records else ""
        seq = len(self._records)
        record = JournalRecord(
            seq=seq, kind=kind, key=key, payload=payload, digest=_digest(previous, seq, kind, key, payload)
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("ab") as handle:
            handle.write(record.model_dump_json().encode("utf-8") + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._records.append(record)
        return record

    def records(self, kind: str, key: str | None = None) -> tuple[JournalRecord, ...]:
        return tuple(item for item in self._records if item.kind == kind and (key is None or item.key == key))

    def first(self, kind: str, key: str | None = None) -> JournalRecord | None:
        found = self.records(kind, key)
        return found[0] if found else None
