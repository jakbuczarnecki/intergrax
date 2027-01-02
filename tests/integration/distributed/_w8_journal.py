# © Artur Czarnecki. All rights reserved.

"""Observed facts of several W8 processes: one SQLite journal, wall-clock times of one host."""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel


class Event(BaseModel):
    kind: str
    pid: int
    tenant: str
    label: str
    at: float
    detail: str


class NotDistributedProof(AssertionError):
    """The observed run does not show work in two processes at the same time."""


class Journal:
    def __init__(self, path: Path) -> None:
        self._path = path
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS events "
                "(kind TEXT, pid INTEGER, tenant TEXT, label TEXT, at REAL, detail TEXT)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=30)

    def add(self, kind: str, *, tenant: str = "", label: str = "", detail: str = "") -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)",
                (kind, os.getpid(), tenant, label, time.time(), detail),
            )

    def events(self, kind: str | None = None) -> list[Event]:
        with closing(self._connect()) as conn, conn:
            rows = conn.execute("SELECT kind, pid, tenant, label, at, detail FROM events ORDER BY rowid").fetchall()
        found = [Event(kind=row[0], pid=row[1], tenant=row[2], label=row[3], at=row[4], detail=row[5]) for row in rows]
        return found if kind is None else [event for event in found if event.kind == kind]


def wait_for(observed: Callable[[], bool], what: str, *, seconds: float = 180.0) -> None:
    """Wait until the observed state holds; a deadline, never a fixed pause as proof."""
    deadline = time.monotonic() + seconds
    while not observed():
        if time.monotonic() > deadline:
            raise AssertionError(f"not observed within {seconds}s: {what}")
        time.sleep(0.05)


def require_distributed_execution(events: list[Event]) -> frozenset[int]:
    """Process ids of the run, or refusal when no two processes had a task in flight together."""
    intervals: list[tuple[int, float, float]] = []
    ends = {(event.pid, event.label): event.at for event in events if event.kind == "end"}
    for event in events:
        if event.kind == "start" and (event.pid, event.label) in ends:
            intervals.append((event.pid, event.at, ends[(event.pid, event.label)]))
    overlapping = any(
        first[0] != second[0] and first[1] < second[2] and second[1] < first[2]
        for first in intervals
        for second in intervals
    )
    if not overlapping:
        raise NotDistributedProof(
            f"not distributed proof: processes={sorted({pid for pid, _, _ in intervals})}, no concurrent overlap"
        )
    return frozenset(pid for pid, _, _ in intervals)
