"""Serialize SQLite schema migrations across threads and processes.

A migration that reads ``PRAGMA table_info`` and then runs ``ALTER TABLE ... ADD COLUMN``
is a check-then-act sequence. Without a write lock two openers of the same database file can
both see the column missing and the second ``ALTER`` fails. ``locked_schema_migration`` takes
the write lock first (``BEGIN IMMEDIATE``), so every check in its body is made while no other
writer can change the schema, and commits or rolls back at the end.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def locked_schema_migration(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run the body inside one ``BEGIN IMMEDIATE`` transaction on ``conn``.

    The connection must not be inside a transaction yet. Waiting for the lock follows the
    connection's own busy timeout. The connection's own context manager ends the transaction:
    commit when the body returns, rollback when it raises. The connection stays open.
    """
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
