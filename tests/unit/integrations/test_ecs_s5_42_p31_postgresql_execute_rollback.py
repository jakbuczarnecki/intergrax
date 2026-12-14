# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-P31 point 9: execute rolls back after an error and re-raises the original error."""

from __future__ import annotations

import pytest
from intergrax.integrations.providers.relational_store.postgresql.adapter import _PostgreSQLRelationalStore

pytestmark = [pytest.mark.unit]


class _Conn:
    def __init__(self, *, rollback_fails: bool = False) -> None:
        self.rollbacks = 0
        self.commits = 0
        self._rollback_fails = rollback_fails

    def execute(self, sql: str, params: object = ()) -> None:
        raise ValueError("statement failed")

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1
        if self._rollback_fails:
            raise OSError("rollback failed")


def _store(conn: _Conn) -> _PostgreSQLRelationalStore:
    return _PostgreSQLRelationalStore(config=None, connection=conn)  # type: ignore[arg-type]


def test_execute_rolls_back_and_reraises_original_error() -> None:
    conn = _Conn()
    with pytest.raises(ValueError, match="statement failed"):
        _store(conn).execute("SELECT 1")
    assert conn.rollbacks == 1
    assert conn.commits == 0


def test_failing_rollback_does_not_hide_the_original_error() -> None:
    conn = _Conn(rollback_fails=True)
    with pytest.raises(ValueError, match="statement failed"):
        _store(conn).execute("SELECT 1")
    assert conn.rollbacks == 1
