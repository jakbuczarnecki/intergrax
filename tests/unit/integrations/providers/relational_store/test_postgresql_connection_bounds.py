# © Artur Czarnecki. All rights reserved.

"""TCP keepalive defaults and the optional statement timeout of PostgreSQL connections."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.integrations.providers.relational_store.postgresql.config import (
    PostgreSQLIntegrationConfig,
)
from intergrax.integrations.providers.relational_store.postgresql.session import (
    PostgreSQLConnectionProvider,
)

psycopg = pytest.importorskip("psycopg")

pytestmark = pytest.mark.unit

_KEEPALIVES = {"keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 3}


def _connect_arguments(monkeypatch: pytest.MonkeyPatch, dsn: str, **config: Any) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []

    class _Connection:
        def execute(self, *_args: object) -> None:
            return None

        def commit(self) -> None:
            return None

    def connect(_dsn: str, **kwargs: Any) -> _Connection:
        calls.append(kwargs)
        return _Connection()

    monkeypatch.setattr(psycopg, "connect", connect)
    PostgreSQLConnectionProvider(PostgreSQLIntegrationConfig(dsn=dsn, **config)).open_configured_connection()
    [arguments] = calls
    arguments.pop("row_factory")
    return arguments


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("PGSERVICE", "PGOPTIONS", "INTERGRAX_POSTGRESQL_STATEMENT_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)


def test_keepalives_are_set_and_no_statement_timeout_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _connect_arguments(monkeypatch, "postgresql://db/app") == _KEEPALIVES


def test_a_keepalive_of_the_dsn_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    arguments = _connect_arguments(monkeypatch, "host=db keepalives_idle=600 keepalives_count=9")

    assert arguments == {"keepalives_interval": 10}


@pytest.mark.parametrize("source", ["dsn", "environment"])
def test_a_service_definition_gets_no_defaults(monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    if source == "environment":
        monkeypatch.setenv("PGSERVICE", "app")

    assert _connect_arguments(monkeypatch, "service=app" if source == "dsn" else "host=db") == {}


@pytest.mark.parametrize(
    ("dsn", "environment", "expected"),
    [
        ("host=db", None, "-c statement_timeout=1500"),
        ("host=db", "-c work_mem=8MB", "-c work_mem=8MB -c statement_timeout=1500"),
        ("host=db options='-c jit=off'", "-c work_mem=8MB", "-c jit=off -c statement_timeout=1500"),
    ],
)
def test_statement_timeout_is_a_startup_option_and_keeps_the_others(
    monkeypatch: pytest.MonkeyPatch, dsn: str, environment: str | None, expected: str
) -> None:
    if environment is not None:
        monkeypatch.setenv("PGOPTIONS", environment)

    arguments = _connect_arguments(monkeypatch, dsn, statement_timeout_seconds=1.5)

    assert arguments["options"] == expected


def test_statement_timeout_comes_from_the_environment_and_must_be_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert PostgreSQLIntegrationConfig.from_env().statement_timeout_seconds is None
    monkeypatch.setenv("INTERGRAX_POSTGRESQL_STATEMENT_TIMEOUT_SECONDS", "45")
    assert PostgreSQLIntegrationConfig.from_env().statement_timeout_seconds == 45.0
    with pytest.raises(ValueError):
        PostgreSQLIntegrationConfig(statement_timeout_seconds=0)
