# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Unit tests for Cassandra integration provider (Phase M.6 P2)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from intergrax.integrations._shared.conformance import (
    assert_conditional_document_store,
    assert_document_store,
)
from intergrax.integrations.contracts.base import IntegrationCategory, IntegrationConfigurationError
from intergrax.integrations.contracts.document_store import DocumentRecord
from intergrax.integrations.providers.document_store.cassandra.bundle import (
    CassandraIntegrationBundle,
    create_cassandra_document_store,
    create_cassandra_document_store_integration,
    create_cassandra_integration,
)
from intergrax.integrations.providers.document_store.cassandra.config import (
    ENV_CASSANDRA_CONTACT_POINTS,
    ENV_CASSANDRA_KEYSPACE,
    CassandraIntegrationConfig,
)
from intergrax.integrations.providers.document_store.cassandra.integration import CassandraDocumentStoreIntegration
from intergrax.integrations.providers.document_store.cassandra.register import register_cassandra_integration
from intergrax.integrations.providers.document_store.cassandra.runtime_events import (
    runtime_event_persistence_from_cassandra,
)
from intergrax.integrations.registry.bootstrap import register_default_integrations, reset_default_integrations_state
from intergrax.integrations.registry.catalog import clear_catalog
from intergrax.integrations.registry.factory import resolve
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.events.stores.document_backed_runtime_event_store import (
    DocumentBackedRuntimeEventStore,
)

pytestmark = pytest.mark.unit

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_CASSANDRA_PKG = _PROJECT_ROOT / "intergrax" / "integrations" / "providers" / "cassandra"
_THIS_TEST = Path(__file__).resolve()
_SCAN_ROOTS = ("intergrax", "applications", "agents", "tests")
_SKIP_DIR_NAMES = {".venv", "build", "__pycache__", "node_modules"}
_FORBIDDEN_OUTSIDE_PROVIDER = (
    "CassandraCqlClient(",
    "CassandraDocumentStoreIntegration(",
    "integrations.providers.cassandra.client",
    "integrations.providers.cassandra.opens",
    "import cassandra",
    "from cassandra",
)


@pytest.fixture(autouse=True)
def _clean_catalog() -> None:
    clear_catalog()
    reset_default_integrations_state()
    yield
    clear_catalog()
    reset_default_integrations_state()


@dataclass
class _FakePrepared:
    query: str


@dataclass
class _FakeRow:
    payload: str = ""
    row_key: str = ""


class _FakeLwtResult:
    def __init__(self, *, was_applied: bool) -> None:
        self._was_applied = was_applied

    @property
    def was_applied(self) -> bool:
        return self._was_applied


class _FakeResult:
    def __init__(self, rows: Iterable[_FakeRow] | _FakeRow | None) -> None:
        if rows is None:
            self._rows: list[_FakeRow] = []
        elif isinstance(rows, _FakeRow):
            self._rows = [rows]
        else:
            self._rows = list(rows)

    def one(self) -> _FakeRow | None:
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


class _FakeSession:
    def __init__(self) -> None:
        self.storage: dict[tuple[str, str], str] = {}
        self.prepared: list[str] = []
        self.executions: list[tuple[str, tuple[Any, ...]]] = []
        self.shutdown_called = False
        self.cluster = MagicMock()

    def prepare(self, query: str) -> _FakePrepared:
        self.prepared.append(query)
        return _FakePrepared(query=query)

    def execute(self, statement: _FakePrepared, params: tuple[Any, ...] = ()) -> _FakeResult:
        self.executions.append((statement.query, params))
        query = statement.query
        if query.startswith("SELECT payload FROM"):
            partition_key, row_key = params
            payload = self.storage.get((str(partition_key), str(row_key)))
            if payload is None:
                return _FakeResult(None)
            return _FakeResult(_FakeRow(payload=payload))
        if query.startswith("INSERT INTO"):
            if "IF NOT EXISTS" in query:
                if "USING TTL" in query:
                    partition_key, row_key, payload, _ttl = params
                else:
                    partition_key, row_key, payload = params
                key = (str(partition_key), str(row_key))
                if key in self.storage:
                    return _FakeLwtResult(was_applied=False)
                self.storage[key] = str(payload)
                return _FakeLwtResult(was_applied=True)
            if "USING TTL" in query:
                partition_key, row_key, payload, _ttl = params
            else:
                partition_key, row_key, payload = params
            self.storage[(str(partition_key), str(row_key))] = str(payload)
            return _FakeResult([])
        if query.startswith("DELETE FROM") and " IF payload = " in query:
            partition_key, row_key, expected_payload = params
            key = (str(partition_key), str(row_key))
            current = self.storage.get(key)
            if current != str(expected_payload):
                return _FakeLwtResult(was_applied=False)
            self.storage.pop(key, None)
            return _FakeLwtResult(was_applied=True)
        if query.startswith("DELETE FROM"):
            partition_key, row_key = params
            self.storage.pop((str(partition_key), str(row_key)), None)
            return _FakeResult([])
        if query.startswith("UPDATE") and " IF payload = " in query:
            if "USING TTL" in query:
                _ttl, replacement_payload, partition_key, row_key, expected_payload = params
            else:
                replacement_payload, partition_key, row_key, expected_payload = params
            key = (str(partition_key), str(row_key))
            current = self.storage.get(key)
            if current != str(expected_payload):
                return _FakeLwtResult(was_applied=False)
            self.storage[key] = str(replacement_payload)
            return _FakeLwtResult(was_applied=True)
        if query.startswith("SELECT row_key, payload FROM"):
            partition_key = str(params[0])
            *bounds, limit = params[1:]
            remaining = list(bounds)
            ge = remaining.pop(0) if "row_key >=" in query else None
            gt = remaining.pop(0) if "row_key >" in query.replace("row_key >=", "") else None
            lt = remaining.pop(0) if "row_key <" in query and "row_key <=" not in query else None
            le = remaining.pop(0) if "row_key <=" in query else None
            assert not remaining, query
            rows = []
            for (pk, rk), payload in sorted(self.storage.items()):
                if pk != partition_key:
                    continue
                if ge is not None and rk < str(ge):
                    continue
                if gt is not None and rk <= str(gt):
                    continue
                if le is not None and rk > str(le):
                    continue
                if lt is not None and rk >= str(lt):
                    continue
                rows.append(_FakeRow(row_key=rk, payload=payload))
                if len(rows) >= int(limit):
                    break
            return _FakeResult(rows)
        raise AssertionError(f"Unexpected CQL in fake session: {query}")

    def shutdown(self) -> None:
        self.shutdown_called = True


def _cassandra_config() -> CassandraIntegrationConfig:
    return CassandraIntegrationConfig(
        contact_points="127.0.0.1",
        keyspace="intergrax",
        table="intergrax_documents",
        user="cassandra",
        password="secret",
    )


def _session_factory(session: _FakeSession | None = None):
    fake = session or _FakeSession()

    def _factory() -> _FakeSession:
        return fake

    return _factory, fake


def _iter_python_files(*roots: str):
    for root_name in roots:
        root = _PROJECT_ROOT / root_name
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            if any(part in _SKIP_DIR_NAMES for part in path.parts):
                continue
            yield path


def test_cassandra_driver_only_imported_in_opens_module() -> None:
    violations: list[str] = []
    for path in _CASSANDRA_PKG.glob("*.py"):
        if path.name == "opens.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "cassandra" in text:
            violations.append(path.name)
    assert violations == []


def test_cassandra_not_constructed_outside_provider_package() -> None:
    violations: list[str] = []
    for path in _iter_python_files(*_SCAN_ROOTS):
        if path.resolve() == _THIS_TEST.resolve():
            continue
        if _CASSANDRA_PKG in path.parents:
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in _FORBIDDEN_OUTSIDE_PROVIDER:
            if pattern in text:
                violations.append(f"{path.relative_to(_PROJECT_ROOT).as_posix()}: {pattern}")
    assert violations == []


def test_cassandra_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_CASSANDRA_CONTACT_POINTS, "10.0.0.1,10.0.0.2")
    monkeypatch.setenv(ENV_CASSANDRA_KEYSPACE, "events")
    config = CassandraIntegrationConfig.from_env()
    assert config.contact_points_list() == ["10.0.0.1", "10.0.0.2"]
    assert config.qualified_table() == "events.intergrax_documents"


def test_cassandra_config_requires_contact_points_and_keyspace() -> None:
    factory, _ = _session_factory()
    with pytest.raises(IntegrationConfigurationError, match="contact_points"):
        create_cassandra_document_store(keyspace="ks", contact_points="", session_factory=factory)
    with pytest.raises(IntegrationConfigurationError, match="keyspace"):
        create_cassandra_document_store(
            contact_points="127.0.0.1",
            keyspace="",
            session_factory=factory,
        )


def test_put_and_get_round_trip() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()

    store.put(
        DocumentRecord(
            partition_key="tenant-1",
            row_key="evt-1",
            data={"status": "ok", "count": 2},
        )
    )
    doc = store.get("tenant-1", "evt-1")

    assert doc is not None
    assert doc.data["status"] == "ok"
    assert doc.data["count"] == 2
    assert any("INSERT INTO" in query for query, _ in session.executions)
    assert_document_store(store)


def test_get_returns_none_for_missing_row() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()

    assert store.get("tenant-1", "missing") is None


def test_delete_removes_row() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    store.put(DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1}))

    store.delete("t1", "r1")

    assert store.get("t1", "r1") is None
    assert any(query.startswith("DELETE FROM") for query, _ in session.executions)


def test_query_lists_partition_rows() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    store.put(DocumentRecord(partition_key="t1", row_key="a", data={"n": 1}))
    store.put(DocumentRecord(partition_key="t1", row_key="b", data={"n": 2}))
    store.put(DocumentRecord(partition_key="t2", row_key="c", data={"n": 3}))

    result = store.query("t1", limit=10)

    assert result.total == 2
    assert {doc.row_key for doc in result.documents} == {"a", "b"}


def _store_with_rows(keys: list[str], partition: str = "t1"):
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    for key in keys:
        store.put(DocumentRecord(partition_key=partition, row_key=key, data={"k": key}))
    return store, session


def test_query_more_rows_than_limit_returns_cursor_and_pages_fully() -> None:
    keys = [f"r{i:02d}" for i in range(7)]
    store, _ = _store_with_rows(keys)

    first = store.query("t1", limit=3)
    assert [d.row_key for d in first.documents] == keys[:3]
    assert first.next_cursor is not None

    seen = [d.row_key for d in first.documents]
    page = first
    while page.next_cursor is not None:
        page = store.query("t1", limit=3, cursor=page.next_cursor)
        seen.extend(d.row_key for d in page.documents)
    assert seen == keys


def test_query_exact_limit_has_no_cursor() -> None:
    store, _ = _store_with_rows(["a", "b", "c"])
    assert store.query("t1", limit=3).next_cursor is None


def test_query_honours_row_key_upper_bound_and_cursor() -> None:
    store, session = _store_with_rows(["a", "b", "c", "d", "e"])

    first = store.query("t1", limit=2, row_key_upper_bound="d")
    assert [d.row_key for d in first.documents] == ["a", "b"]
    assert first.next_cursor is not None
    second = store.query("t1", limit=2, row_key_upper_bound="d", cursor=first.next_cursor)
    assert [d.row_key for d in second.documents] == ["c", "d"]
    assert second.next_cursor is None
    assert any("row_key <=" in q for q, _ in session.executions)


def test_query_upper_bound_with_prefix_uses_tighter_bound() -> None:
    store, _ = _store_with_rows(["2026-05-01", "2026-05-02", "2026-05-03", "2026-06-01"])
    page = store.query("t1", row_key_prefix="2026-05", row_key_upper_bound="2026-05-03", limit=10)
    assert [d.row_key for d in page.documents] == ["2026-05-01", "2026-05-02", "2026-05-03"]


def test_query_upper_bound_is_inclusive_like_in_memory_store() -> None:
    store, _ = _store_with_rows(["a", "b", "c"])
    page = store.query("t1", row_key_upper_bound="b", limit=10)
    assert [d.row_key for d in page.documents] == ["a", "b"]


def test_query_prefix_end_stays_exclusive_when_bound_is_looser() -> None:
    store, _ = _store_with_rows(["2026-05-01", "2026-06-01"])
    page = store.query("t1", row_key_prefix="2026-05", row_key_upper_bound="2026-12", limit=10)
    assert [d.row_key for d in page.documents] == ["2026-05-01"]


@pytest.mark.parametrize(
    ("prefix", "inside", "outside"),
    [
        ("a:", ["a:", "a:1", "a:\uffff", "a:\uffff1", "a:\U0001f600", "a:\U0010ffff"], ["a", "a;"]),
        ("a\ud7ff", ["a\ud7ff", "a\ud7ff\U0001f600"], ["a\ue000"]),
        ("a\U0010ffff", ["a\U0010ffff", "a\U0010ffff1"], ["b"]),
        ("\U0010ffff", ["\U0010ffff", "\U0010ffff\U0010ffff"], ["z"]),
    ],
)
def test_query_prefix_keeps_every_key_that_starts_with_it(
    prefix: str,
    inside: list[str],
    outside: list[str],
) -> None:
    store, _ = _store_with_rows(inside + outside)

    seen: list[str] = []
    cursor: str | None = None
    while True:
        page = store.query("t1", row_key_prefix=prefix, limit=1, cursor=cursor)
        seen.extend(document.row_key for document in page.documents)
        cursor = page.next_cursor
        if cursor is None:
            break

    assert seen == sorted(inside)


def test_query_cursor_from_other_bound_is_rejected() -> None:
    store, _ = _store_with_rows(["a", "b", "c", "d"])
    first = store.query("t1", limit=1, row_key_upper_bound="d")
    with pytest.raises(ValueError):
        store.query("t1", limit=1, row_key_upper_bound="c", cursor=first.next_cursor)


def test_query_values_stay_bound_parameters() -> None:
    store, session = _store_with_rows(["a", "b"])
    store.query("t1", limit=1, row_key_upper_bound="b'; DROP")
    query, params = session.executions[-1]
    assert "DROP" not in query
    assert "b'; DROP" in params


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sort": ({"path": "n", "direction": "asc"},)},
        {"data_equalities": ({"path": "n", "value": 1},)},
    ],
)
def test_query_unsupported_parameters_raise(kwargs: dict) -> None:
    store, _ = _store_with_rows(["a"])
    with pytest.raises(ValueError, match="does not support"):
        store.query("t1", limit=1, **kwargs)


def test_query_with_row_key_prefix() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    store.put(DocumentRecord(partition_key="t1", row_key="2026-05-01", data={}))
    store.put(DocumentRecord(partition_key="t1", row_key="2026-05-02", data={}))
    store.put(DocumentRecord(partition_key="t1", row_key="2026-06-01", data={}))

    result = store.query("t1", row_key_prefix="2026-05", limit=10)

    assert result.total == 2
    assert all(doc.row_key.startswith("2026-05") for doc in result.documents)


def test_put_with_ttl_uses_ttl_statement() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()

    store.put(
        DocumentRecord(
            partition_key="t1",
            row_key="ttl-row",
            data={"temp": True},
            ttl_seconds=3600,
        )
    )

    assert any("USING TTL" in query for query in session.prepared)


def test_close_shuts_down_session() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()

    store.close()

    assert session.shutdown_called
    session.cluster.shutdown.assert_called_once()
    with pytest.raises(IntegrationConfigurationError, match="closed"):
        store.get("t1", "r1")


def test_create_cassandra_integration_bundle() -> None:
    factory, _ = _session_factory()
    bundle = create_cassandra_integration(**_cassandra_config().model_dump(), session_factory=factory)

    assert isinstance(bundle, CassandraIntegrationBundle)
    assert isinstance(bundle.document_store, CassandraDocumentStoreIntegration)
    assert bundle.cql_client.config.keyspace == "intergrax"


def test_register_and_resolve_via_profile() -> None:
    register_cassandra_integration()
    profile = IntegrationProfile(document_store="cassandra")
    factory, _ = _session_factory()

    store = resolve(
        IntegrationCategory.DOCUMENT_STORE,
        profile=profile,
        config={**_cassandra_config().model_dump(), "session_factory": factory},
    ).as_document_store()

    assert_document_store(store)
    integration = create_cassandra_document_store_integration(client=store, enabled=True)
    assert isinstance(integration, CassandraDocumentStoreIntegration)
    assert integration.as_document_store() is store


def test_register_default_integrations_includes_cassandra() -> None:
    register_default_integrations()
    profile = IntegrationProfile(document_store="cassandra")
    factory, _ = _session_factory()

    store = resolve(
        IntegrationCategory.DOCUMENT_STORE,
        profile=profile,
        config={**_cassandra_config().model_dump(), "session_factory": factory},
    ).as_document_store()

    assert_document_store(store)
    integration = create_cassandra_document_store_integration(client=store, enabled=True)
    assert isinstance(integration, CassandraDocumentStoreIntegration)


def test_opens_creates_driver_session_when_not_injected() -> None:
    config = _cassandra_config()
    mock_session = MagicMock()

    with patch(
        "intergrax.integrations.providers.document_store.cassandra.opens._open_session",
        return_value=mock_session,
    ) as open_mock:
        from intergrax.integrations.providers.document_store.cassandra.opens import open_cassandra_cql_client

        client = open_cassandra_cql_client(config)

    open_mock.assert_called_once_with(config, session_factory=None)
    assert client.config is config


def test_payload_json_encoding() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    store.put(DocumentRecord(partition_key="t1", row_key="r1", data={"nested": {"a": 1}}))

    _, params = next(item for item in session.executions if item[0].startswith("INSERT INTO"))
    payload = params[2]
    assert json.loads(payload) == {"nested": {"a": 1}}


def test_put_if_absent_inserts_missing_row() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    document = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})

    assert store.put_if_absent(document) is True
    assert store.get("t1", "r1") == document


def test_put_if_absent_returns_false_for_existing_row() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    document = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})
    store.put(document)

    assert store.put_if_absent(document) is False


def test_replace_if_match_updates_exact_record() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    expected = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})
    store.put(expected)
    replacement = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 2})

    assert store.replace_if_match(expected=expected, replacement=replacement) is True
    assert store.get("t1", "r1") == replacement


def test_replace_if_match_returns_false_for_payload_mismatch() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    store.put(DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1}))
    expected = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 99})
    replacement = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 2})

    assert store.replace_if_match(expected=expected, replacement=replacement) is False
    assert store.get("t1", "r1") == DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})


def test_replace_if_match_without_ttl_uses_non_ttl_conditional_update() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    expected = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})
    store.put(expected)
    replacement = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 2}, ttl_seconds=None)

    assert store.replace_if_match(expected=expected, replacement=replacement) is True
    assert store.get("t1", "r1") == replacement

    update_executions = [
        (query, params)
        for query, params in session.executions
        if query.startswith("UPDATE") and " IF payload = " in query
    ]
    assert len(update_executions) == 1
    query, params = update_executions[0]
    assert "USING TTL" not in query
    assert params == (
        '{"x":2}',
        "t1",
        "r1",
        '{"x":1}',
    )


def test_replace_if_match_with_ttl_uses_conditional_update_with_ttl() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    expected = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})
    store.put(expected)
    replacement = DocumentRecord(
        partition_key="t1",
        row_key="r1",
        data={"x": 2},
        ttl_seconds=300,
    )

    assert store.replace_if_match(expected=expected, replacement=replacement) is True
    assert store.get("t1", "r1") == DocumentRecord(partition_key="t1", row_key="r1", data={"x": 2})

    update_executions = [
        (query, params)
        for query, params in session.executions
        if query.startswith("UPDATE") and " IF payload = " in query
    ]
    assert len(update_executions) == 1
    query, params = update_executions[0]
    assert query.index("USING TTL") < query.index("SET payload")
    assert "SET payload = ? USING TTL ?" not in query
    assert params == (
        300,
        '{"x":2}',
        "t1",
        "r1",
        '{"x":1}',
    )


def test_replace_if_match_payload_mismatch_with_replacement_ttl_leaves_record_unchanged() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    original = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})
    store.put(original)
    expected = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 99})
    replacement = DocumentRecord(
        partition_key="t1",
        row_key="r1",
        data={"x": 2},
        ttl_seconds=300,
    )

    assert store.replace_if_match(expected=expected, replacement=replacement) is False
    assert store.get("t1", "r1") == original

    update_executions = [
        (query, params)
        for query, params in session.executions
        if query.startswith("UPDATE") and " IF payload = " in query
    ]
    assert len(update_executions) == 1
    query, params = update_executions[0]
    assert query.index("USING TTL") < query.index("SET payload")
    assert params[0] == 300


def test_delete_if_match_deletes_exact_record() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    expected = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})
    store.put(expected)

    assert store.delete_if_match(expected=expected) is True
    assert store.get("t1", "r1") is None


def test_delete_if_match_returns_false_for_payload_mismatch() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    store.put(DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1}))
    expected = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 99})

    assert store.delete_if_match(expected=expected) is False
    assert store.get("t1", "r1") is not None


def test_conditional_operations_propagate_transport_failures() -> None:
    factory, session = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()
    document = DocumentRecord(partition_key="t1", row_key="r1", data={"x": 1})

    with patch.object(session, "execute", side_effect=RuntimeError("cassandra transport failure")):
        with pytest.raises(RuntimeError, match="cassandra transport failure"):
            store.put_if_absent(document)


def test_cassandra_store_satisfies_conditional_document_store_and_runtime_wiring() -> None:
    factory, _ = _session_factory()
    store = create_cassandra_document_store(
        **_cassandra_config().model_dump(), session_factory=factory
    ).as_document_store()

    assert_conditional_document_store(store)
    persistence = runtime_event_persistence_from_cassandra(store)

    assert isinstance(persistence, DocumentBackedRuntimeEventStore)
