# © Artur Czarnecki. All rights reserved.

"""A Kafka worker writes no task row for a tenant it does not cover, and refuses a padded tenant."""

from __future__ import annotations

import json
import logging

import pytest
from intergrax.integrations.providers.message_bus.kafka.bundle import resolve_kafka_config
from intergrax.queueing.providers.kafka.kafka_delivery import KafkaTenantCoverage, parse_envelope
from intergrax.queueing.providers.kafka.kafka_worker import KafkaWorker
from tests.unit.queueing.test_afs_w7_05_kafka_offset_commit import (
    _TENANT,
    _DrainedError,
    _Harness,
    _message,
)

pytestmark = pytest.mark.unit

_HOST = "host-tenant"
_COVERAGE = KafkaTenantCoverage(
    host_tenant_id=_HOST,
    tenant_ids=frozenset({_HOST, _TENANT}),
    foreign_tenant_task_names=frozenset({"ok", "boom"}),
)


def _run(harness: _Harness, coverage: KafkaTenantCoverage = _COVERAGE) -> None:
    worker = KafkaWorker(
        consumer=harness.consumer,
        registry=harness.registry,
        kv_store=harness.kv,
        config=resolve_kafka_config(),
        lifecycle_emitter=harness.emitter,
        identity_persistence=harness.admission.identity_persistence,
        causal_evidence_persistence=harness.evidence,
        attempt_lifecycle=harness.admission.attempt_lifecycle,
        execution_terminal=harness.admission.execution_terminal,
        tenant_coverage=coverage,
    )
    with pytest.raises(_DrainedError):
        worker.start()


@pytest.mark.parametrize("task_name", ["ok", "boom", "unknown-task", " "])
def test_record_of_an_uncovered_tenant_leaves_its_task_row_and_is_committed(
    task_name: str, caplog: pytest.LogCaptureFixture
) -> None:
    harness = _Harness(_message(task_name=task_name, tenant_id="other-tenant"), _message("t2"))
    harness.kv.data[("other-tenant", "task:t1:status")] = b"PENDING"

    with caplog.at_level(logging.ERROR):
        _run(harness)

    assert [key for key in harness.kv.data if key[0] == "other-tenant"] == [("other-tenant", "task:t1:status")]
    assert harness.kv.data[("other-tenant", "task:t1:status")] == b"PENDING"
    assert harness.calls == ["ok"]
    assert harness.consumer.committed == 2
    assert len(harness.consumer.messages) == 2
    assert "does not cover" in caplog.text
    [refusal] = [
        json.loads(value)
        for (tenant_id, key), value in harness.kv.data.items()
        if tenant_id == _HOST and key.startswith("refused-record:")
    ]
    assert (refusal["tenant_id"], refusal["task_id"], refusal["reason"]) == ("other-tenant", "t1", "tenant_not_covered")


def test_unrecorded_refusal_stays_uncommitted() -> None:
    harness = _Harness(_message(tenant_id="other-tenant"))
    harness.kv.fail_set = lambda key, value: True
    with pytest.raises(ConnectionError):
        _run(harness)
    assert harness.consumer.committed == 0


@pytest.mark.parametrize("tenant_id", [" tenant-a", "tenant-a ", "tenant-a\n"])
def test_envelope_tenant_with_surrounding_blanks_is_unusable(tenant_id: str) -> None:
    assert parse_envelope(_message(tenant_id=tenant_id)) is None


@pytest.mark.parametrize(("configured", "expected"), [(None, 30 * 24 * 3600), (60, 60)])
def test_refusal_entry_has_a_lifetime(configured: int | None, expected: int) -> None:
    class _TtlKV(type(_Harness().kv)):
        ttls: dict[str, int | None] = {}

        def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
            self.ttls[key] = ttl_seconds
            super().set(tenant_id, key, value, ttl_seconds=ttl_seconds)

    harness = _Harness(_message(tenant_id="other-tenant"))
    harness.kv.__class__ = _TtlKV
    coverage = (
        _COVERAGE
        if configured is None
        else KafkaTenantCoverage(host_tenant_id=_HOST, tenant_ids=frozenset({_HOST}), refusal_ttl_seconds=configured)
    )

    _run(harness, coverage)

    [ttl] = [ttl for key, ttl in _TtlKV.ttls.items() if key.startswith("refused-record:")]
    assert ttl == expected


def test_refusal_lifetime_must_be_positive() -> None:
    with pytest.raises(ValueError):
        KafkaTenantCoverage(host_tenant_id=_HOST, tenant_ids=frozenset({_HOST}), refusal_ttl_seconds=0)


@pytest.mark.parametrize("listed", [frozenset(), frozenset({"boom"})])
def test_task_not_listed_for_a_covered_foreign_tenant_is_refused(listed: frozenset[str]) -> None:
    harness = _Harness(_message())
    harness.kv.data[(_TENANT, "task:t1:status")] = b"PENDING"
    coverage = KafkaTenantCoverage(
        host_tenant_id=_HOST, tenant_ids=frozenset({_HOST, _TENANT}), foreign_tenant_task_names=listed
    )

    _run(harness, coverage)

    assert [key for key in harness.kv.data if key[0] == _TENANT] == [(_TENANT, "task:t1:status")]
    assert harness.kv.data[(_TENANT, "task:t1:status")] == b"PENDING"
    assert harness.calls == []
    assert harness.consumer.committed == 1
    [refusal] = [json.loads(v) for (t, k), v in harness.kv.data.items() if t == _HOST and "refused-record:" in k]
    assert (refusal["tenant_id"], refusal["task_name"], refusal["reason"]) == (_TENANT, "ok", "tenant_not_covered")


def test_coverage_without_a_list_runs_only_the_host_tenant() -> None:
    coverage = KafkaTenantCoverage(host_tenant_id=_HOST, tenant_ids=frozenset({_HOST, _TENANT}))

    assert coverage.admits(_HOST, "ok")
    assert not coverage.admits(_TENANT, "ok")
    assert not coverage.admits("other-tenant", "ok")


def test_a_coverage_without_its_host_tenant_is_refused() -> None:
    with pytest.raises(ValueError, match="host_tenant_id"):
        KafkaTenantCoverage(host_tenant_id=_HOST, tenant_ids=frozenset({_TENANT}))


@pytest.mark.parametrize("bad", ["", "  ", "acme ", " acme", "acme\n"])
@pytest.mark.parametrize("as_host", [True, False])
def test_a_blank_or_padded_tenant_id_is_refused(bad: str, as_host: bool) -> None:
    host = bad if as_host else _HOST
    with pytest.raises(ValueError, match="blank or padded"):
        KafkaTenantCoverage(host_tenant_id=host, tenant_ids=frozenset({host, bad}))
