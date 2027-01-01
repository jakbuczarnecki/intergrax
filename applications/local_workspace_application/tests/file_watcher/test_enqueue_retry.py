# © Artur Czarnecki. All rights reserved.

"""The watcher's retry of an enqueue that raised passes the Kafka queue's run id rule."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.integrations.providers.message_bus.kafka.config import KafkaIntegrationConfig
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskStatus
from intergrax.queueing.providers.kafka.kafka_task_queue import KafkaTaskQueue
from intergrax.tools.registry.wiring import ToolWiringContext
from tests.unit.integrations.providers.message_bus.test_kafka import InMemoryKVStore

from local_workspace_application.file_watcher import FileSnapshot, FileWatcherRuntimeConfig, build_file_watcher_runtime
from local_workspace_application.file_watcher.runtime import FileWatcherCycleResult

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.mark.parametrize("delivered_status", [TaskStatus.PENDING, TaskStatus.SUCCEEDED])
def test_the_next_cycle_enqueues_a_batch_whose_publish_raised(tmp_path: Path, delivered_status: TaskStatus) -> None:
    producer, kv = MagicMock(), InMemoryKVStore()
    producer.publish.side_effect = [RuntimeError("no delivery report"), None]
    queue = KafkaTaskQueue(producer=producer, config=KafkaIntegrationConfig(), kv_store=kv)
    snapshot = FileSnapshot(path=str((tmp_path / "a.txt").resolve()), size_bytes=1, modified_time_ns=1)
    cycles: list[tuple[FileSnapshot, ...]] = [(), (snapshot,), (snapshot,), (snapshot,)]
    snapshots = iter(cycles)

    def provide(allowed_roots: frozenset[str]) -> tuple[FileSnapshot, ...]:
        return next(snapshots)

    runtime = build_file_watcher_runtime(
        config=FileWatcherRuntimeConfig(
            tenant_id="tenant-a",
            principal_id="operator-a",
            workspace_id="workspace-a",
            collection_id="collection-a",
            allowed_roots=frozenset({str(tmp_path.resolve())}),
            debounce_seconds=1.0,
            max_batch_wait_seconds=10.0,
        ),
        wiring_context=ToolWiringContext(message_bus=queue),
        snapshot_provider=provide,
    )
    runtime.initialize()
    runtime.poll_once(now_monotonic=1.0)
    failed = runtime.poll_once(now_monotonic=3.0)
    assert failed.status == "enqueue_failed"
    [task_key] = [key for _, key in kv._data if key.endswith(":status")]
    # A publish that raised may still have been delivered and settled meanwhile.
    kv.set("tenant-a", task_key, delivered_status.value.encode("utf-8"))

    retried = runtime.poll_once(now_monotonic=4.0)

    assert retried.status == "enqueued"
    handle = TaskHandle(task_id=retried.task_id or "", provider="kafka", tenant_id="tenant-a")
    assert queue.get_status(handle) == delivered_status
    assert producer.publish.call_count == (2 if delivered_status is TaskStatus.PENDING else 1)


@pytest.mark.parametrize("settled", [TaskStatus.FAILED, TaskStatus.DEAD_LETTERED])
def test_a_failed_run_id_that_is_not_published_again_is_not_reported_as_enqueued(
    tmp_path: Path, settled: TaskStatus
) -> None:
    producer, kv = MagicMock(), InMemoryKVStore()
    queue = KafkaTaskQueue(producer=producer, config=KafkaIntegrationConfig(), kv_store=kv)
    snapshot = FileSnapshot(path=str((tmp_path / "a.txt").resolve()), size_bytes=1, modified_time_ns=1)
    config = FileWatcherRuntimeConfig(
        tenant_id="tenant-a",
        principal_id="operator-a",
        workspace_id="workspace-a",
        collection_id="collection-a",
        allowed_roots=frozenset({str(tmp_path.resolve())}),
        debounce_seconds=1.0,
        max_batch_wait_seconds=10.0,
    )

    def run_from_older_baseline() -> FileWatcherCycleResult:
        snapshots = iter([(), (snapshot,)])
        runtime = build_file_watcher_runtime(
            config=config,
            wiring_context=ToolWiringContext(message_bus=queue),
            snapshot_provider=lambda allowed_roots: next(snapshots),
        )
        runtime.initialize()
        runtime.poll_once(now_monotonic=1.0)
        result = runtime.flush_if_due(now_monotonic=3.0)
        if result.status == "enqueue_failed":
            assert runtime.export_checkpoint().pending_changes
        return result

    assert run_from_older_baseline().status == "enqueued"
    [task_key] = [key for _, key in kv._data if key.endswith(":status")]
    kv.set("tenant-a", task_key, settled.value.encode("utf-8"))

    repeated = run_from_older_baseline()

    assert repeated.status == "enqueue_failed"
    assert repeated.error_id == "background_ingest_task_settled_failed"
    assert repeated.pending_change_count == 1
    assert producer.publish.call_count == 1
