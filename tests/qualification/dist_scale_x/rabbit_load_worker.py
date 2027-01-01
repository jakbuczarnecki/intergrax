# © Artur Czarnecki. All rights reserved.

"""One OS process of the product RabbitMQWorker for the load case; deliveries are logged to SQLite."""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path

from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.integrations.providers.message_bus.rabbitmq.bundle import (
    create_rabbitmq_integration,
    create_rabbitmq_worker,
)
from intergrax.queueing.contracts.message_consumer import ReceivedMessage, SettlingMessageConsumer
from intergrax.queueing.worker.registry import (
    TaskExecutionRegistry,
    mark_background_task_without_external_side_effects,
)
from intergrax.runtime.observability.memory_causal_evidence_persistence import (
    InMemoryCausalEvidencePersistence,
)
from intergrax.tools.execution_models import ToolExecutionResult
from pydantic import BaseModel
from tests.qualification.dist_scale_x._p2_support import (
    P2_RABBIT_HOST,
    P2_RABBIT_PASS,
    P2_RABBIT_USER,
)

TASK_NAME = "dist_scale_x.p3.rabbit_worker_load"
HANDLER_SECONDS = 0.2


class DeliveryLog:
    """Deliveries and acknowledgements of all worker processes (SQLite, one connection per call)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        with self._connection() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS delivery "
                "(id INTEGER PRIMARY KEY, task_id TEXT, redelivered INTEGER, worker INTEGER, "
                "settled INTEGER DEFAULT 0)"
            )

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=30.0)
        try:
            with db:
                yield db
        finally:
            db.close()

    def received(self, task_id: str, redelivered: bool, worker_id: int) -> int:
        with self._connection() as db:
            cursor = db.execute(
                "INSERT INTO delivery (task_id, redelivered, worker) VALUES (?, ?, ?)",
                (task_id, int(redelivered), worker_id),
            )
            return int(cursor.lastrowid or 0)

    def settled(self, row: int) -> None:
        with self._connection() as db:
            db.execute("UPDATE delivery SET settled = 1 WHERE id = ?", (row,))

    def deliveries(self) -> list[tuple[str, bool, int]]:
        with self._connection() as db:
            rows = db.execute("SELECT task_id, redelivered, worker FROM delivery ORDER BY id").fetchall()
        return [(str(t), bool(r), int(w)) for t, r, w in rows]

    def unsettled(self, worker_id: int) -> tuple[str, ...]:
        with self._connection() as db:
            rows = db.execute("SELECT task_id FROM delivery WHERE worker = ? AND settled = 0", (worker_id,)).fetchall()
        return tuple(str(row[0]) for row in rows)


class RecordingConsumer:
    """The product consumer, unchanged, with every delivery and acknowledgement logged."""

    def __init__(self, inner: SettlingMessageConsumer, log: DeliveryLog, *, worker_id: int) -> None:
        self._inner = inner
        self._log = log
        self._worker_id = worker_id
        self._row: int | None = None

    def receive(self, *, timeout_seconds: float) -> ReceivedMessage | None:
        message = self._inner.receive(timeout_seconds=timeout_seconds)
        if message is not None:
            task_id = str(json.loads(message.payload)["task_id"])
            self._row = self._log.received(task_id, message.redelivered, self._worker_id)
        return message

    def acknowledge(self) -> None:
        self._inner.acknowledge()
        if self._row is not None:
            self._log.settled(self._row)

    def release(self) -> None:
        self._inner.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True)
    parser.add_argument("--kv-db", required=True)
    parser.add_argument("--delivery-db", required=True)
    # not the OS pid: on Windows the venv launcher and the interpreter have different ones
    parser.add_argument("--worker-id", type=int, required=True)
    args = parser.parse_args()

    class _Out(BaseModel):
        ok: bool = True

    @mark_background_task_without_external_side_effects
    def handler(*, tenant_id: str, run_id: str, payload: bytes, idempotency_key, execution_identity):
        _ = tenant_id, run_id, payload, idempotency_key, execution_identity
        time.sleep(HANDLER_SECONDS)
        return ToolExecutionResult(success=True, output=_Out(), error=None)

    registry = TaskExecutionRegistry()
    registry.register(TASK_NAME, handler)
    kv = SqliteDistributedKVStore(Path(args.kv_db))
    connection = {"host": P2_RABBIT_HOST, "username": P2_RABBIT_USER, "password": P2_RABBIT_PASS, "queue": args.queue}
    bundle = create_rabbitmq_integration(kv_store=kv, **connection)
    consumer = RecordingConsumer(bundle.consumer, DeliveryLog(Path(args.delivery_db)), worker_id=args.worker_id)
    worker = create_rabbitmq_worker(
        kv_store=kv,
        execution_registry=registry,
        consumer=consumer,
        poll_timeout_seconds=0.3,
        causal_evidence_persistence=InMemoryCausalEvidencePersistence(),
        **connection,
    )
    # the product's own blocking loop; the parent ends the process
    worker.start()


if __name__ == "__main__":
    main()
