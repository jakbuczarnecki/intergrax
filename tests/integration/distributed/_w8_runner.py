# © Artur Czarnecki. All rights reserved.

"""Runner of the W8 child processes over one throwaway PostgreSQL cluster."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

from intergrax.integrations.providers.document_store.postgresql.bundle import (
    create_postgresql_document_store,
)
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskRequest, TaskStatus
from intergrax.queueing.providers.document_store import DocumentStoreTaskQueue
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from testing_support.native_postgresql_cluster import NativePostgreSQLCluster
from tests.integration.distributed._w8_journal import Journal, wait_for
from tests.integration.distributed._w8_worker import Payload, WorkerConfig
from tests.qualification.dist_scale_x._worker_dsn import worker_env

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MAX_PROCESSES = 4
_TERMINAL = (TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.DEAD_LETTERED)


class Topology:
    """One schema, one journal, one ledger file and the processes started against them."""

    def __init__(self, cluster: NativePostgreSQLCluster, directory: Path) -> None:
        self.directory = directory
        self.dsn = cluster.dsn
        self.schema = f"w8_{uuid.uuid4().hex[:16]}"
        self.journal = Journal(directory / "journal.sqlite")
        self.ledger_path = str(directory / "idempotency.sqlite")
        self.ledger = SQLiteIdempotencyStore(self.ledger_path)
        self.queue = DocumentStoreTaskQueue(
            create_postgresql_document_store(tenant_schema=self.schema, dsn=cluster.dsn),
            idempotency_store=self.ledger,
        )
        self._stop_file = directory / "stop"
        self._processes: list[tuple[subprocess.Popen[bytes], Path]] = []

    def __enter__(self) -> Topology:
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop_file.touch()
        for process, _ in self._processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=30)

    def config(self, **overrides: object) -> WorkerConfig:
        values: dict[str, object] = {
            "schema_name": self.schema,
            "journal": str(self.directory / "journal.sqlite"),
            "ledger": self.ledger_path,
            "stop_file": str(self._stop_file),
        }
        values.update(overrides)
        return WorkerConfig.model_validate(values)

    def spawn(
        self,
        role: str,
        config: WorkerConfig,
        env: dict[str, str] | None = None,
    ) -> subprocess.Popen[bytes]:
        assert sum(process.poll() is None for process, _ in self._processes) < _MAX_PROCESSES
        number = len(self._processes)
        config_path = self.directory / f"process-{number}.json"
        config_path.write_text(config.model_dump_json(), encoding="utf-8")
        log = self.directory / f"process-{number}.log"
        child_env = worker_env(self.dsn)
        child_env["PYTHONPATH"] = str(_REPO_ROOT)
        child_env.update(env or {})
        with log.open("wb") as out:
            process = subprocess.Popen(
                [sys.executable, "-m", "tests.integration.distributed._w8_worker", role, str(config_path)],
                cwd=_REPO_ROOT,
                env=child_env,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        self._processes.append((process, log))
        return process

    def logs(self) -> str:
        return "\n".join(
            f"--- {log.name}\n{log.read_text(encoding='utf-8', errors='replace')[-3000:]}" for _, log in self._processes
        )

    def run_to_end(self, processes: list[subprocess.Popen[bytes]]) -> None:
        for process in processes:
            assert process.wait(timeout=60) == 0, self.logs()

    def wait_events(self, kind: str, count: int) -> None:
        wait_for(lambda: len(self.journal.events(kind)) >= count, f"{count} x {kind}\n{self.logs()}")

    def pid_of_event(self, kind: str) -> int:
        return self.journal.events(kind)[-1].pid

    def kill_hard(self, process: subprocess.Popen[bytes], pid: int) -> None:
        """Terminate the interpreter that reported ``pid`` (a venv launcher may sit in front of it)."""
        os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows
        process.kill()
        process.wait(timeout=30)

    def enqueue(self, tenant: str, task_name: str, label: str, **payload: str) -> TaskHandle:
        return self.queue.enqueue(
            TaskRequest(
                tenant_id=tenant,
                run_id=f"run-{uuid.uuid4().hex[:12]}",
                task_name=task_name,
                payload=Payload(label=label, **payload).model_dump_json().encode("utf-8"),
                idempotency_key=f"key-{label}",
            )
        )

    def status(self, handle: TaskHandle) -> TaskStatus:
        return self.queue.get_status(handle)

    def wait_terminal(self, handles: list[TaskHandle], *, seconds: float = 180.0) -> None:
        pending = list(handles)

        def settled() -> bool:
            while pending and self.status(pending[0]) in _TERMINAL:
                pending.pop(0)
            return not pending

        wait_for(settled, f"{len(handles)} tasks settled\n{self.logs()}", seconds=seconds)
