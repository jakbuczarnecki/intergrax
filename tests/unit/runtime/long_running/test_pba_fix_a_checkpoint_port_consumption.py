# © Artur Czarnecki. All rights reserved.

"""PBA-FIX-A - generic runtime consumes TaskCheckpointPersistence ports, not SQLite."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    OrchestrationProfile,
    ReliabilityProfile,
)
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.runtime.events.runtime_event import RuntimeEvent
from intergrax.runtime.long_running.checkpoint_builder import build_task_checkpoint
from intergrax.runtime.long_running.checkpoint_revision import (
    CheckpointIdConflictError,
    CheckpointRevisionRequiredError,
    StaleCheckpointWriteError,
)
from intergrax.runtime.long_running.coordinator import LongRunningCoordinator
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.persistence_contract import (
    TaskCheckpointPersistence,
    TaskCheckpointReader,
)
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.orchestration.long_running_bridge import (
    maybe_checkpoint_long_running,
    maybe_restore_long_running,
)
from intergrax.runtime.persistence.sqlite_composition import (
    create_sqlite_task_checkpoint_store,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.nexus_worker_execution import NexusWorkerRuntime
from intergrax.runtime.task.task import Task, TaskState
from intergrax.runtime.task.task_contract import (
    TaskExecutionOptions,
    TaskLongRunningOptions,
)
from testing_support.nexus_loop_from_environment import (
    build_nexus_loop_from_environment,
)
from testing_support.reference_root_execution_authority_admission import (
    REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_REPO_ROOT = Path(__file__).resolve().parents[4]
_GENERIC_RUNTIME_FILES = (
    _REPO_ROOT / "intergrax/runtime/nexus/nexus_loop.py",
    _REPO_ROOT / "intergrax/runtime/nexus/orchestration/long_running_bridge.py",
    _REPO_ROOT / "intergrax/runtime/long_running/coordinator.py",
    _REPO_ROOT / "intergrax/runtime/task/nexus_worker_execution.py",
    _REPO_ROOT / "intergrax/runtime/task/worker_bootstrap.py",
    _REPO_ROOT / "intergrax/applications/_shared/host_orchestration_backend_spec_builder.py",
)


class _FakeCheckpointStore(TaskCheckpointPersistence):
    def __init__(self) -> None:
        self.saved: list[TaskCheckpoint] = []
        self._by_id: dict[str, TaskCheckpoint] = {}
        self._by_token: dict[tuple[str, str, str], TaskCheckpoint] = {}
        self._latest: dict[tuple[str, str], TaskCheckpoint] = {}
        self._sequence = 0

    def list_for_task(self, task_id: str, tenant_id: str) -> list[TaskCheckpoint]:
        return sorted(
            [
                checkpoint
                for checkpoint in self.saved
                if checkpoint.task_id == task_id and checkpoint.tenant_id == tenant_id
            ],
            key=lambda checkpoint: checkpoint.revision or 0,
        )

    def get_latest(self, task_id: str, tenant_id: str) -> TaskCheckpoint | None:
        return self._latest.get((task_id, tenant_id))

    def get_by_token(
        self,
        task_id: str,
        tenant_id: str,
        resume_token: str,
    ) -> TaskCheckpoint | None:
        matches = [
            checkpoint
            for checkpoint in self.saved
            if (
                checkpoint.task_id == task_id
                and checkpoint.tenant_id == tenant_id
                and checkpoint.resume_token == resume_token
            )
        ]
        if not matches:
            return None
        return max(matches, key=lambda checkpoint: checkpoint.revision or 0)

    def list_paused(self) -> list[TaskCheckpoint]:
        return []

    def save(
        self,
        checkpoint: TaskCheckpoint,
        *,
        expected_revision: int | None = None,
    ) -> TaskCheckpoint:
        existing = self._by_id.get(checkpoint.checkpoint_id)
        if existing is not None:
            if existing.model_dump() != checkpoint.model_dump():
                raise CheckpointIdConflictError(
                    checkpoint_id=checkpoint.checkpoint_id,
                    task_id=checkpoint.task_id,
                    tenant_id=checkpoint.tenant_id,
                )
            return existing
        stream_key = (checkpoint.task_id, checkpoint.tenant_id)
        current = self._latest.get(stream_key)
        current_revision = current.revision if current is not None else None
        if current_revision is None:
            if expected_revision is not None:
                raise StaleCheckpointWriteError(
                    task_id=checkpoint.task_id,
                    tenant_id=checkpoint.tenant_id,
                    expected_revision=expected_revision,
                    actual_revision=None,
                )
            next_revision = 1
        else:
            if expected_revision is None:
                raise CheckpointRevisionRequiredError(
                    task_id=checkpoint.task_id,
                    tenant_id=checkpoint.tenant_id,
                    actual_revision=current_revision,
                )
            if expected_revision != current_revision:
                raise StaleCheckpointWriteError(
                    task_id=checkpoint.task_id,
                    tenant_id=checkpoint.tenant_id,
                    expected_revision=expected_revision,
                    actual_revision=current_revision,
                )
            next_revision = current_revision + 1
        self._sequence += 1
        stored = checkpoint.model_copy(
            update={"revision": next_revision, "store_sequence": self._sequence},
        )
        self.saved.append(stored)
        self._by_id[stored.checkpoint_id] = stored
        self._latest[stream_key] = stored
        self._by_token[(stored.task_id, stored.tenant_id, stored.resume_token)] = stored
        return stored


def _long_running_task(*, resume_token: str | None = None) -> Task:
    return Task(
        tenant_id="t1",
        user_id="u1",
        message="long-running work",
        state=TaskState.WAITING_FOR_HUMAN,
        options=TaskExecutionOptions(
            long_running=TaskLongRunningOptions(
                enabled=True,
                resume_token=resume_token,
            ),
        ),
    )


def _persist_checkpoint_with_active_identity(
    task: Task,
    store: TaskCheckpointPersistence,
    *,
    progress_message: str = "",
) -> TaskCheckpoint:
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=mint_execution_id(),
    )
    try:
        return LongRunningCoordinator.persist_checkpoint(
            task,
            store,
            run_id=run_id,
            attempt_id=attempt_id,
            progress_message=progress_message,
        )
    finally:
        reset_active_execution_identity(token)


def test_a1_nexus_accepts_fake_checkpoint_port() -> None:
    fake = _FakeCheckpointStore()
    loop = NexusLoop(AgentRegistry(), checkpoint_store=fake, production_mode=False)
    assert loop._checkpoint_store is fake  # noqa: SLF001


def test_a2_coordinator_persist_uses_fake_port(tmp_path: Path) -> None:
    fake = _FakeCheckpointStore()
    task = _long_running_task()
    checkpoint = _persist_checkpoint_with_active_identity(
        task,
        fake,
        progress_message="step complete",
    )
    assert len(fake.saved) == 1
    assert fake.saved[0] is checkpoint
    assert checkpoint.progress_message == "step complete"
    assert "SQLiteTaskCheckpointStore" not in type(fake.saved[0]).__name__


def test_a3_coordinator_restore_with_fake_reader() -> None:
    fake = _FakeCheckpointStore()
    original = _long_running_task()
    checkpoint = _persist_checkpoint_with_active_identity(
        original,
        fake,
        progress_message="awaiting human",
    )
    resume_task = Task(
        tenant_id="t1",
        user_id="u1",
        task_id=original.task_id,
        message="ignored until restore",
        options=TaskExecutionOptions(
            long_running=TaskLongRunningOptions(
                enabled=True,
                resume_token=checkpoint.resume_token,
            ),
        ),
    )
    restored = LongRunningCoordinator.restore_if_resuming(resume_task, fake)
    assert restored is not None
    assert resume_task.message == "long-running work"
    assert isinstance(fake, TaskCheckpointReader)


def test_a4_build_task_checkpoint_is_provider_neutral() -> None:
    task = _long_running_task()
    checkpoint = build_task_checkpoint(task, progress_message="built")
    assert checkpoint.task_id == task.task_id
    assert checkpoint.progress_message == "built"
    source = inspect.getsource(build_task_checkpoint)
    assert "sqlite" not in source.lower()
    module_source = Path(
        inspect.getfile(build_task_checkpoint)  # type: ignore[arg-type]
    ).read_text(encoding="utf-8")
    assert "SQLiteTaskCheckpointStore" not in module_source


def test_a5_worker_runtime_accepts_fake_port() -> None:
    fake = _FakeCheckpointStore()
    from testing_support.admitted_root_governance_identity import (
        lab_admitted_root_governance_identity_for_task,
    )

    runtime = NexusWorkerRuntime.from_registry(
        AgentRegistry(),
        checkpoint_store=fake,
        production_mode=False,
        admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        host_tenant_id="t1",
        root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
    )
    assert runtime.host_execution is not None


def test_a6_worker_bootstrap_contract_accepts_fake_port(tmp_path: Path) -> None:
    bootstrap_path = _REPO_ROOT / "intergrax/runtime/task/worker_bootstrap.py"
    source = bootstrap_path.read_text(encoding="utf-8")
    assert "SQLiteTaskCheckpointStore" not in source
    assert "TaskCheckpointPersistence" in source

    celery = pytest.importorskip("celery", reason="celery optional for runtime bootstrap proof")
    del celery
    from intergrax.runtime.task.worker_bootstrap import (
        build_nexus_task_execution_registry,
        create_nexus_celery_worker_app,
    )
    from testing_support.admitted_root_governance_identity import (
        lab_admitted_root_governance_identity_for_task,
    )

    fake = _FakeCheckpointStore()
    registry = build_nexus_task_execution_registry(
        AgentRegistry(),
        checkpoint_store=fake,
        admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        host_tenant_id="t1",
        root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        production_mode=False,
    )
    assert registry is not None
    from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
    from intergrax.runtime.observability.memory_causal_evidence_persistence import (
        InMemoryCausalEvidencePersistence,
    )

    app = create_nexus_celery_worker_app(
        app_name="pba-fix-a",
        broker_url="memory://",
        backend_url=None,
        agent_registry=AgentRegistry(),
        checkpoint_store=fake,
        admit_root_governance_identity=lab_admitted_root_governance_identity_for_task,
        host_tenant_id="t1",
        root_authority_admission=REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION,
        task_always_eager=True,
        kv_store=SqliteDistributedKVStore(tmp_path / "kv.db"),
        causal_evidence_persistence=InMemoryCausalEvidencePersistence(),
        production_mode=False,
    )
    assert app is not None


def test_a7_shared_nexus_factory_accepts_fake_port() -> None:
    fake = _FakeCheckpointStore()
    env = ApplicationEnvironmentProfile.lab_defaults().model_copy(
        update={
            "reliability_profile": ReliabilityProfile(long_running_scheduler_enabled=True),
            "orchestration_profile": OrchestrationProfile(long_running_enabled=True),
        }
    )
    loop = build_nexus_loop_from_environment(
        AgentRegistry(),
        env=env,
        checkpoint_store=fake,
    )
    assert loop._checkpoint_store is fake  # noqa: SLF001


def test_r1_1_long_running_bridge_has_no_sqlite_checkpoint_import() -> None:
    bridge_path = _REPO_ROOT / "intergrax/runtime/nexus/orchestration/long_running_bridge.py"
    source = bridge_path.read_text(encoding="utf-8")
    assert "SQLiteTaskCheckpointStore" not in source
    assert "runtime.long_running.store" not in source
    assert "TaskCheckpointReader" in source
    assert "TaskCheckpointPersistence" in source


async def test_r1_2_bridge_restore_with_fake_reader() -> None:
    fake = _FakeCheckpointStore()
    original = _long_running_task()
    checkpoint = _persist_checkpoint_with_active_identity(
        original,
        fake,
        progress_message="awaiting human",
    )
    resume_task = Task(
        tenant_id="t1",
        user_id="u1",
        task_id=original.task_id,
        message="ignored until restore",
        options=TaskExecutionOptions(
            long_running=TaskLongRunningOptions(
                enabled=True,
                resume_token=checkpoint.resume_token,
            ),
        ),
    )
    published: list[RuntimeEvent] = []

    async def _publish(event: RuntimeEvent, *, task: Task | None = None) -> None:
        _ = task
        published.append(event)

    run_id = mint_run_id()
    stub_event = MagicMock()
    stub_event.model_copy.return_value = stub_event
    with patch(
        "intergrax.runtime.nexus.orchestration.long_running_bridge.runtime_event_from_task_notification",
        return_value=stub_event,
    ):
        await maybe_restore_long_running(
            resume_task,
            checkpoint_store=fake,
            publish=_publish,
            notification_adapter=LoggingNotificationAdapter(),
            run_id=run_id,
        )
    assert resume_task.message == "long-running work"
    assert len(published) == 1
    assert isinstance(fake, TaskCheckpointReader)


async def test_r1_3_bridge_checkpoint_with_fake_persistence() -> None:
    fake = _FakeCheckpointStore()
    task = _long_running_task()
    published: list[RuntimeEvent] = []

    async def _publish(event: RuntimeEvent, *, task: Task | None = None) -> None:
        _ = task
        published.append(event)

    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    stub_event = MagicMock()
    stub_event.model_copy.return_value = stub_event
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=mint_execution_id(),
    )
    try:
        with patch(
            "intergrax.runtime.nexus.orchestration.long_running_bridge.runtime_event_from_task_notification",
            return_value=stub_event,
        ):
            await maybe_checkpoint_long_running(
                task,
                checkpoint_store=fake,
                publish=_publish,
                notification_adapter=LoggingNotificationAdapter(),
                progress_message="step complete",
                run_id=run_id,
                attempt_id=attempt_id,
            )
    finally:
        reset_active_execution_identity(token)
    assert len(fake.saved) == 1
    assert fake.saved[0].progress_message == "step complete"
    assert len(published) == 2
    assert isinstance(fake, TaskCheckpointPersistence)


def test_a8_generic_runtime_has_no_sqlite_checkpoint_import() -> None:
    banned = {"SQLiteTaskCheckpointStore", "open_task_checkpoint_store"}
    for path in _GENERIC_RUNTIME_FILES:
        source = path.read_text(encoding="utf-8")
        assert "SQLiteTaskCheckpointStore" not in source
        tree = ast.parse(source, filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.update(alias.name for alias in node.names)
        leaked = banned & imported
        assert not leaked, f"{path}: leaked imports {leaked}"


def test_a9_sqlite_factory_satisfies_checkpoint_port(tmp_path: Path) -> None:
    store = create_sqlite_task_checkpoint_store(db_path=tmp_path / "ckpt.db")
    assert isinstance(store, TaskCheckpointPersistence)
