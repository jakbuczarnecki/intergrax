# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Duck-typed cloud queue wrapper implementing ``TaskQueue`` / ``MessageBus``."""

from __future__ import annotations

from typing import Any

from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.contracts.base import HealthStatus
from intergrax.queueing.contracts.task_queue import TaskHandle, TaskQueue, TaskRequest, TaskResult, TaskStatus


class CloudTaskQueue(TaskQueue):
    """
    Minimal message bus over ``send_message`` / ``receive_message`` / ``get_message`` duck API.

    The duck client returns no task owner, so the owner is recorded at enqueue: in the tenant-keyed
    ``kv_store``, or without a store in this instance's memory. A status or result is served only for
    a task recorded under the handle's tenant; without a store that covers this instance's own tasks.
    """

    def __init__(
        self,
        client: Any,
        *,
        provider: str,
        kv_store: DistributedKVStore | None = None,
    ) -> None:
        self._client = client
        self._provider = provider
        self._kv_store = kv_store
        self._results: dict[str, TaskResult] = {}
        self._local_owners: dict[str, str] = {}

    def _owner_key(self, task_id: str) -> str:
        return f"__intergrax_cloud_task_owner_v1__:{self._provider}:{task_id}"

    def enqueue(self, request: TaskRequest) -> TaskHandle:
        message_id = str(
            self._client.send_message(
                body=request.payload,
                attributes={
                    "tenant_id": request.tenant_id,
                    "run_id": request.run_id,
                    "task_name": request.task_name,
                },
            )
        )
        if self._kv_store is None:
            self._local_owners[message_id] = request.tenant_id
        else:
            self._kv_store.set(request.tenant_id, self._owner_key(message_id), b"1")
        return TaskHandle(task_id=message_id, provider=self._provider, tenant_id=request.tenant_id)

    def _require_owner(self, handle: TaskHandle) -> None:
        if not handle.tenant_id or not self._is_owned_by(handle.task_id, handle.tenant_id):
            raise PermissionError("cloud_task_tenant_mismatch")

    def _is_owned_by(self, task_id: str, tenant_id: str) -> bool:
        if self._kv_store is None:
            return self._local_owners.get(task_id) == tenant_id
        return self._kv_store.get(tenant_id, self._owner_key(task_id)) is not None

    def get_status(self, handle: TaskHandle) -> TaskStatus:
        self._require_owner(handle)
        if handle.task_id in self._results:
            return self._results[handle.task_id].status
        status = self._client.get_message_status(handle.task_id)
        mapping = {
            "pending": TaskStatus.PENDING,
            "running": TaskStatus.RUNNING,
            "succeeded": TaskStatus.SUCCEEDED,
            "failed": TaskStatus.FAILED,
        }
        return mapping.get(str(status).lower(), TaskStatus.PENDING)

    def get_result(self, handle: TaskHandle) -> TaskResult | None:
        self._require_owner(handle)
        if handle.task_id in self._results:
            return self._results[handle.task_id]
        raw = self._client.get_message_result(handle.task_id)
        if raw is None:
            return None
        result = TaskResult(status=TaskStatus.SUCCEEDED, output=raw)
        self._results[handle.task_id] = result
        return result

    def health(self) -> HealthStatus:
        from intergrax.integrations._shared.health import probe_client_health

        return probe_client_health(self._client, slug=self._provider)
