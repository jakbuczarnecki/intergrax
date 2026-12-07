# © Artur Czarnecki. All rights reserved.
"""T-IGX-118-A: tenant isolation end to end through two composed hosts over one object storage."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from intergrax.applications._shared import environment_wiring
from intergrax.applications._shared.environment_wiring import (
    ApplicationEnvironmentWiring,
    wire_application_environment,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import MemoryProfile
from intergrax.integrations.contracts.object_storage import StoredObject
from intergrax.integrations.providers.object_storage.filesystem.bundle import (
    create_filesystem_object_storage_integration,
)
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.workspace.shadow_workspace import ShadowWorkspace
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.providers.storage.contracts import (
    StorageDeleteInput,
    StorageExistsInput,
    StorageGetInput,
    StoragePutInput,
)
from intergrax.tools.providers.storage.service import (
    STORAGE_DELETE_TOOL_ID,
    STORAGE_EXISTS_TOOL_ID,
    STORAGE_GET_TOOL_ID,
    STORAGE_PUT_TOOL_ID,
    TenantNamespaceKeyError,
)
from intergrax.tools.providers.workspace.contracts import (
    WorkspaceExportArtifactInput,
    WorkspaceImportArtifactInput,
    WorkspaceWriteFileInput,
)
from intergrax.tools.providers.workspace.service import workspace_write_file
from intergrax.tools.providers.workspace.tool_ids import (
    WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
    WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
)
from intergrax.tools.registry.wiring import (
    ListStorageAccessAuditSink,
    StorageAccessAuditEvent,
    StorageAccessOutcome,
)

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = pytest.mark.unit

_KEY = "docs/obj.bin"


class _SharedStorage:
    def __init__(self) -> None:
        self.objects: dict[str, StoredObject] = {}

    def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        del metadata
        self.objects[key] = StoredObject(key=key, body=body, content_type=content_type, size_bytes=len(body))

    def get(self, key: str) -> StoredObject | None:
        return self.objects.get(key)

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    def presigned_url(self, key: str, **kwargs: Any) -> str:
        raise AssertionError("presigned_url must not be called")

    def close(self) -> None:
        return None


class _HostAuditSink:
    def __init__(self) -> None:
        self.events: list[StorageAccessAuditEvent] = []

    def record(self, event: StorageAccessAuditEvent) -> None:
        self.events.append(event)


@pytest.fixture(autouse=True)
def _offline_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(environment_wiring, "resolve_optional_environment_llm_adapter", lambda env, **_: None)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path))


def _host(storage: _SharedStorage, tenant: str, **wiring_kwargs: Any) -> ApplicationEnvironmentWiring:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"tenant.118a.{tenant}")
    env = env.model_copy(
        update={
            "context_profile": env.context_profile.model_copy(
                update={"enable_rag": False, "enable_websearch": False},
            ),
            "memory_profile": MemoryProfile(
                enable_user_memory=False,
                enable_org_memory=False,
                enable_long_term_memory=False,
                enable_task_memory=False,
            ),
        },
    )
    return wire_application_environment(
        build_lab_manifest(LabApplicationSettings.from_env()),
        env,
        integration_profile=IntegrationProfile(
            object_storage=create_filesystem_object_storage_integration(client=storage, enabled=True),
        ),
        tenant_id=tenant,
        conformance_check=False,
        **wiring_kwargs,
    )


def _call(
    host: ApplicationEnvironmentWiring,
    tool_id: str,
    params: Any,
    *,
    workspace: ShadowWorkspace | None = None,
) -> Any:
    """Invoke the handler the composed host registered; a workspace is bound per invocation."""
    effective = None
    if workspace is not None:
        effective = dataclasses.replace(host.tool_wiring.wiring_context, shadow_workspace=workspace)
    request = ToolExecutionRequest(
        run_id="run-118a",
        step_id="step-1",
        tool_id=tool_id,
        input=params,
        effective_wiring=effective,
    )
    return host.tool_wiring.registry.get(tool_id).handler.execute(request)


def _put(host: ApplicationEnvironmentWiring, key: str, body: bytes) -> None:
    _call(host, STORAGE_PUT_TOOL_ID, StoragePutInput(key=key, body_base64=base64.b64encode(body).decode("ascii")))


def _read(host: ApplicationEnvironmentWiring, key: str) -> bytes | None:
    result = _call(host, STORAGE_GET_TOOL_ID, StorageGetInput(key=key))
    return base64.b64decode(result.body_base64) if result.found else None


def test_b_cannot_read_overwrite_or_delete_a_object() -> None:
    storage = _SharedStorage()
    sink_a, sink_b = _HostAuditSink(), _HostAuditSink()
    host_a = _host(storage, "tenant-a", storage_audit_sink=sink_a)
    host_b = _host(storage, "tenant-b", storage_audit_sink=sink_b)

    _put(host_a, _KEY, b"a-secret")
    assert _read(host_b, _KEY) is None
    _put(host_b, _KEY, b"b-data")
    assert _read(host_b, _KEY) == b"b-data"
    assert _read(host_a, _KEY) == b"a-secret"
    _call(host_b, STORAGE_DELETE_TOOL_ID, StorageDeleteInput(key=_KEY))
    assert _read(host_b, _KEY) is None
    assert _read(host_a, _KEY) == b"a-secret"

    assert {event.tenant_id for event in sink_a.events} == {"tenant-a"}
    assert [(event.tenant_id, event.tool_id) for event in sink_b.events] == [
        ("tenant-b", STORAGE_GET_TOOL_ID),
        ("tenant-b", STORAGE_PUT_TOOL_ID),
        ("tenant-b", STORAGE_GET_TOOL_ID),
        ("tenant-b", STORAGE_DELETE_TOOL_ID),
        ("tenant-b", STORAGE_GET_TOOL_ID),
    ]


def test_foreign_namespace_key_denied_and_audited_through_host() -> None:
    storage = _SharedStorage()
    sink_a, sink_b = _HostAuditSink(), _HostAuditSink()
    host_a = _host(storage, "tenant-a", storage_audit_sink=sink_a)
    host_b = _host(storage, "tenant-b", storage_audit_sink=sink_b)
    _put(host_a, _KEY, b"a-secret")
    (physical,) = storage.objects
    snapshot = dict(storage.objects)
    calls = (
        (STORAGE_GET_TOOL_ID, StorageGetInput(key=physical)),
        (STORAGE_PUT_TOOL_ID, StoragePutInput(key=physical, body_base64="eA==")),
        (STORAGE_DELETE_TOOL_ID, StorageDeleteInput(key=physical)),
        (STORAGE_EXISTS_TOOL_ID, StorageExistsInput(key=physical)),
    )

    for tool_id, params in calls:
        with pytest.raises(TenantNamespaceKeyError):
            _call(host_b, tool_id, params)

    assert storage.objects == snapshot
    digest = hashlib.sha256(physical.encode("utf-8")).hexdigest()
    assert [(e.tenant_id, e.tool_id, e.outcome, e.key_digest) for e in sink_b.events] == [
        ("tenant-b", tool_id, StorageAccessOutcome.DENIED, digest) for tool_id, _ in calls
    ]
    assert all(physical not in str(dataclasses.asdict(event)) for event in sink_b.events)
    assert [event.outcome for event in sink_a.events] == [StorageAccessOutcome.ALLOWED]


def test_workspace_export_import_isolated_through_host(tmp_path: Path) -> None:
    storage = _SharedStorage()
    sink_a, sink_b = _HostAuditSink(), _HostAuditSink()
    host_a = _host(storage, "tenant-a", storage_audit_sink=sink_a)
    host_b = _host(storage, "tenant-b", storage_audit_sink=sink_b)
    ws_a = ShadowWorkspace.create(tmp_path / "a", tenant_id="tenant-a", task_id="task-a")
    ws_b = ShadowWorkspace.create(tmp_path / "b", tenant_id="tenant-b", task_id="task-b")
    workspace_write_file(
        dataclasses.replace(host_a.tool_wiring.wiring_context, shadow_workspace=ws_a),
        WorkspaceWriteFileInput(path="x.txt", content="a-secret"),
    )
    exported = _call(
        host_a,
        WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
        WorkspaceExportArtifactInput(path="x.txt", storage_key="blob.bin"),
        workspace=ws_a,
    )
    assert exported.exported is True
    (physical,) = storage.objects
    a_object = storage.objects[physical]

    by_logical_key = _call(
        host_b,
        WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
        WorkspaceImportArtifactInput(path="y.txt", storage_key="blob.bin"),
        workspace=ws_b,
    )
    assert by_logical_key.imported is False
    assert by_logical_key.reason == "object_not_found"
    with pytest.raises(TenantNamespaceKeyError):
        _call(
            host_b,
            WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
            WorkspaceImportArtifactInput(path="y.txt", storage_key=physical),
            workspace=ws_b,
        )

    assert not (ws_b.root / "y.txt").exists()
    digest = hashlib.sha256(physical.encode("utf-8")).hexdigest()
    denied = sink_b.events[-1]
    assert (denied.tenant_id, denied.tool_id, denied.outcome, denied.key_digest) == (
        "tenant-b",
        WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
        StorageAccessOutcome.DENIED,
        digest,
    )

    workspace_write_file(
        dataclasses.replace(host_b.tool_wiring.wiring_context, shadow_workspace=ws_b),
        WorkspaceWriteFileInput(path="x.txt", content="b-data"),
    )
    assert (ws_b.root / "x.txt").exists()
    with pytest.raises(TenantNamespaceKeyError):
        _call(
            host_b,
            WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
            WorkspaceExportArtifactInput(path="x.txt", storage_key=physical),
            workspace=ws_b,
        )
    denied = sink_b.events[-1]
    assert (denied.tenant_id, denied.tool_id, denied.outcome, denied.key_digest) == (
        "tenant-b",
        WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
        StorageAccessOutcome.DENIED,
        digest,
    )
    own = _call(
        host_b,
        WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
        WorkspaceExportArtifactInput(path="x.txt", storage_key="blob.bin"),
        workspace=ws_b,
    )
    assert own.exported is True
    assert len(storage.objects) == 2
    assert storage.objects[physical] == a_object


def test_default_host_keeps_in_process_sink() -> None:
    host = _host(_SharedStorage(), "tenant-a")
    assert isinstance(host.tool_wiring.wiring_context.storage_audit_sink, ListStorageAccessAuditSink)
