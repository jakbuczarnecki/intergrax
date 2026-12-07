# © Artur Czarnecki. All rights reserved.
"""T-IGX-051-A Part B: tenant tool context, scoped object keys, storage audit."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from intergrax.applications._shared import environment_wiring
from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import MemoryProfile
from intergrax.integrations.contracts.object_storage import StoredObject
from intergrax.integrations.providers.object_storage.filesystem.bundle import (
    create_filesystem_object_storage_integration,
)
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.workspace.shadow_workspace import ShadowWorkspace
from intergrax.tools.providers.storage import service as storage_service
from intergrax.tools.providers.storage.contracts import (
    StorageDeleteInput,
    StorageExistsInput,
    StorageGetInput,
    StoragePutInput,
)
from intergrax.tools.providers.storage.service import (
    GOVERNED_CONTENT_KEY_PREFIX,
    TenantNamespaceKeyError,
    TenantScopeRequiredError,
    UnsafeTenantSegmentError,
    storage_delete,
    storage_exists,
    storage_get,
    storage_put,
)
from intergrax.tools.providers.workspace.contracts import (
    WorkspaceExportArtifactInput,
    WorkspaceImportArtifactInput,
    WorkspaceWriteFileInput,
)
from intergrax.tools.providers.workspace.service import (
    workspace_export_artifact,
    workspace_import_artifact,
    workspace_write_file,
)
from intergrax.tools.providers.workspace.tool_ids import (
    WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
    WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
)
from intergrax.tools.registry.wiring import (
    ListStorageAccessAuditSink,
    StorageAccessOutcome,
    ToolWiringContext,
)

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = pytest.mark.unit


class SharedMemoryStorage:
    def __init__(self) -> None:
        self._objects: dict[str, StoredObject] = {}

    def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        del metadata
        self._objects[key] = StoredObject(
            key=key,
            body=body,
            content_type=content_type,
            size_bytes=len(body),
        )

    def get(self, key: str) -> StoredObject | None:
        return self._objects.get(key)

    def delete(self, key: str) -> None:
        self._objects.pop(key, None)

    def presigned_url(self, key: str, **kwargs: Any) -> str:
        raise AssertionError("presigned_url must not be called")

    def close(self) -> None:
        return None


def _ctx(
    storage: SharedMemoryStorage,
    *,
    tenant: str,
    sink: ListStorageAccessAuditSink | None = None,
    shadow_workspace: ShadowWorkspace | None = None,
) -> ToolWiringContext:
    return ToolWiringContext(
        object_storage=storage,
        tenant_id=tenant,
        storage_audit_sink=sink if sink is not None else ListStorageAccessAuditSink(),
        shadow_workspace=shadow_workspace,
    )


def test_ten_02a_tool_context_carries_tenant() -> None:
    fields = {field.name for field in dataclasses.fields(ToolWiringContext)}
    assert "tenant_id" in fields


def test_ten_02b_object_written_for_a_not_readable_as_b() -> None:
    storage = SharedMemoryStorage()
    sink_a = ListStorageAccessAuditSink()
    sink_b = ListStorageAccessAuditSink()
    ctx_a = _ctx(storage, tenant="tenant-a", sink=sink_a)
    ctx_b = _ctx(storage, tenant="tenant-b", sink=sink_b)
    body = b"secret-payload"
    storage_put(
        ctx_a,
        StoragePutInput(key="docs/obj.bin", body_base64=base64.b64encode(body).decode("ascii")),
    )
    missing = storage_get(ctx_b, StorageGetInput(key="docs/obj.bin"))
    assert missing.found is False
    own = storage_get(ctx_a, StorageGetInput(key="docs/obj.bin"))
    assert own.found is True
    assert base64.b64decode(own.body_base64) == body


def test_ten_02c_each_raw_call_emits_audit_event() -> None:
    storage = SharedMemoryStorage()
    sink = ListStorageAccessAuditSink()
    ctx = _ctx(storage, tenant="tenant-audit", sink=sink)
    storage_put(
        ctx,
        StoragePutInput(key="k1", body_base64=base64.b64encode(b"x").decode("ascii")),
    )
    storage_get(ctx, StorageGetInput(key="k1"))
    assert len(sink.events) == 2
    for event in sink.events:
        assert event.tenant_id == "tenant-audit"
        assert event.tool_id.startswith("storage.")
        assert len(event.key_digest) == 64


def test_ten_02d_missing_tenant_or_sink_refused() -> None:
    storage = SharedMemoryStorage()
    sink = ListStorageAccessAuditSink()
    with pytest.raises(TenantScopeRequiredError):
        storage_get(
            ToolWiringContext(object_storage=storage, storage_audit_sink=sink),
            StorageGetInput(key="k"),
        )
    with pytest.raises(RuntimeError, match="storage_audit_sink_not_configured"):
        storage_get(
            ToolWiringContext(object_storage=storage, tenant_id="tenant-a"),
            StorageGetInput(key="k"),
        )


def test_ten_03a_foreign_namespace_key_refused() -> None:
    storage = SharedMemoryStorage()
    sink = ListStorageAccessAuditSink()
    ctx = _ctx(storage, tenant="tenant-a", sink=sink)
    with pytest.raises(TenantNamespaceKeyError):
        storage_get(ctx, StorageGetInput(key="tenants/tenant-b/docs/x"))
    assert sink.events[-1].outcome == StorageAccessOutcome.DENIED


def test_ten_03b_workspace_export_import_tenant_bound(tmp_path: Path) -> None:
    storage = SharedMemoryStorage()
    ws_a = ShadowWorkspace.create(tmp_path / "a", tenant_id="tenant-a", task_id="task-a")
    ws_b = ShadowWorkspace.create(tmp_path / "b", tenant_id="tenant-b", task_id="task-b")
    write_ctx = _ctx(storage, tenant="tenant-a", shadow_workspace=ws_a)
    workspace_write_file(write_ctx, WorkspaceWriteFileInput(path="x.txt", content="hi"))
    export = workspace_export_artifact(
        _ctx(storage, tenant="tenant-a", shadow_workspace=ws_a),
        WorkspaceExportArtifactInput(path="x.txt", storage_key="blob.bin"),
    )
    assert export.exported is True
    imported = workspace_import_artifact(
        _ctx(storage, tenant="tenant-b", shadow_workspace=ws_b),
        WorkspaceImportArtifactInput(path="y.txt", storage_key="blob.bin"),
    )
    assert imported.imported is False
    assert imported.reason == "object_not_found"


@pytest.mark.parametrize("tenant", ["", ".", "..", "a/b", r"a\b"])
def test_ten_03c_unsafe_tenant_segment_refused(tenant: str) -> None:
    storage = SharedMemoryStorage()
    ctx = _ctx(storage, tenant=tenant)
    with pytest.raises((TenantScopeRequiredError, UnsafeTenantSegmentError)):
        storage_get(ctx, StorageGetInput(key="safe"))


def test_ten_03d_audit_event_carries_no_content() -> None:
    storage = SharedMemoryStorage()
    sink = ListStorageAccessAuditSink()
    logical = "tenants/other/x"
    ctx = _ctx(storage, tenant="tenant-a", sink=sink)
    digest = hashlib.sha256(logical.encode("utf-8")).hexdigest()
    with pytest.raises(TenantNamespaceKeyError):
        storage_get(ctx, StorageGetInput(key=logical))
    event = sink.events[-1]
    dumped = dataclasses.asdict(event)
    assert event.key_digest == digest
    assert logical not in str(dumped)
    assert "other/x" not in str(dumped)


def test_ten_03e_governed_prefix_refusal_unchanged() -> None:
    storage = SharedMemoryStorage()
    ctx = _ctx(storage, tenant="tenant-a")
    key = GOVERNED_CONTENT_KEY_PREFIX + "v1/x"
    with pytest.raises(storage_service.GovernedStorageKeyError):
        storage_get(ctx, StorageGetInput(key=key))
    assert not storage._objects


@pytest.mark.parametrize("key", [GOVERNED_CONTENT_KEY_PREFIX + "v1/x", "docs/../x"])
def test_ten_02e_governed_key_refusal_is_audited(key: str) -> None:
    storage = SharedMemoryStorage()
    sink = ListStorageAccessAuditSink()
    ctx = _ctx(storage, tenant="tenant-a", sink=sink)
    calls = (
        (storage_service.STORAGE_GET_TOOL_ID, lambda: storage_get(ctx, StorageGetInput(key=key))),
        (storage_service.STORAGE_PUT_TOOL_ID, lambda: storage_put(ctx, StoragePutInput(key=key, body_base64="eA=="))),
        (storage_service.STORAGE_DELETE_TOOL_ID, lambda: storage_delete(ctx, StorageDeleteInput(key=key))),
        (storage_service.STORAGE_EXISTS_TOOL_ID, lambda: storage_exists(ctx, StorageExistsInput(key=key))),
        (
            WORKSPACE_EXPORT_ARTIFACT_TOOL_ID,
            lambda: workspace_export_artifact(ctx, WorkspaceExportArtifactInput(path="x.txt", storage_key=key)),
        ),
        (
            WORKSPACE_IMPORT_ARTIFACT_TOOL_ID,
            lambda: workspace_import_artifact(ctx, WorkspaceImportArtifactInput(path="y.txt", storage_key=key)),
        ),
    )
    for tool_id, call in calls:
        before = len(sink.events)
        with pytest.raises(storage_service.GovernedStorageKeyError):
            call()
        assert len(sink.events) == before + 1, tool_id
        event = sink.events[-1]
        assert event.tool_id == tool_id
        assert event.tenant_id == "tenant-a"
        assert event.outcome == StorageAccessOutcome.DENIED
        assert event.reason_code == "governed_content_key"
        assert event.key_digest == hashlib.sha256(key.encode("utf-8")).hexdigest()
        assert key not in str(dataclasses.asdict(event))
    assert not storage._objects


def test_ten_02f_missing_sink_refuses_governed_key_calls() -> None:
    storage = SharedMemoryStorage()
    ctx = ToolWiringContext(object_storage=storage, tenant_id="tenant-a")
    key = GOVERNED_CONTENT_KEY_PREFIX + "v1/x"
    for call in (
        lambda: storage_get(ctx, StorageGetInput(key=key)),
        lambda: storage_put(ctx, StoragePutInput(key=key, body_base64="eA==")),
        lambda: storage_delete(ctx, StorageDeleteInput(key=key)),
        lambda: storage_exists(ctx, StorageExistsInput(key=key)),
        lambda: workspace_export_artifact(ctx, WorkspaceExportArtifactInput(path="x.txt", storage_key=key)),
        lambda: workspace_import_artifact(ctx, WorkspaceImportArtifactInput(path="y.txt", storage_key=key)),
    ):
        with pytest.raises(RuntimeError, match="storage_audit_sink_not_configured"):
            call()
    assert not storage._objects


@pytest.mark.parametrize("key", ["  " + GOVERNED_CONTENT_KEY_PREFIX + "v1/x  ", "  tenants/tenant-b/x  "])
def test_ten_02h_denied_digest_is_of_the_stripped_key(key: str, tmp_path: Path) -> None:
    sink = ListStorageAccessAuditSink()
    workspace = ShadowWorkspace.create(tmp_path / "a", tenant_id="tenant-a", task_id="task-a")
    ctx = _ctx(SharedMemoryStorage(), tenant="tenant-a", sink=sink, shadow_workspace=workspace)
    with pytest.raises(PermissionError if "tenants/" in key else storage_service.GovernedStorageKeyError):
        storage_get(ctx, StorageGetInput(key=key))
    workspace_write_file(ctx, WorkspaceWriteFileInput(path="x.txt", content="hi"))
    with pytest.raises(PermissionError if "tenants/" in key else storage_service.GovernedStorageKeyError):
        workspace_export_artifact(ctx, WorkspaceExportArtifactInput(path="x.txt", storage_key=key))
    padded = WorkspaceExportArtifactInput(path="absent.txt", storage_key="  blob.bin  ")
    missing = workspace_export_artifact(ctx, padded)
    assert missing.exported is False
    stripped = hashlib.sha256(key.strip().encode("utf-8")).hexdigest()
    assert [event.key_digest for event in sink.events[:2]] == [stripped, stripped]
    assert sink.events[-1].key_digest == hashlib.sha256(b"blob.bin").hexdigest()


def test_ten_02g_export_of_missing_artifact_is_audited(tmp_path: Path) -> None:
    storage = SharedMemoryStorage()
    sink = ListStorageAccessAuditSink()
    workspace = ShadowWorkspace.create(tmp_path / "a", tenant_id="tenant-a", task_id="task-a")
    export = workspace_export_artifact(
        _ctx(storage, tenant="tenant-a", sink=sink, shadow_workspace=workspace),
        WorkspaceExportArtifactInput(path="absent.txt", storage_key="blob.bin"),
    )
    assert export.exported is False
    assert export.reason == "artifact_not_found"
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.tool_id == WORKSPACE_EXPORT_ARTIFACT_TOOL_ID
    assert event.outcome == StorageAccessOutcome.DENIED
    assert event.reason_code == "artifact_not_found"
    assert event.key_digest == hashlib.sha256(b"blob.bin").hexdigest()
    assert not storage._objects


def _composed_host_context(storage: SharedMemoryStorage, tenant: str) -> ToolWiringContext:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"tenant.02i.{tenant}")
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
    wiring = wire_application_environment(
        build_lab_manifest(LabApplicationSettings.from_env()),
        env,
        integration_profile=IntegrationProfile(
            object_storage=create_filesystem_object_storage_integration(client=storage, enabled=True),
        ),
        tenant_id=tenant,
        conformance_check=False,
    )
    return wiring.tool_wiring.wiring_context


def test_ten_02i_composed_hosts_isolate_tenants_and_audit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(environment_wiring, "resolve_optional_environment_llm_adapter", lambda env, **_: None)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path))
    storage = SharedMemoryStorage()
    ctx_a = _composed_host_context(storage, "tenant-a")
    ctx_b = _composed_host_context(storage, "tenant-b")
    sink_a = ctx_a.storage_audit_sink
    sink_b = ctx_b.storage_audit_sink
    assert isinstance(sink_a, ListStorageAccessAuditSink)
    assert isinstance(sink_b, ListStorageAccessAuditSink)
    assert sink_a is not sink_b

    storage_put(
        ctx_a,
        StoragePutInput(key="docs/obj.bin", body_base64=base64.b64encode(b"secret").decode("ascii")),
    )
    assert storage_get(ctx_b, StorageGetInput(key="docs/obj.bin")).found is False
    assert storage_get(ctx_a, StorageGetInput(key="docs/obj.bin")).found is True

    digest = hashlib.sha256(b"docs/obj.bin").hexdigest()
    assert [(e.tenant_id, e.tool_id, e.outcome, e.key_digest) for e in sink_b.events] == [
        ("tenant-b", "storage.get", StorageAccessOutcome.ALLOWED, digest)
    ]
    assert [(e.tenant_id, e.tool_id, e.outcome) for e in sink_a.events] == [
        ("tenant-a", "storage.put", StorageAccessOutcome.ALLOWED),
        ("tenant-a", "storage.get", StorageAccessOutcome.ALLOWED),
    ]
