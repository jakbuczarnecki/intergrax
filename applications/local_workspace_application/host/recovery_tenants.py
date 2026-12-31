# © Artur Czarnecki. All rights reserved.

"""Tenants a tenant-bound Local Workspace process may be configured to act for."""

from __future__ import annotations

from local_workspace_application.host.host_runtime_composition import LocalWorkspaceHostRuntimeAuthorityError
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings


def require_recovery_tenants_of_host(
    settings: LocalWorkspaceBackendSettings,
    host_tenant_id: str,
) -> None:
    """Refuse a tenant-bound host whose recovery list or enabled file watcher names another tenant.

    The HTTP host, the background worker and the file watcher sidecar share this check.
    """
    listed = (
        ("LOCAL_WORKSPACE_TENANT_CONNECTION_BOOTSTRAP_TENANT_IDS", settings.tenant_connection_bootstrap_tenant_ids),
        ("LOCAL_WORKSPACE_SLACK_TENANT_ID", (settings.slack_tenant_id,)),
        (
            "LOCAL_WORKSPACE_FILE_WATCHER_TENANT_ID",
            (settings.file_watcher_tenant_id,) if settings.file_watcher_enabled else (),
        ),
    )
    for setting, tenant_ids in listed:
        if any(tenant_id.strip() not in ("", host_tenant_id) for tenant_id in tenant_ids):
            raise LocalWorkspaceHostRuntimeAuthorityError(f"local_workspace_host_recovery_tenant_mismatch: {setting}")
