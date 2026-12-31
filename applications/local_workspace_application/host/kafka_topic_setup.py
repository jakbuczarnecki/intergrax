# © Artur Czarnecki. All rights reserved.

"""Create the task topic of the configured host tenant; run once before the first publish."""

from __future__ import annotations

from local_workspace_application.host.host_runtime_composition import resolve_local_workspace_host_tenant_binding
from local_workspace_application.host.message_bus_wiring import ensure_local_workspace_task_topic
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings


def main() -> int:
    settings = LocalWorkspaceBackendSettings.from_env()
    topic, created = ensure_local_workspace_task_topic(resolve_local_workspace_host_tenant_binding(settings).tenant_id)
    print(f"Kafka task topic {topic}: {'created' if created else 'already present'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
