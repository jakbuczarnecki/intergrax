# © Artur Czarnecki. All rights reserved.

"""One host serves one tenant: a task of another tenant is refused before execution."""

from __future__ import annotations

import logging

_LOGGER = logging.getLogger(__name__)

HOST_TENANT_MISMATCH = "host_tenant_mismatch"


class HostTenantRefused(PermissionError):
    """A task of another tenant; the message never names the host's tenant."""


def refuse_foreign_host_tenant(
    *,
    task_tenant_id: str,
    host_tenant_id: str,
    task_id: str,
    code: str = HOST_TENANT_MISMATCH,
    refusal: type[HostTenantRefused] = HostTenantRefused,
) -> None:
    """Fail closed when a host bound to a tenant is asked to run a task of another one."""
    if host_tenant_id and task_tenant_id != host_tenant_id:
        _LOGGER.warning("run refused: %s (task_id=%s)", code, task_id)
        raise refusal(code)
