# © Artur Czarnecki. All rights reserved.

"""AFS-W2-09 production delta disposition (provider-invocation tenant schema migration, #1649)."""

from __future__ import annotations

from typing import Final

# Revision of `development` (after #1649) at which the regression evidence below was run green (16 passed).
# Path-exact; not an independent replay.
AFS_W2_09_QUALIFICATION_HEAD: Final[str] = "68e4100e7912ab8858d9359d3d256e1e835580ba"

AFS_W2_09_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py",
        "AFS-W2-09 #1649: tenant_id columns and schema 1->2 migration; legacy rows stay invisible to every tenant",
        "tests/unit/runtime/enterprise_reliability/test_afs_w3_18_provider_invocation_tenant.py",
    ),
    (
        "intergrax/runtime/middleware/hook_runtime_guard.py",
        "AFS-W2-09 A4-006: platform.hook.* events carry the hook context subject tenant; "
        "a context without a tenant stays tenantless",
        "tests/unit/runtime/middleware/test_hook_runtime_guard_error_timeout_durable.py",
    ),
)
