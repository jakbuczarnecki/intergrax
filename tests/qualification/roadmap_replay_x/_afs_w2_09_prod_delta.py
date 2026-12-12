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
)

# Commit of the AFS-W2-09 third revision (PR 1667) that contains the hook tenant fix; the cited test file was run at
# exactly this commit: 3 passed (test_hook_runtime_guard_error_timeout_durable.py). Path-exact, not an independent
# replay.
AFS_W2_09_HOOK_TENANT_QUALIFICATION_HEAD: Final[str] = "42b85f0ff676314c395ce5784a0d3121dfee938f"

AFS_W2_09_HOOK_TENANT_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/middleware/hook_runtime_guard.py",
        "AFS-W2-09 A4-006: platform.hook.* events carry the hook context subject tenant; "
        "a context without a tenant stays tenantless",
        "tests/unit/runtime/middleware/test_hook_runtime_guard_error_timeout_durable.py",
    ),
)

# Commit that contains the comment-only change in runtime_boundary_adapters.py (NT-13 webhook consumer note); the
# cited test files were run at exactly this commit: 17 passed (test_wb_profile_projection_registry.py and
# test_nt13_not_projected_values_have_a_consumer.py). Path-exact, not an independent replay.
AFS_W2_09_BOUNDARY_NOTE_QUALIFICATION_HEAD: Final[str] = "b116efd6626ad94069e58d868526146948ce8611"

AFS_W2_09_BOUNDARY_NOTE_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/applications/_shared/runtime_boundary_adapters.py",
        "AFS-W2-09 NT-13: comment only, no behaviour change; the webhook consumer entry is marked intended, not actual",
        "tests/unit/applications/test_wb_profile_projection_registry.py",
    ),
)
