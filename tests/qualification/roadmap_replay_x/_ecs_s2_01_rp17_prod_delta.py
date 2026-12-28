# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP17 production delta dispositions: the product paths of ECS-S5-42-FIXB and two test paths.

One path-exact row per path, head = 4ce53fc64b. Each description was written from the diff. The witness is a test
file that exists and exercises the change; its run is recorded in ``REPIN_17.md``, which is not a ``witness=PASS``
claim. The two LKW test files last changed by daa0ea37e8 (after RP16) had stale row heads.
Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# The product commit of the batch of register repairs, reachable through merge 0af3d3b426; it contains daa0ea37e8.
ECS_S2_01_RP17_QUALIFICATION_HEAD: Final[str] = "4ce53fc64b01ad1cc05a0db0f2002e3d058ee256"

ECS_S2_01_RP17_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/legal_application/serving/fastapi_router.py",
        (
            "4ce53fc64b: the router passes the authenticated identity of the request to the task and imports are "
            "ordered."
        ),
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
    ),
    (
        "applications/legal_application/serving/runtime_bridge.py",
        ("4ce53fc64b: the runtime request takes the authenticated identity; a conflicting body assertion is refused."),
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
    ),
    (
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
        "4ce53fc64b: test file: the authenticated identity reaches the task.",
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py",
        "4ce53fc64b: test file: the one-source end-to-end tests set a RAG score threshold.",
        "applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py",
    ),
    (
        "intergrax/runtime/architecture/cost_quota.py",
        "4ce53fc64b: ResourceQuota has an optional scope_kind.",
        "tests/unit/tools/providers/test_cost_quota_scope_kind.py",
    ),
    (
        "intergrax/runtime/architecture/tenant_fairness_quota.py",
        "4ce53fc64b: tenant fairness quotas are marked as tenant scope.",
        "tests/unit/tools/providers/test_cost_quota_scope_kind.py",
    ),
    (
        "intergrax/runtime/long_running/checkpoint_resume_validation.py",
        "4ce53fc64b: the logging and traceback imports are module level.",
        "tests/unit/runtime/long_running/test_partial_results.py",
    ),
    (
        "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        "4ce53fc64b: list_due and cancel take an optional tenant filter.",
        "tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py",
    ),
    (
        "intergrax/runtime/long_running/scheduled_resume.py",
        "4ce53fc64b: the scheduler persistence port declares the optional tenant filter of list_due and cancel.",
        "tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py",
    ),
    (
        "intergrax/runtime/long_running/store.py",
        "4ce53fc64b: list_due and cancel take an optional tenant filter.",
        "tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py",
    ),
    (
        "intergrax/runtime/long_running/wiring.py",
        "4ce53fc64b: the scheduler wiring refuses a recurrence rule with a padded tenant id.",
        "tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        "4ce53fc64b: a store swap on a closed or retired tool invoker is refused.",
        "tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py",
    ),
    (
        "intergrax/skills/providers/platform/manifests.py",
        "4ce53fc64b: the two platform secret skills are version 1.0.1.",
        "tests/unit/skills/test_platform_secret_skill_versions.py",
    ),
    (
        "intergrax/skills/providers/platform/platform.secret_admin/USAGE.md",
        "4ce53fc64b: the usage page names skill version 1.0.1.",
        "tests/unit/skills/test_platform_secret_skill_versions.py",
    ),
    (
        "intergrax/skills/providers/platform/platform.secrets_flags/USAGE.md",
        "4ce53fc64b: the usage page names skill version 1.0.1.",
        "tests/unit/skills/test_platform_secret_skill_versions.py",
    ),
    (
        "intergrax/skills/registry/factory.py",
        (
            "4ce53fc64b: a skill bundle that removes a skill outside its manifest is refused and the registry is "
            "restored."
        ),
        "tests/unit/skills/test_skill_bundle_removal_refused.py",
    ),
    (
        "intergrax/tools/providers/cost/service.py",
        "4ce53fc64b: a quota is read only under its own scope kind; a quota without one counts as tenant scope.",
        "tests/unit/tools/providers/test_cost_quota_scope_kind.py",
    ),
    (
        "applications/local_workspace_application/tests/_vendor_knowledge_e2e_plugin.py",
        "daa0ea37e8: test support: a scenario that scripts its own LLM response gets exactly that response.",
        "applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py",
    ),
    (
        "applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py",
        "daa0ea37e8: test file: a host technical account is never stored as an approver.",
        "applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py",
    ),
)
