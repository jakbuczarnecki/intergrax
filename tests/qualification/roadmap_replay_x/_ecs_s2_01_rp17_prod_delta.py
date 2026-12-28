# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP17 production delta dispositions: the product paths of ECS-S5-42-FIXB, FIXC and FIXD.

One path-exact row per path, head = 7a842b01db. Each description was written from the diff. The witness is a test
file that exists and exercises the change; its run is recorded in ``REPIN_17.md``, which is not a ``witness=PASS``
claim. The two LKW test files last changed by daa0ea37e8 (after RP16) had stale row heads.
Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# The last product commit of ECS-S5-42-FIXD, reachable through merge 0d06ae4fdf; it contains af3f1ae0d0 and daa0ea37e8.
ECS_S2_01_RP17_QUALIFICATION_HEAD: Final[str] = "7a842b01db769a8dc3bbdbb6932a17d426b51bda"

ECS_S2_01_RP17_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/legal_application/pyproject.toml",
        "203db66b3f, aa0cb9d9d6: the extras of the default providers and of OTLP are declared.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/legal_application/docs/BUILD_AND_DEPLOY.md",
        "203db66b3f, aa0cb9d9d6: the build notes name the declared extras.",
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
        "ad74bba74d: test file: two indexed tenants over one storage never see each other's source.",
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
    ),
    (
        "applications/legal_application/serving/fastapi_router.py",
        (
            "4ce53fc64b, af3f1ae0d0, 7a842b01db: the router passes the authenticated caller to the task as a "
            "service principal, never a human approver; a conflicting body value and an authenticated caller "
            "without a tenant are refused."
        ),
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
    ),
    (
        "applications/legal_application/serving/runtime_bridge.py",
        ("4ce53fc64b: the runtime request takes the authenticated identity; a conflicting body assertion is refused."),
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
    ),
    (
        "applications/legal_application/tests/host/test_legal_runs_tenant_binding.py",
        "af3f1ae0d0: test file: a chat with an API key runs as a service principal.",
        "applications/legal_application/tests/host/test_legal_runs_tenant_binding.py",
    ),
    (
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
        (
            "4ce53fc64b, af3f1ae0d0, 7a842b01db: test file: the authenticated identity reaches the task; a key "
            "is not a human approver; a conflicting body tenant and a tenant-less caller are refused."
        ),
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py",
        (
            "4ce53fc64b, af3f1ae0d0: test file: the one-source end-to-end tests set a RAG score threshold; a "
            "three-mode scenario."
        ),
        "applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_cross_provider_e2e.py",
    ),
    (
        "intergrax/runtime/architecture/cost_quota.py",
        (
            "4ce53fc64b, af3f1ae0d0: ResourceQuota has an optional scope_kind; a comment states the scope_id "
            "form per kind."
        ),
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
            "4ce53fc64b, af3f1ae0d0: a bundle that removes any skill or changes skills beyond its manifest is "
            "refused; a refused or raising bundle leaves the registry as it was."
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
