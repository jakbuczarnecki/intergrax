# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP13 production delta dispositions: the product paths changed by the run-tenant tool binding.

One path-exact row per product path of the change commits (120b41a11f, PR 2357, merged in by 0c66c7aa1d; 76c5b8fffa,
3d1ab6d167 and 3946f35c86), head = 3946f35c86, which contains all of them. Each description was written from their
diffs. The witness is a test file that exists and exercises the change; its run is recorded in ``REPIN_13.md``, which
is not a ``witness=PASS`` claim. Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# Branch `ecs-s5-42-rec` at `3946f35c86`: contains the change commits listed above.
ECS_S2_01_RP13_QUALIFICATION_HEAD: Final[str] = "3946f35c8668651ddd3001c0856ddcd81f89085c"

ECS_S2_01_RP13_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/integrations/_shared/cloud_task_queue.py",
        ("120b41a11f: the queue remembers the tenant of each task it enqueued and refuses a handle of another tenant."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "3d1ab6d167: _execute_once sets ToolExecutionRequest.run_identity from the canonical identity of the run's "
            "request, over any caller value."
        ),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/tools/core/run_tenant_handler.py",
        (
            "120b41a11f: run-tenant refusal reasons, RunTenantRefusedError and the refusal of a foreign tenant "
            "named in any input carrier. 3d1ab6d167: the handlers put the run identity on the wiring context."
        ),
        "tests/unit/tools/core/test_run_tenant_bound_tools.py",
    ),
    (
        "intergrax/tools/execution_models.py",
        ("3d1ab6d167: ToolExecutionRequest has the runtime-owned field run_identity."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/tools/providers/cost/handlers.py",
        (
            "76c5b8fffa: cost.get_run_budget is run-tenant-bound and cost.check_quota refuses a scope id of another "
            "tenant. 3d1ab6d167: cost.forecast_spend gets the run tenant and check_quota refuses a scope-like run "
            "tenant."
        ),
        "tests/unit/tools/providers/cost/test_cost_tools.py",
    ),
    (
        "intergrax/tools/providers/cost/service.py",
        (
            "3d1ab6d167 and 3946f35c86: cost.forecast_spend returns no TENANT envelope of another tenant; a run tenant "
            "whose id reads like a budget scope is refused. The cost tool ids stay re-exported."
        ),
        "tests/unit/tools/providers/cost/test_cost_tools.py",
    ),
    (
        "intergrax/tools/providers/eval/handlers.py",
        (
            "120b41a11f: the trajectory eval handlers are run-tenant-bound: the run tenant replaces the tool input "
            "tenant."
        ),
        "tests/unit/tools/core/test_run_tenant_bound_tools.py",
    ),
    (
        "intergrax/tools/providers/hitl/contracts.py",
        ("76c5b8fffa: decision outputs carry approver_auth_mode."),
        "tests/unit/tools/providers/hitl/test_hitl_tools.py",
    ),
    (
        "intergrax/tools/providers/hitl/handlers.py",
        ("76c5b8fffa: the hitl handlers get the run tenant."),
        "tests/unit/tools/providers/hitl/test_hitl_tools.py",
    ),
    (
        "intergrax/tools/providers/hitl/service.py",
        (
            "76c5b8fffa: hitl reads and writes use the run tenant and the approver comes from the trusted identity. "
            "3d1ab6d167: that identity includes the per-invocation one; stored notes carry a tool-origin marker that "
            "caller text cannot contain."
        ),
        "tests/unit/tools/providers/hitl/test_hitl_tools.py",
    ),
    (
        "intergrax/tools/providers/interaction/handlers.py",
        ("120b41a11f: the interaction handlers are run-tenant-bound: the run tenant replaces the tool input tenant."),
        "tests/unit/tools/core/test_run_tenant_bound_tools.py",
    ),
    (
        "intergrax/tools/providers/memory/handlers.py",
        ("3d1ab6d167: memory.semantic_search gets the run tenant and identity."),
        "tests/unit/applications/test_serving_defaults_tenant_fail_closed.py",
    ),
    (
        "intergrax/tools/providers/memory/service.py",
        (
            "76c5b8fffa and 3d1ab6d167: memory.semantic_search checks the trusted identity against the run tenant "
            "before either branch reads; the episodic branch needs no memory control plane."
        ),
        "tests/unit/applications/test_serving_defaults_tenant_fail_closed.py",
    ),
    (
        "intergrax/tools/providers/message_bus/handlers.py",
        ("120b41a11f: the message bus handlers are run-tenant-bound: the run tenant replaces the tool input tenant."),
        "tests/unit/tools/core/test_run_tenant_bound_tools.py",
    ),
    (
        "intergrax/tools/providers/notify/handlers.py",
        ("120b41a11f: the notify handlers are run-tenant-bound: the run tenant replaces the tool input tenant."),
        "tests/unit/tools/core/test_run_tenant_bound_tools.py",
    ),
    (
        "intergrax/tools/providers/platform/handlers.py",
        ("76c5b8fffa: platform.evaluate_feature_flag is run-tenant-bound."),
        "tests/unit/tools/core/test_run_tenant_bound_tools.py",
    ),
    (
        "intergrax/tools/providers/platform/service.py",
        ("3d1ab6d167: platform.evaluate_feature_flag refuses a user id that is not the trusted identity's."),
        "tests/unit/tools/core/test_run_tenant_bound_tools.py",
    ),
    (
        "intergrax/tools/providers/rag/USAGE.md",
        ("120b41a11f: documents the run-tenant rule of the RAG tools."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/graph_maintenance_handler.py",
        ("120b41a11f: RAG graph maintenance handler: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/graph_maintenance_service.py",
        ("120b41a11f: RAG graph maintenance service: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/handler.py",
        ("120b41a11f: RAG retrieve handler: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/index_lifecycle_handler.py",
        ("120b41a11f: RAG index lifecycle handlers: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/ingest_handler.py",
        ("120b41a11f: RAG ingest handler: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/ingest_job_handler.py",
        ("120b41a11f: RAG ingest job handlers: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/ingest_job_service.py",
        ("120b41a11f: RAG ingest job service: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/ingest_service.py",
        ("120b41a11f: RAG ingest service: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/lifecycle_handler.py",
        (
            "120b41a11f: RAG document lifecycle handlers: the tool works for the run tenant only and refuses "
            "fail-closed."
        ),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/list_collections_handler.py",
        ("120b41a11f: RAG list collections handler: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/preview_handler.py",
        ("120b41a11f: RAG preview handler: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/rag/run_tenant.py",
        ("120b41a11f: shared RAG run-tenant binding: the tool works for the run tenant only and refuses fail-closed."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/tools/providers/records/handlers.py",
        ("76c5b8fffa: records handlers get the run tenant."),
        "tests/unit/tools/providers/records/test_records_tenant_scope.py",
    ),
    (
        "intergrax/tools/providers/records/service.py",
        ("76c5b8fffa: the records store partition is always scoped by the run tenant; a blank run tenant is refused."),
        "tests/unit/tools/providers/records/test_records_tenant_scope.py",
    ),
    (
        "intergrax/tools/registry/tenant_binding.py",
        (
            "76c5b8fffa: shared run-tenant helpers. 3d1ab6d167: trusted_request_identity prefers the per-invocation "
            "identity and refuses a conflict."
        ),
        "tests/unit/applications/test_serving_defaults_tenant_fail_closed.py",
    ),
    (
        "intergrax/tools/registry/wiring.py",
        ("3d1ab6d167: ToolWiringContext has the field run_identity."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
)
