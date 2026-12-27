# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP13 production delta dispositions: the product paths changed by the run-tenant tool binding.

One path-exact row per product path of the change commits (120b41a11f, PR 2357, merged in by 0c66c7aa1d; 76c5b8fffa,
3d1ab6d167, 3946f35c86, 957008431c, 7ef26c3072 and b6e8c0931c), head = b6e8c0931c, which contains all of them.
Each description was
written from their diffs. The witness is a test file that exists and exercises the change; its run is recorded in
``REPIN_13.md``, which is not a ``witness=PASS`` claim. Produced by the implementer; not an
independent verification.
"""

from __future__ import annotations

from typing import Final

# Branch `ecs-s5-42-rec` at `b6e8c0931c`: contains the change commits listed above.
ECS_S2_01_RP13_QUALIFICATION_HEAD: Final[str] = "b6e8c0931ca81d6b3720e01240f9d4bcc2617b43"

ECS_S2_01_RP13_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/local_workspace_application/background_ingest/handler.py",
        ("7ef26c3072: every background ingest job is a service principal, whatever requested_by says."),
        "applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py",
    ),
    (
        "applications/local_workspace_application/model_runtime_proof/stages.py",
        ("7ef26c3072: the host-owned lkw.managed_workspace task takes its identity from lkw_host_identity."),
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        "applications/local_workspace_application/serving/tenant_authority.py",
        (
            "957008431c and 7ef26c3072: lkw_host_identity builds the service principal of a host-owned job; "
            "lkw_request_identity always builds a user principal, whatever the name."
        ),
        "applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py",
    ),
    (
        "applications/local_workspace_application/serving/workspace_routes.py",
        ("7ef26c3072: the host-owned lkw.managed_workspace task takes its identity from lkw_host_identity."),
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
    ),
    (
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
        ("b6e8c0931c: asserts the service principal at a host call site; the ledger counts application test files."),
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        "applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py",
        (
            "957008431c and 7ef26c3072: new test of the principal type of LKW jobs and run users; the ledger counts "
            "application test files."
        ),
        "applications/local_workspace_application/tests/serving/test_lkw_technical_account_identity.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py",
        ("b6e8c0931c: asserts the service principal at a host call site; the ledger counts application test files."),
        "applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_connected_source_materializer.py",
        ("b6e8c0931c: asserts the service principal at a host call site; the ledger counts application test files."),
        "applications/local_workspace_application/tests/workspaces/test_connected_source_materializer.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_hybrid_ask_execution.py",
        ("b6e8c0931c: asserts the service principal at a host call site; the ledger counts application test files."),
        "applications/local_workspace_application/tests/workspaces/test_hybrid_ask_execution.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
        ("b6e8c0931c: asserts the service principal at a host call site; the ledger counts application test files."),
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
    ),
    (
        "applications/local_workspace_application/workspaces/ask_service.py",
        ("7ef26c3072: the host-owned lkw.managed_workspace task takes its identity from lkw_host_identity."),
        "applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py",
    ),
    (
        "applications/local_workspace_application/workspaces/document_indexing.py",
        ("7ef26c3072: the host-owned lkw.managed_workspace task takes its identity from lkw_host_identity."),
        "applications/local_workspace_application/tests/workspaces/test_connected_source_materializer.py",
    ),
    (
        "applications/local_workspace_application/workspaces/hybrid_ask_execution.py",
        ("7ef26c3072: the host-owned lkw.managed_workspace task takes its identity from lkw_host_identity."),
        "applications/local_workspace_application/tests/workspaces/test_hybrid_ask_execution.py",
    ),
    (
        "intergrax/agents/authoring/acp_run.py",
        ("957008431c: the session binds the declarative invoker with the run's canonical identity."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/agents/persistence/declarative_run_binding.py",
        ("957008431c: bind_run of the protocol takes the canonical identity."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/contracts/agent_run.py",
        ("957008431c: AgentRunRequest carries the ingress identity in a private attribute that no payload can set."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/contracts/request_identity_spine.py",
        ("957008431c: require_identity_of_request refuses a carried identity of another tenant or user."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/integrations/_shared/cloud_task_queue.py",
        ("120b41a11f: the queue remembers the tenant of each task it enqueued and refuses a handle of another tenant."),
        "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py",
    ),
    (
        "intergrax/runtime/nexus/agents/acp_uaep_shim.py",
        ("957008431c: the shim passes the carried canonical identity to the RuntimeRequest."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
        ("957008431c: the run binding holds the canonical identity and the built RuntimeRequest carries it."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/runtime/nexus/agents/runtime_request_bridge.py",
        ("957008431c: only a real canonical identity is carried onto AgentRunRequest; a user id is never promoted."),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "3d1ab6d167: _execute_once sets ToolExecutionRequest.run_identity from the canonical identity of the "
            "run's request, over any caller value."
        ),
        "tests/unit/runtime/nexus/tools/test_run_identity_invocation.py",
    ),
    (
        "intergrax/tools/core/run_tenant_handler.py",
        (
            "120b41a11f: run-tenant refusal reasons, RunTenantRefusedError and the refusal of a foreign tenant named "
            "in any input carrier. 3d1ab6d167: the handlers put the run identity on the wiring context."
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
            "3d1ab6d167 and 3946f35c86: cost.forecast_spend returns no TENANT envelope of another tenant; a run "
            "tenant whose id reads like a budget scope is refused. The cost tool ids stay re-exported."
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
        (
            "3d1ab6d167 and 957008431c: platform.evaluate_feature_flag refuses a user id that is not the trusted "
            "identity's, or an identity of another tenant than the run tenant."
        ),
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
