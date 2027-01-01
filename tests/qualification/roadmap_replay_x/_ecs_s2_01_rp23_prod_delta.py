# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP23 production delta dispositions: the product repairs merged after RP22.

ECS-S5-42 FIXW, FIXX, FIXY, FIXZ, FIXAA, FIXAB. One path-exact row per path, head = 0a7392800f, the merge that
contains all of them (FIXAB does not contain FIXAA). Each description was written from the diff. The witness is a
test file that exists and covers the change. Which of them were run is recorded in ``REPIN_23.md``; a row is not a
``witness=PASS`` claim. Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# ECS-S5-42-FIXAB merge; it contains the product commits of FIXW, FIXX, FIXY, FIXZ, FIXAA and FIXAB.
ECS_S2_01_RP23_QUALIFICATION_HEAD: Final[str] = "0a7392800f25838009bcfb6a0a377ca5a23fef07"

ECS_S2_01_RP23_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/legal_application/docs/BUILD_AND_DEPLOY.md",
        (
            "befefcb819 (FIXX): the build document names both installed LLM extras, llm-cohere-native and llm-ollama, "
            "and the full list of extras of the application, including parsing-docling."
        ),
        "tests/unit/applications/test_application_dependency_model.py",
    ),
    (
        "applications/local_workspace_application/README.md",
        (
            "6b2060dabb (FIXW): the tenant note of background jobs states what a worker does with a job of a tenant "
            "it does not run: apart from the retention sweep of a covered tenant it writes no status there, the job "
            "stays PENDING, and the refusal is logged and kept for 30 days."
        ),
        "tests/unit/queueing/test_kafka_worker_tenant_coverage.py",
    ),
    (
        "applications/local_workspace_application/host/background_worker_factory.py",
        (
            "0fd3deb7a8 (FIXAA): an injected worker constructor must declare tenant_coverage by name, or the build "
            "fails at start."
        ),
        "tests/unit/applications/local_workspace_application/test_lkw_background_worker_constructor_seam.py",
    ),
    (
        "applications/local_workspace_application/tests/file_watcher/test_enqueue_retry.py",
        (
            "0fd3deb7a8 (FIXAA): new test: the file watcher's retry of an enqueue that raised passes the Kafka "
            "queue's run id rule."
        ),
        "applications/local_workspace_application/tests/file_watcher/test_enqueue_retry.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py",
        (
            "0fd3deb7a8 (FIXAA): new test: an injected worker constructor without a named tenant_coverage parameter "
            "is refused."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_background_injected_constructor.py",
    ),
    (
        "intergrax/agents/persistence/declarative_run_binding.py",
        ("befefcb819 (FIXX): adds DECLARATIVE_RUN_BINDING_VERSION 2.0.0 for the bind_run call shape."),
        "tests/unit/contracts/test_ecs_s5_42_fixx_contract_versions.py",
    ),
    (
        "intergrax/applications/_shared/checkpoint_introspection_routes.py",
        (
            "4b0c4ff979 (FIXAB): the tenant resolution of reads is renamed to resolve_read_tenant_id so the dashboard "
            "routes use it; its logic is unchanged."
        ),
        "tests/unit/applications/test_product_observability_dashboard_routes.py",
    ),
    (
        "intergrax/applications/_shared/declarative_tool_wiring.py",
        (
            "befefcb819 (FIXX): the declarative invoker composition takes an optional audit_sink and passes it to the "
            "governance boundary."
        ),
        "tests/unit/applications/shared/test_product_declarative_invoker_governance.py",
    ),
    (
        "intergrax/applications/_shared/product_observability_dashboard_routes.py",
        (
            "4b0c4ff979 (FIXAB): the dashboard data reads require the harness API key and a verified tenant and fail "
            "closed; host liveness stays open."
        ),
        "tests/unit/applications/test_product_observability_dashboard_routes.py",
    ),
    (
        "intergrax/contracts/agent_run.py",
        (
            "befefcb819 (FIXX): docstring only: canonical_identity is runtime-only and is not in the agent_run.v1 "
            "wire form."
        ),
        "tests/unit/contracts/test_ecs_s5_42_fixx_contract_versions.py",
    ),
    (
        "intergrax/contracts/governance_audit_read.py",
        (
            "befefcb819 (FIXX): adds the GovernanceAuditEventSource protocol (events, dropped_event_count). "
            "e58732e398 (FIXZ): adds its version 1.0.0."
        ),
        "tests/unit/runtime/agent_governance/test_audit_read_dropped_events.py",
    ),
    (
        "intergrax/contracts/middleware_hook_semantics.py",
        ("befefcb819 (FIXX): adds MIDDLEWARE_EXECUTION_SUBJECT_FACET_VERSION 2.0.0."),
        "tests/unit/contracts/test_ecs_s5_42_fixx_contract_versions.py",
    ),
    (
        "intergrax/integrations/_shared/document_store_query_support.py",
        (
            "cbf982f5b1 (FIXY): row_key ascending is the last sort key, and prefix_end (code point successor) lives "
            "here. 4b0c4ff979 (FIXAB): the MongoDB keyset filter states both sides of the null boundary."
        ),
        "tests/unit/integrations/providers/document_store/test_sort_ties.py",
    ),
    (
        "intergrax/integrations/contracts/document_store.py",
        (
            "4b0c4ff979 (FIXAB): the query docstring states the row_key order of tied rows; the other changes are "
            "line layout."
        ),
        "tests/unit/integrations/test_document_store_query_contract.py",
    ),
    (
        "intergrax/integrations/providers/document_store/cassandra/client.py",
        (
            "cbf982f5b1 (FIXY): the prefix upper bound is the code point successor instead of the appended U+FFFF; a "
            "prefix without a successor is read from its lower bound only."
        ),
        "tests/unit/integrations/providers/document_store/test_cassandra.py",
    ),
    (
        "intergrax/integrations/providers/document_store/mongodb/client.py",
        (
            "cbf982f5b1 (FIXY): a sorted query orders by row_key last and the keyset filter gets the last row key, so "
            "tied rows are all returned."
        ),
        "tests/unit/integrations/providers/document_store/test_sort_ties.py",
    ),
    (
        "intergrax/integrations/providers/document_store/postgresql/client.py",
        (
            "cbf982f5b1 (FIXY): the private prefix end function is replaced by the shared prefix_end; the SQL is "
            "unchanged."
        ),
        "tests/unit/integrations/providers/document_store/test_postgresql_query_pushdown.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/rabbitmq/bundle.py",
        ("6b2060dabb (FIXW): docstring only: all workers on one queue need the same coverage."),
        "tests/unit/queueing/test_worker_coverage_binding.py",
    ),
    (
        "intergrax/queueing/providers/broker_task_queue_base.py",
        (
            "6b2060dabb (FIXW): adds the check that refuses a blank or padded tenant at enqueue. 0fd3deb7a8 (FIXAA): "
            "adds the key of a task's submission record."
        ),
        "tests/unit/queueing/test_broker_enqueue_tenant.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_delivery.py",
        (
            "6b2060dabb (FIXW): parse_named_task returns a named task also with a blank or padded tenant; "
            "parse_envelope still refuses it through tenant_is_usable."
        ),
        "tests/unit/queueing/test_kafka_worker_tenant_coverage.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_task_queue.py",
        (
            "6b2060dabb (FIXW): enqueue refuses a blank or padded tenant. 0fd3deb7a8 (FIXAA): a run id names one "
            "submission until purge; another submission is refused, a settled task is not reset."
        ),
        "tests/unit/queueing/test_kafka_run_id_reuse.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_task_queue.py",
        ("6b2060dabb (FIXW): enqueue refuses a blank or padded tenant before any effect."),
        "tests/unit/queueing/test_broker_enqueue_tenant.py",
    ),
    (
        "intergrax/queueing/providers/rabbitmq/rabbitmq_worker.py",
        (
            "6b2060dabb (FIXW): a task with a blank or padded tenant ends FAILED with its status row, and a failed "
            "name resolution is transient. e58732e398 (FIXZ): permanent broker errors are decided first and a "
            "suppressed context is not followed."
        ),
        "tests/unit/queueing/rabbitmq/test_rabbitmq_worker.py",
    ),
    (
        "intergrax/queueing/providers/tenant_coverage.py",
        (
            "6b2060dabb (FIXW): a coverage without its host tenant is refused. e58732e398 (FIXZ): blank or padded ids "
            "are refused. 0fd3deb7a8 (FIXAA): adds require_named_coverage_parameter."
        ),
        "tests/unit/queueing/test_kafka_worker_tenant_coverage.py",
    ),
    (
        "intergrax/queueing/task_index.py",
        ("0fd3deb7a8 (FIXAA): a purge also deletes the submission record of the task."),
        "tests/unit/queueing/test_kafka_run_id_reuse.py",
    ),
    (
        "intergrax/runtime/agent_governance/audit_read.py",
        (
            "befefcb819 (FIXX): the read port takes a GovernanceAuditEventSource and refuses every read once the sink "
            "dropped an event."
        ),
        "tests/unit/runtime/agent_governance/test_audit_read_dropped_events.py",
    ),
    (
        "intergrax/runtime/architecture/cost_quota.py",
        ("befefcb819 (FIXX): schema_version of the report is 2.0.0: a limit without scope_kind can now deny."),
        "tests/unit/contracts/test_ecs_s5_42_fixx_contract_versions.py",
    ),
    (
        "intergrax/runtime/architecture/tenant_fairness_quota.py",
        ("befefcb819 (FIXX): schema_version of the plan is 2.0.0: a limit without scope_kind can now deny."),
        "tests/unit/contracts/test_ecs_s5_42_fixx_contract_versions.py",
    ),
    (
        "intergrax/runtime/hooks/llm_hooks.py",
        (
            "befefcb819 (FIXX): the LLM hook subject carries the request tenant as the resource tenant; an import is "
            "tidied."
        ),
        "tests/unit/runtime/hooks/test_llm_hooks_tenant_scope.py",
    ),
    (
        "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        (
            "6b2060dabb (FIXW): rows of the four store tables left in public refuse the store unless acknowledged. "
            "e58732e398 (FIXZ): the catalog is read and an unreadable table is warned about. 4b0c4ff979 (FIXAB): the "
            "check is the shared unread_public_tables."
        ),
        "tests/unit/runtime/long_running/test_postgresql_checkpoint_schema.py",
    ),
    (
        "intergrax/runtime/long_running/scheduler.py",
        (
            "6b2060dabb (FIXW): a tenant-bound scheduler logs once how many due rows of other tenants it leaves. "
            "e58732e398 (FIXZ): the report says when the check was cut off."
        ),
        "tests/unit/runtime/long_running/test_scheduler_host_tenant.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "befefcb819 (FIXX): a call ended by cancellation or parent deadline before submit releases the "
            "idempotency claim."
        ),
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_tsg_claim_release.py",
    ),
    (
        "intergrax/runtime/persistence/postgresql_opens.py",
        (
            "6b2060dabb (FIXW): the task checkpoint open passes acknowledge_unread_public_rows. 4b0c4ff979 (FIXAB): "
            "the decision checkpoint open refuses unacknowledged rows left in public."
        ),
        "tests/unit/runtime/long_running/test_postgresql_checkpoint_schema.py",
    ),
    (
        "intergrax/runtime/task/worker_bootstrap.py",
        (
            "6b2060dabb (FIXW): blank or padded sweep tenant ids are refused. 0fd3deb7a8 (FIXAA): the public artifact "
            "service composition requires sweep_tenant_ids, and a composition with an artifact store must name them "
            "in every mode."
        ),
        "tests/unit/queueing/test_worker_coverage_binding.py",
    ),
    (
        "intergrax/skills/registry/factory.py",
        ("befefcb819 (FIXX): an interrupted bundle also restores the skill registry (BaseException)."),
        "tests/unit/skills/test_skill_bundle_removal_refused.py",
    ),
)
