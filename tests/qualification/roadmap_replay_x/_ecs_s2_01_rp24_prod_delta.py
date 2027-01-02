# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP24 production delta dispositions: the last product repair batch, merged after RP23.

ECS-S5-42 FIXAC. One path-exact row per path, head = 77b64f08dc, its merge. Each description was written from the
diff. The witness is a test file that exists and covers the change. Which of them were run is recorded in
``REPIN_24.md``; a row is not a ``witness=PASS`` claim. Produced by the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# ECS-S5-42-FIXAC merge; product diff against its first parent.
ECS_S2_01_RP24_QUALIFICATION_HEAD: Final[str] = "77b64f08dc6c08c08c71122221cb30eda83cf810"

ECS_S2_01_RP24_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/local_workspace_application/file_watcher/runtime.py",
        (
            "77b64f08dc (FIXAC): after an enqueue the watcher reads the task status. A task settled FAILED or "
            "DEAD_LETTERED gives enqueue_failed with background_ingest_task_settled_failed and the change stays "
            "pending; a status that cannot be read is logged and the enqueue counts as accepted."
        ),
        "applications/local_workspace_application/tests/file_watcher/test_enqueue_retry.py",
    ),
    (
        "applications/local_workspace_application/tests/file_watcher/test_enqueue_retry.py",
        (
            "77b64f08dc (FIXAC): new cases: a repeat of a failed or dead-lettered run id that publishes nothing"
            " is not reported as enqueued and the change stays pending."
        ),
        "applications/local_workspace_application/tests/file_watcher/test_enqueue_retry.py",
    ),
    (
        "intergrax/applications/_shared/harness_host_runtime.py",
        (
            "77b64f08dc (FIXAC): the host tenant binding passes require_tenant from wiring_fails_closed, so a "
            "fail-closed host composed without a tenant runs no task."
        ),
        "tests/unit/applications/test_host_tenant_bound_execution.py",
    ),
    (
        "intergrax/applications/_shared/product_observability_dashboard_routes.py",
        (
            "77b64f08dc (FIXAC): the two dashboard data routes refuse a verified tenant that is neither the "
            "host's served tenant nor its diagnostics owner with 403 host_tenant_mismatch; a host without a bound "
            "tenant compares nothing."
        ),
        "tests/unit/applications/test_product_observability_dashboard_routes.py",
    ),
    (
        "intergrax/applications/_shared/product_observability_dashboard_wiring.py",
        (
            "77b64f08dc (FIXAC): the router receives the bound host tenant and the runtime tenant; the rest of "
            "the change is import order and formatting."
        ),
        "tests/unit/applications/test_product_observability_host_composition.py",
    ),
    (
        "intergrax/applications/harness/app.py",
        (
            "77b64f08dc (FIXAC): HarnessApplication takes an optional tenant_id, without a default value, and "
            "passes it to the host runtime."
        ),
        "tests/unit/applications/test_scaffold_host_tenant.py",
    ),
    (
        "intergrax/queueing/providers/kafka/kafka_task_queue.py",
        (
            "77b64f08dc (FIXAC): PENDING is written by compare_and_set on the status that was read, so a repeat"
            " cannot unsettle a task that finished in between; the task index row is added only when it is missing."
        ),
        "tests/unit/integrations/providers/message_bus/test_kafka.py",
    ),
    (
        "intergrax/runtime/nexus/context/context_manager.py",
        (
            "77b64f08dc (FIXAC): the async build writes the shared context on the task only after the "
            "after-hook allowed the bundle; a blocked build leaves the task metadata as it was."
        ),
        "tests/unit/runtime/nexus/context/test_context_manager_hook_block.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "77b64f08dc (FIXAC): the two refusals raised without an authorization boundary add the trace event "
            "meaningful_side_effect_authorization_required, and a failing trace does not replace the refusal."
        ),
        "tests/unit/runtime/nexus/tools/test_ecs_s5_39_opp_no_rule_no_port.py",
    ),
    (
        "intergrax/runtime/task/host_tenant_gate.py",
        (
            "77b64f08dc (FIXAC): bind takes require_tenant; with it a blank host tenant refuses each task with "
            "host_tenant_required."
        ),
        "tests/unit/applications/test_host_tenant_bound_execution.py",
    ),
    (
        "intergrax/scaffold/application_setting_specs.py",
        (
            "77b64f08dc (FIXAC): a generated product host lists the HOST_TENANT_ID setting; the other change is"
            " a wrapped line."
        ),
        "tests/unit/applications/test_scaffold_host_tenant.py",
    ),
    (
        "intergrax/scaffold/new_application_product.py",
        (
            "77b64f08dc (FIXAC): a generated product host reads HOST_TENANT_ID into host_tenant_id and passes "
            "it to the host runtime."
        ),
        "tests/unit/applications/test_scaffold_host_tenant.py",
    ),
)
