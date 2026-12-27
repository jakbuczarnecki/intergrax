# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP15 production delta dispositions: product paths whose combined content no earlier row head holds.

The merge f284dc39c4 combines development commit 7f6de042 (PR 2361) with the campaign branch, which carries the
scheduler tenant work (SCH, SCH2), the MIN fixes and the RP15 follow-up 00349f4ae3. One path-exact row per path,
head = 00349f4ae3. Each description was written from the diff. The witness is a test file that exists and
exercises the change; its run is recorded in ``REPIN_15.md``, which is not a ``witness=PASS`` claim. Produced by
the implementer; not an independent verification.
"""

from __future__ import annotations

from typing import Final

# Branch `ecs-s2-01-rp15`: the last product commit after the merge.
ECS_S2_01_RP15_QUALIFICATION_HEAD: Final[str] = "00349f4ae3edc0b8f4e5dc045f86f374e779814f"

ECS_S2_01_RP15_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/lab_application/host/factory.py",
        ("807539b774: the lab host passes its sandbox tenant to the long-running scheduler wiring."),
        "tests/unit/applications/test_ecs_s5_42_sch2_scheduler_host_tenant.py",
    ),
    (
        "applications/local_workspace_application/model_runtime_proof/stages.py",
        ("17359de7f8: the model runtime proof task takes a minted canonical task id instead of a run id."),
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
        ("4beca3651c: the proof test asserts the canonical task id of the proof task."),
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        "intergrax/applications/_shared/harness_host_auxiliary_wiring.py",
        (
            "4f4247d8df, 807539b774, f284dc39c4: the host scheduler wiring takes the tenant from the bound "
            "runtime execution or host_tenant_id, refuses two different tenants and warns when unbound; the gate "
            "is imported from runtime/task."
        ),
        "tests/unit/applications/test_harness_host_scheduler_tenant.py",
    ),
    (
        "intergrax/runtime/long_running/paused_row_isolation.py",
        ("0d44a9b34b: the log of an unreadable paused row no longer carries the tenant id."),
        "tests/unit/runtime/long_running/test_p13_list_paused_unreadable_row.py",
    ),
    (
        "intergrax/runtime/long_running/persistence_contract.py",
        (
            "807539b774: list_paused takes a tenant filter and a tenant-bound composition refuses a store method "
            "without one."
        ),
        "tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py",
    ),
    (
        "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        (
            "4f4247d8df, 807539b774: tenant-filtered claim, expiry and listing, and claim_action expires only the "
            "requested ledger key."
        ),
        "tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py",
    ),
    (
        "intergrax/runtime/long_running/scheduled_resume.py",
        (
            "4f4247d8df: claim_due takes a tenant filter; with one, rows of another tenant are neither claimed "
            "nor changed."
        ),
        "tests/unit/runtime/long_running/test_scheduler_host_tenant.py",
    ),
    (
        "intergrax/runtime/long_running/scheduler.py",
        (
            "4f4247d8df, 807539b774, 00349f4ae3: a bound scheduler acts only on rows of its tenant; "
            "schedule_resume requires the exact tenant id."
        ),
        "tests/unit/runtime/long_running/test_scheduler_host_tenant_gaps.py",
    ),
    (
        "intergrax/runtime/long_running/store.py",
        (
            "4f4247d8df, 807539b774: the SQLite store filters paused, scheduled, claim and ledger statements by "
            "tenant and ledger key."
        ),
        "tests/unit/runtime/long_running/test_scheduler_host_tenant.py",
    ),
    (
        "intergrax/runtime/long_running/uncertain_reconciler.py",
        (
            "4f4247d8df, 807539b774, 00349f4ae3: the reconciler is tenant-bound; the docstring states when a "
            "lease-expired ledger action ends UNCERTAIN."
        ),
        "tests/unit/runtime/long_running/test_scheduler_host_tenant.py",
    ),
    (
        "intergrax/runtime/long_running/wiring.py",
        ("4f4247d8df: scheduler composition binds the host tenant and refuses recurrence rules of another tenant."),
        "tests/unit/runtime/long_running/test_scheduler_host_tenant.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "f284dc39c4 (PR 2361 with 2ff335eab4, 4f4247d8df): the run-tenant check also reads the registration "
            "wiring tenant, combined with the claim and effect-boundary changes of the campaign."
        ),
        "tests/unit/tools/core/test_run_tenant_bound_tools.py",
    ),
    (
        "intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py",
        ("6b3aeb7102: execution-bound catalog runs carry the host-bound request identity."),
        "tests/unit/runtime/nexus/tools/test_execution_bound_catalog_invoker_identity.py",
    ),
    (
        "intergrax/runtime/task/host_tenant_gate.py",
        (
            "f284dc39c4: the host tenant gate moved by PR 2361 from applications/_shared keeps the campaign "
            "host_tenant_id property."
        ),
        "tests/unit/applications/test_host_tenant_bound_execution.py",
    ),
    (
        "intergrax/tools/providers/records/handlers.py",
        (
            "f284dc39c4 (PR 2361 with 770a679a04): the run tenant is passed into the replaced request, combined "
            "with the import order of the development side."
        ),
        "tests/unit/tools/providers/records/test_records_tenant_scope.py",
    ),
)
