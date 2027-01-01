# ECS-S5-42-FIXAA record

Item: the last product repairs of the worker and queue area before the candidate is pinned.
Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.
Written by the implementer. Not an independent verification; sets no qualification status and no `PASS`.

## FIXQ-COVERAGE-BINDING

| Defect | Fix | Behaviour change for callers |
|---|---|---|
| An injected Local Workspace constructor with `**kwargs` could drop `tenant_coverage` | `require_named_coverage_parameter` (`queueing/providers/tenant_coverage.py`) | An injected one is refused with `TypeError` before it is called. |
| A host composing the sweep itself got an unrestricted `sweep_handler` | `worker_bootstrap.compose_worker_artifact_services` wraps the execution one | It takes `sweep_tenant_ids` with no default. `None` is an explicit choice of every tenant; blank or padded ids are refused. |
| Lab-mode Nexus composition without sweep tenant ids stayed unrestricted | Silence differs from `None` in `build_nexus_task_execution_registry` and `create_nexus_celery_worker_app` | With `artifact_store` the argument must be named. Production still refuses `None`. |

Four calls in the existing D8 worker bootstrap test now name `None`; no assertion changed.

Left open: `intergrax.runtime.execution.agent_runtime_context.compose_worker_artifact_services` is in a frozen
baseline and was not changed. A host importing it from there still gets an unrestricted handler. The Local
Workspace factory imports it and replaces the registered sweep with its own restricted one.
A constructor that names `tenant_coverage` and then ignores it is not detected.
The signature check uses `inspect` in the queueing package: the Local Workspace worker sources forbid that
symbol (`test_lkw_background_worker_constructor_seam.py`), and the check is not a fault seam.

## FIXO-V6: a run id reused on the Kafka queue

Defect: every enqueue wrote `PENDING`, so a repeat reset a settled task, under any task name.
Fix (`KafkaTaskQueue.enqueue`, documented there; the `TaskQueue` port is unchanged): the first use of a run id
records a digest of task name and payload under `task:<id>:submission`, by `compare_and_set`.

Behaviour change for callers:
- another task name or payload under a used run id raises `ValueError("kafka_task_queue_run_id_reused")`;
- a repeat of a settled task (`SUCCEEDED`, `FAILED`, `DEAD_LETTERED`) returns its handle; nothing is written (corrected by FIXAC: this was not true for a repeat that raced with the finishing worker, which could write `PENDING` over the settled status; see `FIXAC_RECORD.md`),
  published or emitted. Running a failed or cancelled task again needs a new run id or a purge;
- a repeat of an unsettled task publishes again as before; a `RUNNING` status is no longer set back to `PENDING`;
- `purge_completed` also removes the record, so the run id is free again;
- a task settled before this change has no record: any repeat returns it unchanged.

A manual background ingest without `change_token` derives the same run id for the same paths: after it settled,
a repeat no longer publishes, also when the file content changed. The file watcher sends a `change_token`.

Not closed: any registered task name can still be enqueued under a fresh run id.

## Checks

Red before the repair (four new or extended files): 17 failed, 14 passed.
Green after it (the same files and the D8 worker bootstrap file): 35 passed.
Dependent files (80 named by `git grep`, `tests/integration` left out), three batches: 1593 passed, 16 failed.
- 10: the signature check also hit the default constructor, which two test files replace with a mock. The check
  now applies to injected constructors only.
- 5: compose tests without `.env`.
- 1: `test_p6_impact_map_coverage.py` reports 47 modules without a check; none is in queueing, the worker
  bootstrap or Local Workspace. Not repaired here.
Rerun of the affected and changed files, `.env` copied from `.env.example` and removed afterwards: 204 passed.

## Not proven

No live Kafka, broker, Docker or external key-value store. The submission record and the status are two writes,
not one transaction. No broad run.
