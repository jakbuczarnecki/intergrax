# ECS-S5-42 FIXAC record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`

Base: `6a91d9e9ed` (`ec-integration`). Scope: AA-1, AA-2, AB-1, INV-1, AUDC-OBS-CONTEXT-HOOK, TEN3-F5
(questions A12, A13, A15, A17, A16, A23). All six were read in the code first and all six were true.
This record does not change `OPERATOR_QUESTIONS.md` or the registers.

## AA-1: a Kafka repeat could unsettle a task

Wrong: `KafkaTaskQueue.enqueue` read the status and then wrote `PENDING` without a condition. A repeat that
raced with the finishing worker left a settled task `PENDING` for ever.

Changed: `PENDING` is written by `compare_and_set` on the value that was read. When the write loses, the status
is read again; a settled task returns its handle and nothing is published. The task index row is added only
when it is missing.

Correction (ECS-S5-42-REG11, 2027-01-02): this record also said "so the worker's status in the index is not
overwritten". That is wrong. When two first enqueues of one run id overlap, the slower one can index `PENDING`
after the worker indexed `SUCCEEDED` (finding AC-1 of `INDEPENDENT_DELTA_FIXAC.md`, row FIXAC-AC1).

Sibling providers: the pattern is only in the Kafka queue. RabbitMQ, Celery and the cloud queue mint a new id
for each enqueue. `DocumentStoreTaskQueue` creates with `put_if_absent` and reindexes only `PENDING` rows.

Behaviour change on upgrade: none for a caller that does not race. A repeat that loses to a starting worker
still publishes and no longer writes a status.

Evidence (`test_kafka.py`, injected interleaving, no sleeps): red 5 failed, green 5 passed.

Not proven: no live broker or live key-value store.

## AA-2: the file watcher reported "enqueued" when nothing was published

Wrong: a repeat of a failed run id returns its handle without a publish, and the watcher reported `enqueued`
and dropped the change.

Changed (`file_watcher/runtime.py`): after an enqueue the watcher reads the task status. `FAILED` or
`DEAD_LETTERED` gives `enqueue_failed` with the error id `background_ingest_task_settled_failed`, and the
change stays pending, so the checkpoint does not record the file as ingested. Run id derivation is unchanged.

Behaviour change on upgrade: such a batch stays pending and is checked again every cycle, without a publish.
The operator sees `file_watcher_enqueue_failed` with the new error id. A later change of the watched files
gives a new change token and run id, which publishes and includes the pending file. `SUCCEEDED` is still
reported as `enqueued`. When the status cannot be read, the watcher logs `file_watcher_task_status_unavailable`
and treats the enqueue as accepted, as before.

Evidence (`test_enqueue_retry.py`): red 2 failed, green 2 passed.

Not proven: no live broker. An unchanged failed file is still not run again by itself.

## AB-1: the dashboard served a verified tenant that is not the host's

Wrong: any verified tenant could read the host totals and flags.

Changed: the two dashboard routes refuse a foreign tenant with 403 `host_tenant_mismatch`, by the existing
`refuse_foreign_host_tenant`. Two tenants are the host's own: the served tenant of the bound execution, and the
host runtime tenant that owns the diagnostics shown (in the governed contractor host these differ).

Behaviour change on upgrade: with an identity provider that serves several tenants, other tenants now get 403.
A host without a bound tenant compares nothing and behaves as before. A single tenant host keeps working.

Evidence: the route tests and the composition test. First red run: 7 failed. Four of them were the control
cases, which failed only because the router had no tenant argument yet. Green: all passed.

Not changed and not proven: in the governed contractor host the served tenant still reads diagnostics scoped to
the host runtime tenant, as before.

## INV-1: two refusals left no trace event

Wrong: the two refusals raised when no authorization boundary exists (`not_configured` in production mode,
`no_applicable_rule`) added no trace event.

Changed (`tools/invoker.py`): both add `meaningful_side_effect_authorization_required`, as the neighbouring
refusals do. A failing trace does not replace the refusal. A local import lower in the same function was
removed, because it made the two trace names local and the event failed silently.

Behaviour change on upgrade: one more trace event for each such refusal.

Evidence (`test_ecs_s5_39_opp_no_rule_no_port.py`): red 2 failed, green 2 passed.

Not closed: the later `not_configured` raises in the same method, reached after a boundary exists (no
authorization result or an inconsistent one), are outside this finding and add no such event.

## AUDC-OBS-CONTEXT-HOOK: a blocked build left shared context on the task

Wrong: the async path initialized the shared context on the task before the after-hook could block the bundle.

Changed (`context_manager.py`): the async path reads with `get_or_create_shared_task_context` and calls
`ensure_shared_context` only after the after-hook allowed. The synchronous path is unchanged.

Behaviour change on upgrade: a blocked build leaves the task metadata as it was.

TRACE-X pin: the P4 registry held line 239 of this file. The line moved, so the entry is now anchored on the
`RuntimeConfig` call inside `ContextManager.build_agent_context_async`.

Evidence (`test_context_manager_hook_block.py`): red 1 failed, green passed. The registry parity test
`test_txp4r5_q04_production_composition_registry_parity` passed.

Not run: TRACE-X, COMPAT-X, replay and freshness suites. Inventories that hold line numbers of this file are
left to the later item.

## TEN3-F5: a blank host tenant let every task pass

Wrong: a host composed without a tenant refused nothing.

Changed: `TenantBoundHostTaskExecution.bind` takes `require_tenant`. `build_harness_host_runtime` sets it from
`wiring_fails_closed` (product profile or strict mode). Such a host without a tenant refuses each task with
`host_tenant_required`. Laboratory and development hosts are unchanged.

Behaviour change on upgrade: a product or strict host without a tenant no longer runs tasks. Set its host
tenant. Many such hosts were already refused at composition (declarative catalog tools, online evaluation
registry); this gate covers the others. The `intergrax_assistant`, `poc_template` and `attestation_demo`
factories use laboratory defaults and are unchanged.

Follow-up, checked by composing the hosts:

- Product scaffold: as generated, the host does not compose, at the base too. It passes no durable document
  store, its shipped skill bundle needs tools the host does not carry, and a skill on such a host already
  requires a tenant at composition (`skill policy fragments require a host tenant scope`). With those worked
  round, it then stops on agent package closure and on the PostgreSQL driver. It also had no way to name a
  tenant.
- `HarnessApplication`: in strict mode it does not compose, at the base too (no durable profile revision
  store). With the product profile it does not compose without a document store (central diagnostics).
- Lab and minimal scaffold: no fail-closed posture can be generated, so they are unchanged.

New: a generated product host reads `<PREFIX>_HOST_TENANT_ID` into `host_tenant_id` and passes it to the
runtime; `.env.example` and `CONFIGURATION.md` list it, commented out. `HarnessApplication` takes an optional
`tenant_id`. Neither has a default value, and without a tenant the refusal stays.

Evidence (`test_scaffold_host_tenant.py`): red against the unchanged product files 4 failed, 1 passed (the refusal without a
tenant); green 5 passed. `HarnessApplication` in a balanced product posture, with a document store supplied by the test, runs
its own tenant, refuses another (`host_tenant_mismatch`) and refuses everything without a tenant
(`host_tenant_required`). For the generated host the test proves the tenant the factory hands to composition.

Evidence (`test_host_tenant_bound_execution.py`): red 4 failed, green passed. One existing assertion lists the
bound fields and now includes the new one.

Not covered: `NexusWorkerExecution` binds its gate without a posture and does not require a tenant. The
governed contractor host binds no gate in non-strict mode without a configured run tenant. The strict-only case
(laboratory profile with strict mode) is covered by the shared predicate, not by a composed test. No generated product host and no strict
`HarnessApplication` was run with a task; making them compose needs durable stores, a matching tool profile and their live backends, outside this item.

## Checks

Seven test files and the TRACE-X pin test, green: 63 passed.

Follow-up: the new test, `tests/unit/scaffold`, the minimal harness test and the test files that reference the
scaffold or `HarnessApplication`, one run: 268 passed, 1 skipped.

Dependents of the changed modules, one batch of 265 test files: 2715 passed, 4 skipped, 14 failed. All 14 stop
on a package that this environment does not have: `confluent_kafka` (2 Kafka integration tests) and `chromadb`
(12 tests in `test_production_composition_store_continuity.py` and
`test_reference_production_lifecycle_launcher.py`). They did not reach an assertion here; CI has to run them.

`ruff check` and `ruff format --check` on the touched files pass. `pyright` on the touched product files reports
15 errors; each reported line is older than this change.
