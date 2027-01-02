Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W8-01 - capacity, in-process part (phase A candidate)

State: candidate prepared in phase A on base `b4128369bd`. **Process-local only.** Nothing here is
distributed admission, a distributed queue or evidence of scaling. Not qualified.

## 1. Re-confirmed facts at the base

| Fact | Evidence |
| --- | --- |
| Host root admission is never set | `HostTaskExecution._execution_capacity_admission` defaults to `None`; `build_host_task_execution` (`runtime/execution/nexus_host_execution.py:39`) has no parameter for it |
| Recovery admission is unbound | same builder: no parameter for `_recovery_admission` |
| Fan-out service is not constructed by a host | W7-07 dossier (`BoundedMultiAgentFanOutService`); not re-searched beyond that record |
| Child execution takes no root slot | `runtime/execution/child.py`; `test_ee_b1_2_capacity_child_execution_interaction.py` |

## 2. What the candidate changes

| Deliverable | Mechanism | State |
| --- | --- | --- |
| Host composition | `compose_host_execution_capacity_admission` (`applications/_shared/host_execution_capacity_policy.py`); slots = `orchestration_profile.max_inflight_nodes` | code exists; **not wired** |
| Release exactly once | existing idempotent permit; a waiter granted and then cancelled hands the slot on | code |
| Nested admission | a wait that only the waiting task could end is refused at once (`ExecutionCapacitySelfDeadlockError`, a subclass of the admission timeout error) | code |
| Nested fan-out | the outer limit is split between outer workers and inherited by nested calls; nested calls never wait for a parent slot | code, active for `council_deliberation` |
| Bounded queue | `max_waiting`, `max_waiting_per_tenant`; refusal `ExecutionCapacityQueueFullError` | code |
| Observability | `active_count`, `waiting_count`, `make_process_local_admission_depth_provider` for `CapacitySignalCollector.queue_depth_provider`; `on_backpressure` for `record_backpressure` | code; not wired |

Refusal types (II-OPR-06.15): overload is the `ExecutionCapacityAdmissionError` family. Budget
exhaustion and policy denial raise other families, so the three stay distinguishable by type.

**Fairness rule (WAIT mode).** A freed slot goes to the waiting tenants in round-robin order,
first-in first-out inside a tenant. The k-th waiter of a tenant is granted within `k * T` freed
slots, `T` = tenants waiting. Entry to the line is protected only if
`max_waiting_per_tenant * tenants <= max_waiting`. REJECT mode has no line and no fairness rule.
The rule bounds slot grants, not time: it assumes holders finish.

## 3. Wiring still needed (other owners)

1. `nexus_host_execution.build_host_task_execution`: add
   `execution_capacity_admission: ExecutionCapacityAdmissionPort | None = None` and pass
   `_execution_capacity_admission=execution_capacity_admission`. The same parameter has to be
   forwarded by `environment_host_task_execution` and `worker_host_task_execution_composition`.
2. Host wiring (IIS-W2-06, `harness_host_runtime.py`), one instance per host process:

```python
admission = compose_host_execution_capacity_admission(
    env,
    max_waiting_root_executions=32,
    max_waiting_per_tenant=8,
    wait_timeout_seconds=30.0,
    on_backpressure=collector.record_backpressure,
)
# pass to build_environment_host_task_execution(..., execution_capacity_admission=admission)
```

The numbers above are placeholders from no measurement; the host must choose them.

## 4. Defaults kept and limits of the candidate

- A host without `max_inflight_nodes` keeps no root admission (`None`). Binding a default would
  change its behaviour.
- `max_inflight_nodes` is the GraphExecutor node limit reused as root slot limit. A dedicated
  profile field (slots, queue length, tenant share, wait timeout) needs a change of
  `OrchestrationProfile`, outside this write set.
- Direct construction of `LocalExecutionCapacityAdmission` without bounds still has an unbounded
  line, as before.
- A nested root started from a *child asyncio task* of a holder is not detected; in WAIT mode it
  ends by the wait timeout, in REJECT mode it is refused.
- The permit is assumed to be released by work other than the task blocked on the next admission.
- Fan-out: nested width can be smaller than the free capacity (static split). The limit is per
  fan-out tree; independent top-level calls each have their own.
- Refusals and queueing emit a counter only, no `RuntimeEvent`; `GRAPH_BACKPRESSURE` stays a
  GraphExecutor event.

## 5. Open, to be built under DEC-07 option B

DEC-07 (2027-01-02): several processes on one Windows host over native PostgreSQL, no broker
(`../w7/II-W7-07_DEC-07_DOSSIER.md`).

Distributed admission (II-OPR-04.02), cross-process fairness and queue bounds (04.08, 04.09), mixed-consumer
load across processes. The topology with independent workers (04.01) is described in section 9.

## 6. Open also without DEC-07

Workload-aware allocation (04.03), controlled degradation (04.11), latency percentiles and
attribution (03.06, 03.09, 05.06), resource saturation (03.14), telemetry overhead (05.11), load
profiles LOAD to MIXED-TENANT (04.14). No throughput or latency was measured; all stay
`unavailable`.

## 7. Phase B

- Run `tests/unit/runtime/capacity/test_iis_w8_01_capacity.py`,
  `tests/unit/runtime/execution/test_concurrent_execution_work.py`,
  `test_enterprise_scale_resilience_w1_a_root_capacity_admission.py`,
  `tests/unit/runtime/architecture/test_ee_b1_2_capacity_*.py`, council deliberation tests.
- The admission and fan-out files carry Enterprise Scale / Execution Engine labels (W1-A, EE-B1.2,
  DS-COUNCIL-01); the change is additive, the owner should confirm it.
- No pytest was run. The author executed the new test functions once through a small script to
  catch errors; that is not test evidence.

## 8. Queue wait and degradation report (IMPLEMENTED, not qualified)

Since this note was written the host composes root admission
(`harness_host_runtime.py`, `max_waiting_root_executions`); section 1 describes the older base.

- `LocalExecutionCapacityAdmission.snapshot()` reports active, waiting, admitted, queued, refused and
  timed-out counts and nearest-rank p50/p95/max queue wait of the last 256 queued admissions. It is
  counted whether or not `on_backpressure` is passed; nothing measured reads as `None`.
- Process-local root admission only. It is not execution latency, resource saturation or a load profile.
- Not connected by a host: `on_backpressure` and `make_process_local_admission_depth_provider` are not
  passed to the capacity collector. `wire_application_scaling` reads broker depth for the provider name
  `celery` only, so another provider reads as depth 0.
- Controlled degradation (04.11) and workload-aware allocation (04.03) need a product decision.


Tenant rule: root slots are never partitioned or reserved per tenant (`ADR_ENTERPRISE_DEPENDENCY_CONCURRENCY_ADMISSION.md`); the tenant only bounds its share of the waiting queue and takes its turn when a slot is freed (IIS-W8-01, no starvation).

Host wiring (IMPLEMENTED, not qualified): `build_harness_host_runtime` with configured root admission exposes `execution_capacity_admission` and `capacity_scaling`, whose collector receives queued and refused admissions and reads the depth of this process's queue. The harness starts no capacity scheduler.

## 9. Several processes on one host (IMPLEMENTED, not qualified)

DEC-07 option B: real worker processes over one throwaway native PostgreSQL 17 on 127.0.0.1
(`testing_support/native_postgresql_cluster.py`), tests in `tests/integration/distributed/`
(`integration`, `network`). Local runs are diagnostics, not qualification. No claim about several hosts.

`test_iis_w8_01_multiprocess_topology.py`: two `DocumentStoreTaskWorker` processes, one PostgreSQL queue, one
idempotency ledger file. Each task runs exactly once, two processes hold work at once; a one-process run is
refused as distributed proof.

What is not held:

- Root admission and its waiting bound are per process; `DocumentStoreTaskWorker` itself consults neither (the
  test handler does). There is no cross-process bound.
- The pending index is ordered by `tenant_id:task_id` (`document_store_task_queue.py:100`): a tenant sorting
  first is served first while its flood lasts. The other tenant finishes, later. No fairness claim.
- Rows are claimed only when the queue has an idempotency store. Without it, a starting worker's recovery sweep
  treats a live peer's RUNNING rows as interrupted (`colocated_worker.py:157`).
