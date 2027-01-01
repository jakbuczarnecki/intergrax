# ECS-S5-34: diagnosis of memory and handle growth in the one-hour WL-7 soak

This record is a diagnosis only. It sets no qualification status, no finding disposition and no `PASS`. No product code and no test was changed.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-WL7G. Subject run: `PHYSICAL_DOCKER_RUN_20270101_WL7.md` (process tree RSS about 579 MiB above the first sample, harness process handles about 2027 above).

## Result

| # | Cause | Where | Product or harness | Confirmed by |
|---|---|---|---|---|
| C1 | Every tool call can leave one finished acquire future in a dictionary that is never cleared. It keeps the future, permit, task, coroutine, context and two lock handles | `intergrax/runtime/resilience/dependency_attempt_execution_boundary.py:368-369` | **Product: leak** | Reproduced by the boundary alone; disappears with a probe-only patch |
| C2 | The governance audit sink appends every event to a list without limit | `intergrax/runtime/agent_governance/audit.py:18-29`; product default at `intergrax/runtime/wiring/agent_runtime_governance_factory.py:45` | **Product default: unbounded growth** (measured through the harness's own sink of the same class) | Audit event objects disappear when `record` stores nothing |
| C3 | The Celery worker of WL-6 keeps all causal evidence in memory | `testing_support/dist_scale_x_p3_wl6_celery_app.py:109`; class `intergrax/runtime/observability/memory_causal_evidence_persistence.py:51` (documented for tests and local lab) | Harness choice | Object growth disappears when `append` stores nothing |
| C4 | Process start-up: the four idle workers were still importing when the soak took its first sample | `tests/qualification/dist_scale_x/wl_07_soak_mixed_load.py:213-214` (4 s sleep) | Harness measurement effect | Idle workers alone, no load |

## Method

`.tmp/session/wl7g/probe.py` drove one workload at a time through the soak's own backend functions against the running PostgreSQL and RabbitMQ containers, with 2 driver threads, and sampled after a warm-up. WL-1 and WL-3 ran with one queue worker process, WL-6 with one Celery worker process. The WL-7 test and its main loop were not run. Controls are monkeypatches inside the probe only. "After gc" means after a full `gc.collect()`.

## Start-up (C4)

The soak's own worker launch specifications, idle, no load. Process tree RSS:

| Age of workers | Tree RSS |
|---|---|
| 0.5 s | 306 MiB |
| 4.1 s | 551 MiB |
| 10.2 s | 905 MiB |
| 30 to 60 s | 912 MiB |

About 361 MiB appears after the 4 s point without any work. The soak sleeps 4 s, then builds its clients and takes the first sample. The exact age of the workers at that sample is not recorded, so 361 MiB is an upper estimate of the start-up part of the 579 MiB.

## Growth per slot

Working set after gc, per slot, after warm-up. "Objects" lists what grows in the Python heap.

| Workload, process | Slots measured | RSS per slot | Handles per slot | Objects that grow | Soak slots | Extrapolated |
|---|---|---|---|---|---|---|
| WL-1 harness | 936 | 2.0 KiB | 0 | none | 12171 | 23 MiB |
| WL-1 queue worker | 936 | 7.1 KiB | 0 | none (1.7 allocator blocks per slot) | 12171 | 84 MiB, see below |
| WL-1 queue worker, longer run | 2000 | 6.9 KiB | 0 | none (0.8 allocator blocks per slot) | 12171 | 82 MiB |
| WL-1 harness, longer run | 2000 | 1.3 KiB | 0 | none | 12171 | 15 MiB |
| WL-3 harness | 2000 | 0.7 KiB | 0 | none | 6085 | 4 MiB |
| WL-3 queue worker | 2000 | 1.1 KiB | 0 | none | 6085 | 6 MiB |
| WL-4 harness | 465 | 6.8 KiB | 0.28 to 0.36 | audit events (2 per slot), stale acquire state | 4564 | 30 MiB; 1300 to 1650 handles |
| WL-4 harness, C1 and C2 patched out | 744 | 7.9 KiB | 0 | none | | |
| WL-5 harness | 900 | 1.3 KiB | 0 | none | 3042 | 4 MiB |
| WL-6 harness | 1500 | 0 | 0 | none | 4564 | 0 |
| WL-6 Celery worker | 1500 | 6.9 KiB | 0 | causal evidence and its index | 4564 | 31 MiB |
| WL-6 Celery worker, C3 patched out | 1650 | 2.1 KiB | 0 | none | | |

The extrapolations assume a constant rate and use short probes at other throughput than the soak. They are estimates, not a measurement of the soak.

The patched WL-4 row does not show a lower RSS per slot than the unpatched one, although the object and handle growth is gone. At these sizes the working set is dominated by allocator behaviour, so the RSS cost of C1 and C2 is not separated by this measurement. Their object and handle growth is.

## C1: stale acquire futures (product leak)

`_acquire_registered` starts the acquire coroutine with `run_coroutine_threadsafe` (line 363) and only then stores the future in `_in_flight_acquire_futures` (lines 368-369). The coroutine's `finally` removes the entry on the admission loop thread (line 360, `_unregister_in_flight_acquire`). When the coroutine finishes first, the caller thread stores the entry after its removal. The done callback only removes entries that did not start physically, so nothing removes it later.

The boundary alone, `acquire` then `complete_direct` in one thread:

| Calls | Stale entries | Process handles | With the probe patch: stale entries / handles |
|---|---|---|---|
| 500 | 205 | 510 | 0 / 305 |
| 3000 | 1223 | 1534 | 0 / 305 |
| 5500 | 2195 | 2512 | 0 / 305 |
| 8000 | 3244 | 3567 | 0 / 305 |
| 10500 | 4208 | 4535 | 0 / 305 |

Growth is linear and does not level off: about 0.4 stale entries and 0.4 handles per call, about 1.5 KiB working set per stale entry. The share depends on thread timing; under the WL-4 probe it was lower (0.28 to 0.36 handles per slot).

Real deployment effect: any long-lived host that executes tools through `RuntimeToolInvoker` (acquire at `intergrax/runtime/nexus/tools/invoker.py:2448`) with this boundary grows with the number of tool calls until the invoker is discarded. The retained context includes the execution identity and budget state of the finished call.

Smallest repair: in `_acquire_registered`, store into `_in_flight_acquire_futures` only while `in_flight_seq` is still in `_in_flight_acquire_handoffs`, checked under the same `_registry_lock`.

Test that is red first: in the unit tests of the boundary, make 500 `acquire` plus `complete_direct` calls and assert `len(boundary._in_flight_acquire_futures) == 0`. A deterministic variant replaces `asyncio.run_coroutine_threadsafe` with a wrapper that waits for the future to finish before returning it, so one call is enough.

## C2: unbounded audit sink (product default)

`InMemoryGovernanceAuditSink` is described as test-friendly, yet `build_agent_runtime_governance_boundary`, described as the boundary for production tool invocations, creates one unconditionally. Production application wiring calls that factory (`intergrax/applications/_shared/agent_runtime_governance_wiring.py:127`, `declarative_tool_wiring.py:134`, `uca6c_codecraft_qualified_execution_composition.py:164`). The WL-4 harness host builds the same class itself (2 events per slot, 930 events over 465 slots). The factory path was found by reading the code, not measured.

Real deployment effect: memory grows with every governed tool call for the life of the process, and the audit trail is lost at restart. `intergrax/runtime/agent_governance/audit_read.py:52` also scans the whole list on each read.

Smallest repair: let the factory take the audit sink as an argument, so production hosts inject a durable one, and give the in-memory default a fixed capacity. Which events may be dropped, and whether a default may exist in production, is an audit retention decision and should be taken before the repair.

Test that is red first: build the boundary through the factory with an injected sink and assert it receives the event (red now: no such parameter); for the default, record more than the capacity and assert `len(sink.events)` stays at the capacity.

## C3: causal evidence in the WL-6 worker (harness)

The Celery application takes `causal_evidence_persistence` as a required argument with no default, and the soak's application passes the in-memory class. Per WL-6 slot one evidence record with its index entry and references stays. With a durable persistence this growth does not occur in the process. No product change is proposed. For a later soak, the harness could use the durable persistence, so that this growth does not hide other growth.

## Handles of the harness process (about 2027)

- C1 accounts for about 1300 to 1650 of them at the WL-4 rates measured above.
- The rest is consistent with garbage not yet collected at the moment of a sample. In the WL-4 probes, with or without the patches, several hundred handles (semaphores of uncollected objects and open database files) exist before a full collection and are released by it. In the patched run: 1078 before, 306 after. This part goes up and down and does not accumulate. The split between the two parts at the soak's last sample cannot be reconstructed.

## Tree RSS (about 579 MiB): accounting

| Part | Size | Confidence |
|---|---|---|
| Worker start-up after the first sample | up to about 361 MiB | measured, upper estimate |
| Growth with load, sum of the extrapolations above | about 180 MiB | estimate; includes C1, C2, C3 |
| Objects waiting for garbage collection at a sample | about 10 to 20 MiB per affected process, not cumulative | measured in WL-4 and WL-6 |
| Unexplained | not separable | see below |

The parts add up to about the observed figure, but they come from separate short probes and the soak's raw samples were not retained. This is no proof that nothing else grows.

## Unexplained

- WL-1 queue worker, the largest open item: working set and private memory grow about 6.9 KiB per executed slot and do not level off over 2000 slots (182 to 196 MiB in about 8 minutes), while no Python object count, thread count or handle grows. At the soak's slot count this would be about 82 MiB. It follows work and not elapsed time: idle queue workers stayed at the same size (1 MiB resolution) from 20 s to 125 s of age. Nothing here separates a native leak (database driver, thread start and stop of the per-task lease heartbeat) from allocator fragmentation, so no product cause and no repair is claimed. Effect for a deployment, if the rate holds: about 7 MiB per 1000 executed tasks per worker. A follow-up would run one queue worker for an hour or more under steady load, once as it is and once with the lease heartbeat patched out.
- The 2 to 8 KiB per slot of working set that remains in patched or object-flat processes is attributed to allocator and native library behaviour by exclusion only.
- How much of the 579 MiB is start-up in the actual run.

## Observation outside the growth question

`intergrax/integrations/providers/document_store/postgresql/client.py:139-180` loads and parses a whole partition for each `query`. It retains nothing, but memory and time per query grow with the size of a partition.

## Limits

No WL-7 run. Probes were seconds to minutes long, on a shared host, at a few to about 60 slots per second. Docker containers were used as they were. The probes left their own schemas and one queue in the test PostgreSQL and RabbitMQ.
