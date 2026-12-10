# AFS-W3-11 recovery record (RW-RECOVERY, T-IGX-051-E)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-11).
Branch `afs-w3-11-recovery`, based on `origin/development` `cb8551a9ff36f2c1a5eec1f2f089c0b00e5435a3`.
Findings source: `PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md` (rows EX-L-03, EX-L-06, EX-D1-07, EX-D4-01, EX-D7-01, PDC-D7-R015, EX-L-10 G-20 component).

## Result of step 1

All findings except the composition of PDC-D7-R015 were already fixed on `development` by the T-IGX-051-E commits; the open rows in the
residual register predate them. The PR review found that the withdrawn claim "PDC-D7-R015 already fixed" was wrong: `UncertainReconciler`
existed and was tested in isolation, but `wiring.py` built `LongRunningScheduler` without `uncertain_reconciler` (default `None`), so
`_reconcile_uncertain_schedules` never reconciled anything in production, and nothing in `intergrax/` implemented `UncertainExecutionEvidence`.
This item therefore carries one product change (below) next to the evidence rows.

Method: scratch worktree under `.tmp/w311/prefix` (removed afterwards), detached at the parent of each fix commit, the test file taken from the
fix commit itself (`git show <fix>:<file>`; the head version of the queue test needs newer symbols and cannot be collected at the prefix),
run with `PYTHONPATH` set to that tree, interpreter `.venv/Scripts/python.exe -m pytest`, import path confirmed to be the prefix tree.
Raw outputs: `.tmp/w311/red_*.txt` (not committed).

## RED/GREEN per finding

| Finding | Fix commit (prefix) | Test file | RED at prefix: exit, counts | GREEN at head: exit, counts |
|---|---|---|---|---|
| EX-L-03 CAS (`recover_interrupted_running` compare-and-set; losing writer: recovery, must not overwrite the terminal row) | `3225fdb64` (prefix `238618534`) | `tests/unit/queueing/test_rw_recovery_no_double_execution.py::test_rw_rec_02_recovery_is_compare_and_set` | exit 1, 2 failed (rec_01 and rec_02; rec_02: recovery overwrote the terminal row) | exit 0, 3 passed |
| EX-L-06 / PDC-D7-R014 (second consumer after `stop()`) | `3225fdb64` | same file, `test_rw_rec_01_stop_then_start_never_two_consumers`, `test_rw_rec_01b_...` | same run as above (rec_01 failed) | exit 0, 3 passed |
| EX-D7-01 (drain: product controller and `wait_for_idle`) and EX-D4-01 (runner seam) | `44bccb21c` (`3225fdb64`) | `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py` | exit 1, 2 failed (`ModuleNotFoundError: intergrax.background_tasks.active_work`) | exit 0, 2 passed |
| EX-D7-01 / EX-D4-01 drain negatives over the real controller (AFS-W3-04, merged #1494) | `cb8551a9f` | `tests/unit/hosting/shutdown/test_drain_negative_real_controller.py` | red by mutation recorded in `AFS_W3_04_STRICT_WIRING_RECORD.md` (4 mutations, each failing) | exit 0, 4 passed |
| PDC-D7-R015 (UNCERTAIN reconciler, double-execution check), unit level only | `7c72873bb` (`6d6160657`) | `tests/unit/runtime/long_running/test_rw_recovery_uncertain_reconciler.py` (rec_06, 06b, 06c) | exit 1, 5 failed, 1 passed (`ModuleNotFoundError: ...uncertain_reconciler`, `TypeError: max_claim_release_attempts`) | exit 0, 11 passed |
| G-20 (permanently failing claim release capped) | `7c72873bb` | same file, `test_rw_rec_07_permanent_failure_release_is_capped[materialization|eligibility]` | included in the 5 failed above | included in the 11 passed |
| EX-D1-07 / G-08 (durable projection CAS compares lifecycle fields and full bindings) | `7ff094a24` (`b5724c3c2`; same change replayed as `171e7110d`) | `tests/unit/applications/test_rw_recovery_durable_cas_projection.py` | exit 1, 1 failed, 1 passed (`DID NOT RAISE RegistryProjectionError`; the control leg `rec_05c` passes) | exit 0, 2 passed |

| PDC-D7-R015 composition in production wiring (this PR) | this PR; prefix = the same tree with `uncertain_reconciler=None` in `wiring.py` | `tests/unit/runtime/long_running/test_rw_recovery_uncertain_wiring.py` (6 tests through `wire_long_running_scheduler_with_host_execution`) | exit 1, 2 failed, 2 passed, measured with the first four tests (terminal-proven row stays `uncertain`; not-started-proven row stays `uncertain`; the fail-closed tests pass vacuously, which is why the error paths have their own mutation below) | exit 0, 6 passed |

Combined GREEN command at head of the first pass (before the composition change), run once (exit 0, 22 passed in 6.76 s):

`uv run pytest tests/unit/queueing/test_rw_recovery_no_double_execution.py tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py tests/unit/hosting/shutdown/test_drain_negative_real_controller.py tests/unit/runtime/long_running/test_rw_recovery_uncertain_reconciler.py tests/unit/applications/test_rw_recovery_durable_cas_projection.py -q --no-header -rf`

Per-file counts (3 + 2 + 4 + 11 + 2 = 22) were confirmed with one run per file, all exit 0.

Final GREEN run after the composition change and the error-path tests, once (exit 0, 56 passed, 1 skipped): the six files above (with the new wiring test file) plus `tests/unit/runtime/long_running/test_ec_e2_scheduler_residuals.py` and `tests/qualification/sched_01/test_sched_01_gates.py` (existing dependents of `wiring.py` and the scheduler). The wiring file alone: 6 tests.

## PDC-D7-R015 composition (product change)

- `intergrax/runtime/long_running/uncertain_reconciler.py`: new `ExecutionTerminalEvidence` (implements `UncertainExecutionEvidence`). `terminal_record_present`
  reads `ExecutionTerminalService.get_terminal_record`; a failing read gives `None`, never `False`. `attempts_observed` returns `None` unless an
  `attempt_counter` is supplied, because no attempt authority exists in `intergrax/`. With `None` attempts the classifier returns `UNPROVEN`, so the
  default is fail closed: the row stays UNCERTAIN and is never redriven.
- `intergrax/runtime/long_running/wiring.py`: `wire_long_running_scheduler_with_host_execution` composes `UncertainReconciler` when `execution_terminal` is
  given and the checkpoint store is an `UncertainScheduleSource` (SQLite and PostgreSQL stores are). New optional `attempt_counter` parameter.
- Tests (6, through `wiring.py`): terminal-present and 1 attempt gives `completed`; no terminal and 0 attempts gives `pending` (one redrive, not executed by the
  reconcile phase); terminal present but no attempt evidence stays `uncertain`; 2 observed attempts stays `uncertain` (double execution never resolved). In
  all four the mocked host execution receives no call. Two error-path tests use the real class: a raising terminal read with an attempt counter returning 0 stays
  `uncertain` (never `not_started_proven`), and a raising attempt counter stays `uncertain`. Non-vacuity: a temporary mutation of the terminal-read failure branch
  (`return None` changed to `return False`) makes the first of these fail (exit 1, 1 failed, 5 passed; the row was resolved `not_started_proven`); reverted. Ticks run with `now` before the schedule is due, so only the reconcile phase can act.
- Residual: no shipped host composition passes an `attempt_counter`, so in production the reconciler currently records `UNPROVEN` for every UNCERTAIN row (fail closed,
  operator decides). Providing a real attempt authority needs a design decision (which store counts attempts); owner D7 owner. PDC-D7-R015 is therefore
  COMPOSED but PARTIAL: reconciler live and fail closed, proof-capable only when an attempt counter is wired.

## CAS conflict test (EX-L-03)

`test_rw_rec_02_recovery_is_compare_and_set` arms a store that, between the recovery read and the recovery write, lets a concurrent writer
`mark_succeeded` the same task. It asserts: the armed race fired, the task stays `SUCCEEDED` (recovery did not silently overwrite), `recover_interrupted_running()`
returns `[]`, the RUNNING index is empty, and a second recovery is a no-op. Green at head, red at the prefix.

## Residuals (not decided here)

| Residual | Owner | Reason |
|---|---|---|
| EX-L-03 plain `DocumentStore` limit: `recover_interrupted_running` writes with an unconditional `put` (`document_store_task_queue.py:1218-1224`), so the CAS holds only over a store with conditional writes; over a plain `DocumentStore` the module stays single-instance | D7 owner | Documented limit of the module; a conditional-write contract on `DocumentStore` is a design change. |
| EX-L-03 lease precision: row leases already exist when an idempotency store is configured (`document_store_task_queue.py:1300`, `row_claim_is_live`: a live lease is not recovered). Without an idempotency store there is no lease, so a crash and a slow live writer are not told apart (CAS prevents overwriting a settled row, it does not fence a live one) | D7 owner | Making the idempotency store mandatory is a composition decision. |
| EX-D1-07 / G-08 as listed open in `AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md` (row W3-11: "Q-RC-02 EX-D1-07 stays open") | none | Settled by evidence: fix `7ff094a24` makes the durable comparison include `revision_state`, `activated_at` and full bindings; RED at prefix `b5724c3c2` (1 failed: `DID NOT RAISE`), GREEN at head (2 passed, including the different-slug refusal). The prior record's residual is closed by this record; the register row status move stays Operator-reserved. |
| XD-05 (`tests/qualification/pdc_x/xd/test_xd_05_host_background.py`) still drains through the test-side `_WorkerActiveWork` double | W7 independent session | Not re-pointed in this item (existing assertions are not loosened). The product class `BackgroundActiveWorkController` is covered by `test_rw_recovery_drain_wait_for_idle.py` and the AFS-W3-04 drain negatives. |
| EX-D7-01 `PASS_SCOPED` status and the register status moves of all rows above (OPEN to closed) | Operator | Qualification statuses are reserved; this record supplies evidence only, the residual register is not edited. |
| EX-L-10 remainder (release failure of the scheduler store, occurrence overlap, G-27 one-shot on authority outage) | T-AF2-RW-GATES owner | Only the G-20 component belongs to this item. |
| PDC-D7-R015 attempt authority: proof of NOT_STARTED / EXECUTION_PROVEN needs a real attempt counter | D7 owner | No durable attempt authority exists; see the investigation section below. Design decision, not invented here. |
| Behavioural red for drain negatives of AFS-W3-04 | none | Tests were green from the start there; non-vacuity by mutation is recorded in the AFS-W3-04 record. |

## PDC-D7-R015 attempt authority investigation (design decision pending)

Investigated whether a durable record already counts execution attempts per scheduled resume (`schedule_id` / `task_id`). None does, so no `attempt_counter` adapter was written.

| Candidate | Finding | Usable |
|---|---|---|
| Schedule rows (`ScheduledResume`, SQLite/PostgreSQL checkpoint stores) | Fields: `status`, `fence`, `run_at_utc`, `resume_metadata`; no claim or attempt count. `fence` is incremented only by `claim_due` (`release_claim` leaves it unchanged), so it counts claims, not executions, and a claim that executed nothing is indistinguishable from one that did. | No |
| Task queue `attempts` (`document_store_task_queue.py`, `TaskResult.attempts`) | Counts deliveries of a queue task, keyed by queue handle. The scheduler executes through `HostTaskExecutionPort`, not the queue, so a scheduled resume never increments it and no schedule-to-queue-task link exists. | No |
| Attempt lifecycle (`runtime/execution/attempt_lifecycle`) | Keyed by `run_id`; `generation` counts retry transitions of a run. Written by background re-entry admission and the nexus graph runner (which seeds an attempt, `graph_runner.py:324`, where a host path reaches it); the scheduled-resume path does not write it. The record is keyed by `run_id`, not by schedule, so it is unusable as a per-schedule counter. An absent record would not prove "never started", and reading it as 0 would break the fail-closed rule. | No |
| Execution terminal records | Terminal outcome only (already used for `terminal_record_present`). No attempt count; absence is not proof of non-start. | No |
| Scheduler claim-release cap (G-20) | `_release_counts` is process-local memory and counts releases of claims that executed nothing. It does not survive a restart, which is exactly when UNCERTAIN rows arise. | No |

Missing data: a durable, per-occurrence marker written before the resume is handed to host execution ("execution started", keyed by `schedule_id` + `fence`), so a lease-expired RUNNING row can be told apart from one that never started.

Candidate designs:

1. Add an `execution_started_fence` (or `started_at_utc`) column to both schedule stores, written by a second fenced write (`mark_execution_started(claim)`) made immediately before the hand-off to host execution. It cannot ride the `claim_due` CAS: `claim_due` is followed by eligibility checks, successor materialization, the ledger claim and notification (`scheduler.py:230-287`, `515-543`), any of which may end in a release or skip with nothing executed. To keep `DoubleExecutionCheck.VIOLATED` reachable the marker must be a count kept across fences per task (a started-count incremented by that write), not a 0/1 flag.
2. A separate durable "execution start ledger" keyed by `(tenant_id, schedule_id, fence)` over the existing conditional `DocumentStore`, written before `host_execution.execute`.
3. Make the scheduled-resume path record an initial attempt in `AttemptLifecycleService` (needs a `run_id` per resume, available from the checkpoint runtime identity) and read `generation` as the counter.

Recommended: design 1. It is the same row and the same fence that already guards the claim, so the marker and the state cannot disagree, it needs no new store or vendor, and absence of the marker is a true "not started" proof. Design 3 is the second choice (reuses an existing authority) but couples the scheduler to run identity and still needs a write before execution.

Cost: a schema migration on two stores (SQLite and PostgreSQL); a store-protocol extension with the second fenced write and its stale-claim handling; a counter adapter in `wiring.py` and host wiring; RED/GREEN tests through `wire_harness_host_long_running_scheduler`. Further required changes:

- Port mismatch: `attempt_counter` and `UncertainExecutionEvidence.attempts_observed` are keyed by `(tenant_id, task_id)`, but one task can have several schedule rows. The evidence protocol and the reconciler must change to a schedule-level key, or sum counts across the task's rows.
- With a 0/1 marker `DoubleExecutionCheck.VIOLATED` is unreachable, so counts must be kept across fences as described in design 1.
- Migration rule: RUNNING or UNCERTAIN rows that predate the migration have no marker and must read as unknown (`None`, stays UNPROVEN), never as 0 or not started. This needs a representation that tells NULL (unknown) from an explicit zero written at claim time, and tests for pre-migration rows.

Roughly one functional package plus a protocol change; the schema change is the reserved decision.

PDC-D7-R015 stays COMPOSED but PARTIAL until the design is chosen.
