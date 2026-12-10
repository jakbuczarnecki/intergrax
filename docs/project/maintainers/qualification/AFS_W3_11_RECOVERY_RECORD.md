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
- Residual closed by the started-marker section below (this PR, branch `afs-w3-11-started-fence`); the former "no shipped host composition passes an `attempt_counter`" state no longer holds.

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
| PDC-D7-R015 attempt authority | none | Closed by the started-marker section below; the register status move stays Operator-reserved. |
| Behavioural red for drain negatives of AFS-W3-04 | none | Tests were green from the start there; non-vacuity by mutation is recorded in the AFS-W3-04 record. |

## PDC-D7-R015 attempt authority investigation (design 1 chosen, delivered in the started-marker section)

Investigated whether a durable record already counts execution attempts per scheduled resume (`schedule_id` / `task_id`). None did at the time of the investigation.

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

PDC-D7-R015 was COMPOSED but PARTIAL at the time of this investigation; design 1 (as recommended, with the corrections above) is delivered in the started-marker section below (PR #1514).

## PDC-D7-R015 started marker (attempt authority, design option 1 as corrected by the PR #1512 review)

Design reasoning:

- Marker location: two nullable columns on `scheduled_resumes` (SQLite and PostgreSQL): `started_count` (number of fences whose execution was handed to the host) and `started_fence` (latest such fence). New rows are inserted with `started_count = 0` ("tracked, nothing started"); `started_count IS NULL` is the explicit sentinel "row predates the marker".
- Not written in the claim CAS. `claim_due` is the only PENDING to RUNNING write, but eligibility checks, successor materialization, the ledger claim and the notification all run after it; a marker set at claim would exist for rows that never executed. The marker is a second fenced conditional write, `mark_execution_started(claim)`: `UPDATE ... SET started_fence = :fence, started_count = started_count + 1 WHERE schedule_id AND status = RUNNING AND owner_id AND fence = :fence AND (started_fence IS NULL OR started_fence < :fence)`. It runs in `LongRunningScheduler._process_claimed_schedule` after the eligibility checks and successor materialization and before the one-shot ledger claim (see the ledger interaction below), hence before the host hand-off. A lost fence, a second write for one fence or a failing write raises and the scheduler does not execute (the row then ends UNCERTAIN by lease expiry with count 0 and no terminal record, which is the provable not-started case; if the failed write had in fact committed, count 1 without terminal stays UNPROVEN).
- Atomicity argument: marker and hand-off cannot be one transaction (the host call is external). Order is marker first, then execute. Crash before the marker: count 0, nothing executed, provable. Crash after the marker, before or during execution: count 1, no terminal record gives UNPROVEN (an operator decides, never redriven); a terminal record gives EXECUTION_PROVEN. The only failure direction is toward UNPROVEN, never toward a second execution.
- Fence: `fence` increments only in `claim_due`; `release_claim` keeps it. The marker is keyed on the fence of the claim that wrote it.
- Legacy rows: `started_count` is incremented in SQL (`NULL + 1` is `NULL`), so a pre-marker row stays unknown after later claims while `started_fence` is still recorded. Unknown reads as `None` and never as 0; `None` attempts classify UNPROVEN. SQLite adds the columns with `ALTER TABLE ... ADD COLUMN` guarded by `PRAGMA table_info`; PostgreSQL with `ADD COLUMN IF NOT EXISTS` inside the existing advisory-locked schema init. Both are additive and nullable.
- Port: the evidence is read for the specific schedule row (a task may own several recurrence rows). New `ScheduleAttemptEvidence.attempts_observed_for_schedule(entry)`; `UncertainReconciler` uses it when the evidence provides it and the old `(tenant_id, task_id)` port otherwise. `wiring.py` `started_marker_attempt_counter(store)` is composed by default in `wire_long_running_scheduler_with_host_execution` (so `wire_harness_host_long_running_scheduler` and every application factory get it) when no explicit `attempt_counter` is given and the store is a `StartedMarkerSource`.
- Ledger interaction (review finding on PR #1514): a non-recurring resume claims `scheduled_resume:{tenant}:{task}:{token}` on the scheduler ledger (`claim_action`) before it executes, and `claim_action` returns `None` for an action that is STARTED (live or expired) or UNCERTAIN. With the marker written after the ledger claim, a crash between the two left the row UNCERTAIN with count 0, which the reconciler proves NOT_STARTED and returns to PENDING; the redriven claim then met its own orphaned ledger action, took `skip_claim`, and the resume was lost silently. Fix chosen: write the marker before the ledger claim. The ledger carries no schedule row or fence identity (its owner is the scheduler instance), so a fenced "reclaim my own action" would need a new ledger schema and is not attempted. Consequence: every crash after the marker (ledger claim, notification, hand-off, execution) leaves count 1; with no terminal record that is UNPROVEN and an operator decides, exactly as the ledger already treats its own interrupted action as UNCERTAIN. Only a crash before the marker (nothing durable beyond the schedule claim) is redriven, and then exactly once. The marker therefore means "committed to run", not "host call entered"; a row that ends SKIPPED by the ledger carries a marker, which is harmless because SKIPPED is terminal. Tests (through the scheduler): `test_crash_before_the_marker_is_redriven_exactly_once` (one execution, final `completed`) and `test_crash_after_the_ledger_claim_is_never_redriven_into_a_silent_skip` (stays `uncertain`, no execution, never `skipped`); with the marker moved back after the ledger claim both fail (2 failed, 12 passed), the second reproducing "skipped: resume token already resumed or owned".
- Rolling upgrade (residual): a scheduler of the previous version claims rows without writing the marker. Rows created by it after the migration have `started_count` NULL (its INSERT omits the column), so they read unknown and stay UNPROVEN. A row created by a new-version writer and claimed by an old-version scheduler reads count 0 although it executed; for non-recurring rows the ledger skip still protects against a second execution, for recurring rows (no ledger) it does not. Mixed-version schedulers over one store are unsupported for recurring schedules until every scheduler runs the marker version; this is a documented residual, not a guard.
- Reading rule (`attempts_from_started_marker`): no marker or incoherent marker gives `None`; count 0 gives 0; otherwise the count of started fences, so more than one start remains detectable and `DoubleExecutionCheck.VIOLATED` stays reachable; a start at an earlier fence keeps the count above zero, so such a row is never proven not started.
- Stores: the shipped schedule stores are SQLite and PostgreSQL; no in-memory schedule store exists in `intergrax/` (test fakes implement neither `UncertainScheduleSource` nor the marker and read as no evidence).

Evidence:

- New `tests/unit/runtime/long_running/test_rw_recovery_started_marker.py` (12 tests, 1 PostgreSQL test skipped without a server), through `wire_long_running_scheduler_with_host_execution` with the default counter: marker plus terminal gives `completed`; claimed row without marker and no terminal gives `pending` once; marker without terminal stays `uncertain`; legacy NULL row stays `uncertain` (with and without a terminal record); pre-marker SQLite database migrates additively and reads unknown; marker read failure stays `uncertain`; two started fences give `VIOLATED` and stay `uncertain`; marker written durably before the host hand-off and not at scheduling or claim; failed marker write means no execution; fenced and once-per-fence write.
- RED with the wiring default reverted (`attempt_counter is None and ...` replaced by `False and ...`): 3 failed, 9 passed, 1 skipped; GREEN restored. `test_wiring_without_attempt_evidence_fails_closed` now nulls `started_count` first (a legacy row), because with the marker in place a freshly claimed row is no longer attempt-blind.
- Targeted GREEN, run once: the marker file, `test_rw_recovery_uncertain_wiring.py`, `test_rw_recovery_uncertain_reconciler.py`, `test_ec_e2_scheduler_residuals.py`, `tests/qualification/sched_01/test_sched_01_gates.py`, `test_postgresql_task_checkpoint_store.py`, `test_postgresql_task_checkpoint_store_contract.py`: 57 passed, 10 skipped.
- PostgreSQL: no server is available locally; the PostgreSQL marker test and the existing PostgreSQL store tests are skipped by their `pg_port_open` guards, so the PostgreSQL SQL is unexecuted here (it mirrors the SQLite statements).

Status: PDC-D7-R015 closed by evidence for SQLite, subject to the rolling-upgrade residual above; the PostgreSQL path is covered by a skipped test only (residual: run it in CI or a PostgreSQL environment). The register status move is Operator-reserved.
