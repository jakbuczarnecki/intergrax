Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# IIS-W8-03 Recovery after process loss (phase A candidate)

Base `8623c90d31`. Tests are written and not run. DEC-07 is decided (2027-01-02, option B: several processes, one Windows host, native PostgreSQL; `../w7/II-W7-07_DEC-07_DOSSIER.md`); section "Several processes" below covers one host; nothing is claimed for several hosts. `R/` = `intergrax/runtime/long_running/`.

## Existing owners (no new store, claim or lease owner)

| Requirement | Code that exists | Wired | Proven here |
|---|---|---|---|
| Stale owner refused, typed | `StaleClaimError` on fenced writes: `R/store.py` schedule and ledger settlement, `runtime/tools/sqlite_idempotency_store.py` | scheduler | no |
| Expired lease is not proof of no effect | `R/store.py:509` `claim_due` and `:823` `claim_action` turn expired claims UNCERTAIN | scheduler | no |
| Uncertain reconciled before any new effect; unknown stops that row | `R/uncertain_reconciler.py` (`_classify`, per-entry isolation) | `R/wiring.py` when a terminal service is given | no |
| Independent work continues | per-claim isolation in `R/scheduler.py` `_process_due_schedules` | yes | no |
| Duplicate delivery returns the first result | idempotency ledger `REPLAY_COMPLETED` (tool effects) | tool execution path | no |
| Completed work, goal and plan revision kept | `R/coordinator.py` restore and goal carry (IIS-W2-05) | yes | no |

`R/scheduler_claim.py` and `R/uncertain_reconciler.py` are unchanged.

## Added

`R/resume_planner.py` `load_resume_checkpoint` returns `(named, latest)`; a missing checkpoint (`resume_checkpoint_missing`) or an unreadable row (`resume_checkpoint_unreadable`) raises `CheckpointResumeValidationError`. Other store errors propagate and stay retryable.

| Wired caller | On refusal |
|---|---|
| `R/scheduler.py` `_eligible_target` / `_process_claimed_schedule` | Row ends SKIPPED (not COMPLETED, not retried), reason logged, a recurrence chain ends, other claims continue |
| `intergrax/applications/_shared/task_control.py`, both governed resume entry points | Refused result; unreadable gives `resume_checkpoint_unreadable`, missing keeps the published `invalid_resume_token` |

## Gaps and lines needed in files outside this task

| Gap | Lines | Needed change |
|---|---|---|
| Resume with a token whose checkpoint is missing returns `None`; the restore is skipped instead of refused | `R/coordinator.py:176-182` (IIS-W2-06) | See below |
| Route has no status for a refusal detail without `blocker_code` other than the listed ones; it reaches `assert result is not None` | `intergrax/applications/_shared/harness_task_routes.py:397-431` | Map `resume_checkpoint_unreadable` and `checkpoint_restore_validation_failed` to 409 |
| Re-read after authorization can still raise a raw decode error | `intergrax/applications/_shared/task_control.py`, `reloaded = ...` in both entry points | Load through the same refusal |
| Expired scheduler ledger actions stay UNCERTAIN: never takeable | `R/store.py:823` | Not done, see below |
| Second schedule row for one token is SKIPPED; the first result is not returned at scheduler level | `R/scheduler.py` `_process_claimed_schedule` | Decide whether the scheduler must hand back a result |
| Started marker without a terminal record stays UNCERTAIN until an operator acts | `R/uncertain_reconciler.py` `_classify` | None; intended safe stop |
| Idempotency ledger has SQLite, in-memory and Redis (`intergrax/distributed/providers/redis_idempotency_store.py:55`) implementations, no PostgreSQL one; the W7 wording "SQLite and in memory only" is too narrow | | Depends on DEC-07 |

`R/coordinator.py:176-182`, replace the `if token:` branch; `checkpoint is None` then only covers a resume without a token:

```python
        if token:
            checkpoint, _ = load_resume_checkpoint(
                store, task_id=task.task_id, tenant_id=task.tenant_id, resume_token=token
            )
        elif _wants_human_resume(task):
            checkpoint = store.get_latest(task.task_id, task.tenant_id)
```

with `from intergrax.runtime.long_running.resume_planner import load_resume_checkpoint`.

Ledger actions are not added to the uncertain source because that needs a schema migration and new port methods:

- `scheduler_ledger` has no started marker, so "not started" can never be proven for an action.
- The `timeout:{checkpoint_id}` key carries no task or tenant, so terminal evidence cannot be read from the row.
- `UncertainScheduleSource` and `SchedulerLedger` have no listing or fenced resolution for actions.

No lines are needed in `goal_checkpoint.py` or `runtime/execution/retry/**`.

## Phase B

- Run `tests/unit/runtime/long_running/test_iis_w8_03_process_loss.py`.
- Call `claim_schedules_and_die` and `claim_effect_and_die` from separate real processes that exit hard, on the approved topology; replace `expire_leases` with a short lease if time must really elapse.
- Kill between effect and settlement against a local fake sink and count effects.
- Measure recovery latency (II-OPR-03.15) as qualification; so far only the diagnostic readings below.
- Host loss, clock skew, failover and real external uncertainty stay unproven on one host.

## Several processes on one host (IMPLEMENTED, not qualified)

DEC-07 option B: real worker processes over one throwaway native PostgreSQL 17 on 127.0.0.1
(`testing_support/native_postgresql_cluster.py`), tests in `tests/integration/distributed/`
(`integration`, `network`). Local runs are diagnostics, not qualification. No claim about several hosts.

`test_iis_w8_03_multiprocess_loss.py`: a worker process is killed hard after claim and between an effect on a
local sink and its settlement; schedule and ledger claims of a dead process are held until the real lease ends.
No effect is repeated; the ledger entry ends UNCERTAIN; a task without declared effects runs again and succeeds,
one with declared effects ends FAILED; independent work continues. Observed kill-to-terminal time on local
runs: 7.9 to 11.1 s with a 4 s lease, 13.7 to 17.0 s with the 10 s lease used now (no threshold).

What is not held:

- A live worker can strand a task. The lease heartbeat starts only with the handler, after the identity and
  reentry writes. If those outlast the lease, the claim is stale, the worker drops the row without a log line
  (`colocated_worker.py:373`) and it stays RUNNING until some worker starts. Shown by
  `test_a_live_worker_that_outlives_its_lease_before_the_handler_strands_the_task` with a delayed first claim.
  With the product lease of 300 s this needs a store stall of that length. One earlier local run, with a 4 s lease
  on every worker and little free memory, timed out in a way that matches this; its cause was not recorded.
  Healthy workers in the tests now keep the product lease. Owner: queueing.
- A RUNNING row is recovered only when a worker starts (`colocated_worker.py:157`). A live worker never takes it
  over; the deployment needs a restart or a new worker. Owner: queueing.
- The row lease is the constant `_CLAIM_LEASE_SECONDS = 300` (`colocated_worker.py:65`), not host-configurable.
  The test child shortens that private constant. Owner: queueing.
