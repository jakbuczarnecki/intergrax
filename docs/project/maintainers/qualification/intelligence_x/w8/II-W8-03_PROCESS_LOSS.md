Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# IIS-W8-03 Recovery after process loss (phase A candidate)

Base `8623c90d31`. Tests are written and not run. DEC-07 (distributed topology) is an open Operator decision; this note claims nothing about several processes or hosts. `R/` = `intergrax/runtime/long_running/`.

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

`R/resume_planner.py` `load_resume_checkpoint`: a missing checkpoint (`resume_checkpoint_missing`) or an unreadable row (`resume_checkpoint_unreadable`) raises `CheckpointResumeValidationError`; the latest checkpoint is always returned with the named one, so the stale check is not skipped by omission. **Not wired: no caller uses it yet.**

## Gaps and lines needed in files outside this task

| Gap | Lines | Needed change |
|---|---|---|
| Resume with a token whose checkpoint is missing returns `None`; the restore is skipped instead of refused | `R/coordinator.py:176-182` (IIS-W2-06) | When a token is present and `get_by_token` returns `None`, raise the typed refusal (`load_resume_checkpoint`) |
| Unreadable row surfaces as a raw decode error; the scheduler leaves the claim to the lease and can repeat it each lease period (never success) | `R/scheduler.py:343` `_eligible_target`; `intergrax/applications/_shared/task_control.py:517,760` | Load through `load_resume_checkpoint`, end that claim with the typed reason |
| An expired scheduler ledger action becomes UNCERTAIN and is never takeable or reconciled (schedule rows are reconciled, actions are not) | `R/store.py:823`, `R/persistence_contract.py`, `R/scheduler.py` human timeout | Add ledger actions to the uncertain source with the same fail-closed evidence; until then the rule is: never takeable |
| Second schedule row for one token is SKIPPED; the first result is not returned at scheduler level | `R/scheduler.py` `_process_claimed_schedule` | Decide whether the scheduler must hand back a result |
| Started marker without a terminal record stays UNCERTAIN until an operator acts | `R/uncertain_reconciler.py` `_classify` | None; intended safe stop |
| Idempotency ledger has SQLite, in-memory and Redis (`intergrax/distributed/providers/redis_idempotency_store.py:55`) implementations, no PostgreSQL one; the W7 wording "SQLite and in memory only" is too narrow | | Depends on DEC-07 |

No lines are needed in `goal_checkpoint.py` or `runtime/execution/retry/**`.

## Phase B

- Run `tests/unit/runtime/long_running/test_iis_w8_03_process_loss.py`.
- Call `claim_schedules_and_die` and `claim_effect_and_die` from separate real processes that exit hard, on the approved topology; replace `expire_leases` with a short lease if time must really elapse.
- Kill between effect and settlement against a local fake sink and count effects.
- Measure recovery latency (II-OPR-03.15); not measured now.
- Host loss, clock skew, failover and real external uncertainty stay unproven on one host.
