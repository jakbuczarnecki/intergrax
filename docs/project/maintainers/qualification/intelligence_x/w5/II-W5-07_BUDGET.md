# IIS-W5-07 - Aggregate cost and execution budget

State: candidate prepared in phase A. Tests are written, not run. Nothing here is a qualification result.
Base: `6583821a167ba2676407e591fc652a54ecc5b219`. Lines of unchanged files are at the base; changed files are cited by symbol.
`B` = `intergrax/runtime/execution/budget`.

## 1. Already enforced at the base

| Obligation | Code | Wired | Proven in phase A |
| --- | --- | --- | --- |
| Reservation before child execution | `intergrax/runtime/execution/child.py:187` | child runner | not run |
| No race overcommit, hierarchy, double release refused | `B/ledger.py` `InMemoryExecutionBudgetLedger` | runtime root and child | not run |
| Token, call, tool, replan, wall-time dimensions | `B/ledger.py`, `B/consumption.py` | yes | not run |
| Restart, attempt fencing, counters kept on redelivery | `B/persistence.py` `DurableExecutionBudgetLedger` | when `run_budget_persistence` is composed | not run |
| Search-wide executions, tokens, money, deadline with CAS | `B/aggregate_accounting.py` (W8-02) | Adaptive Harness owner; unchanged | not run |
| Bounded provider timeout from a deadline projection | `intergrax/llm_adapters/base/base_llm_adapter.py:435`, `:487` | only when a projection is bound | unknown |

## 2. Added in `B`

| Gap | Change |
| --- | --- |
| No cost dimension in the ledger | `B/cost_dimension.py` `CostAccount`, owned by the one ledger, same lock, same snapshot; integer millionths of the price table currency |
| Price | `ledger.price_call` over `price_usages`; unknown is `None`, never 0; under a limit it is refused and blocks later admissions |
| Cost reservation per child | `ChildBudgetAllocationDecision.cost_reservation_micros`; backed by the nearest cost-reserving ancestor or the root; released once |
| Overrun | actual spend is recorded, visible to siblings at once, then refused |
| Pre-call cost reservation | `B/call_bound.py` `_admit_call_cost`: worst case reserved before dispatch, only under an active `CallTokenBound` |
| Late work | `ledger.close_execution` refuses new grants and work-start counters; `B/consumption.py` `_assert_new_work_admissible` refuses after the deadline |
| Restart | snapshot gains `cost` and `closed`; a snapshot without them decodes as no cost limit |

Interpretation to confirm: tokens, wall time and cost of a call already dispatched are still recorded after
close or deadline (conservation). After release, every charge is refused.

"Attempts" are the existing `llm_calls`, `tool_calls`, `planner_iterations`, `replans` counters. No new dimension.

## 3. Call sites to wire (not edited)

| Owner | Place | Exact change | Until then |
| --- | --- | --- | --- |
| contracts | `intergrax/contracts/run_budget.py:20` `RunBudget` | optional `max_cost_micros`; map it in `B/policy.py`, `B/models.py` reservation parsing | cost limit and child cost reservation are set only through ledger or factory arguments |
| IIS-W5-06 | `intergrax/llm_adapters/base/usage_log.py:104` | pass `provider=call.provider, model_id=call.model` to `consume_llm_token_usage` | route comes from the call bound; without a bound a cost-limited call is refused as unknown price after dispatch |
| IIS-W5-06 | `intergrax/llm_adapters/base/base_llm_adapter.py:188` | a pre-dispatch cost admission also without a token bound | without a bound, concurrent calls can overshoot by the calls in flight |
| composition (W2-02) | `intergrax/runtime/execution/runtime.py:387` and the ledger factory | build the factory with `cost_limit_micros` and `prices=load_price_table(..., expected_digest=...)` | no cost limit on any host: not wired |
| IIS-W2-02 | cancel and deadline handlers in `runtime.py`, `child.py` | call `ledger.close_execution(execution_id)`; root: `ROOT_BUDGET_POOL_PARENT` | `closed` is set by tests only |
| IIS-W2-02 | `intergrax/runtime/execution/runtime.py:468` | when `deadline_resolution` is None and `max_wall_time_seconds` is set, bind a deadline projection (`bind_active_execution_deadline_scope`) | the wall limit does not bound a blocking model call; new work is refused only at the next charge |
| IIS-W2-02 | `intergrax/runtime/execution/child.py:187`-`280` | enter `try` right after the grant; keep the original error if release raises | a failure between grant and `try` leaks the reservation; an unreleased grandchild makes release raise in `finally` |

The deadline needs no adapter change: the timeout slot exists (`_call_timeout_kwargs`, `base_llm_adapter.py:579`).

## 4. Open findings, other owners

- `B/policy.py` `DefaultSharedPoolBudgetPolicy` admits a child with no requested budget to the shared pool without
  a reservation. The specification negative oracle "admission without bounded reservation" is met only for
  explicit requests. Changing the default is a behaviour change: orchestrator decision.
- `intergrax/contracts/execution_budget_ledger_port.py` duplicates the ledger types and port; it has no cost or close
  methods. Unify before a port consumer needs them.
- Worker budgets (`intergrax/autonomous_work/worker_budget_admission.py`) and Capacity envelopes are separate
  owners: they are admission envelopes, not canonical accounting, and are not changed.
- Aggregate accounting keeps its own monetary allowance for search; it is not joined to the per-Run ledger.

## 5. Phase B must run or confirm

- `tests/unit/runtime/execution/budget/test_iis_w5_07_cost_and_closure.py` and the rest of that directory.
- Concurrent ledger traces, failure, cancel, deadline and restart cases on a composed host after section 3.
- Snapshot written by the base code restored by this code; rollback to base code drops `cost` and `closed`.
- Negative oracles: double release, race overcommit, counter reset on delegation, late work after cancel.
- Price table digest pinned by the composition that sets a cost limit.
