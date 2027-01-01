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
| Available cost of a child | `CostAccount.available`: its own reservation, usable in full; each backing scope and the root count the unspent part of the hold back in, so only money no longer there (ancestor or sibling overrun) narrows it |
| Cost reservation per child | `ChildBudgetAllocationDecision.cost_reservation_micros`; backed by the nearest cost-reserving ancestor or the root; released once |
| Overrun | actual spend is recorded, visible to siblings at once, then refused |
| Pre-call cost reservation | `B/call_bound.py` `_admit_call_cost`, `admit_cost_only_call`: worst case booked before dispatch (`ledger.book_call_cost`, check and booking under the ledger lock) |
| Calls in flight | `B/cost_dimension.py` `CostBooking` on the scope a charge would go to; counted by admissions and new reservations, never persisted; moves to the backing scope if that reservation is released; `settle_call_cost` records and drops it in one step |
| Late work | `ledger.close_execution` refuses new grants and work-start counters; `B/consumption.py` `_assert_new_work_admissible` refuses after the deadline |
| Restart | snapshot gains `cost` and `closed`; a snapshot without them decodes as no cost limit |

Interpretation to confirm: tokens, wall time and cost of a call already dispatched are still recorded after
close or deadline (conservation). After release, every charge is refused.

"Attempts" are the existing `llm_calls`, `tool_calls`, `planner_iterations`, `replans` counters. No new dimension.

## 3. Live wiring (branch `ii-w5-07-wiring`, on `3be7b5f181` plus the `ii-bundle-03` merge)

| Obligation | Code | State |
| --- | --- | --- |
| Cost limit on the Run | `intergrax/contracts/run_budget.py` `RunBudget.max_cost_micros`; `B/ledger.py` ledger constructor and child `reservation_request` | wired; old payloads decode |
| Price source in composition | `B/ledger.py` `composition_price_source`; `B/owner_accounting_factory.py` `load_configured_price_source`; both ledger factories, restore included | wired; loaded only when a limit exists |
| Route on usage | `intergrax/llm_adapters/base/usage_log.py` `end_call` | wired |
| Admission without a token bound | `B/call_bound.py` `admit_cost_only_call`; `intergrax/llm_adapters/base/base_llm_adapter.py` `_with_call_token_bound` | wired; unknown price is refused before dispatch |
| Close on cancel and deadline | `intergrax/runtime/execution/runtime.py` `_execute_closing_ledger` | wired for the root; dispatched usage is still recorded |
| Wall-only deadline projection | `runtime.py` `_wall_time_projection` | wired |

Not wired (outside this write scope):

| Place | Effect |
| --- | --- |
| `intergrax/runtime/execution/child.py` | no `close_execution` for a single cancelled child; the reservation leak is IIS-W2-03 |

Limits:

- A child cost limit without a root limit or a price table refuses the calls (fail closed).
- Without `max_tokens`, a priced call under a cost limit is capped at `COST_ONLY_DEFAULT_OUTPUT_TOKENS` (4096).
- Provider usage is recorded (`charge_cost`) just before its booking is reduced (`draw_call_cost`): between the two
  the amount counts twice, which can only refuse. Making it one step needs `B/consumption.py`.
- Adapters not derived from `BaseLLMAdapter` get no pre-dispatch admission.
- `price_basis` in a snapshot is that of the current price source; it is not pinned across a restart.
- `snapshot_root_available` does not report cost.

Unpriced routes in `configs/pricing/model_price_table.json` (28 of 34; refused under a limit, no price added):
all routes except `cohere:command-r-plus-08-2024`, `openai:gpt-4.1`, `openai:gpt-4.1-mini`, `openai:gpt-4o`,
`openai:gpt-4o-mini`, `openrouter:openai/gpt-4o-mini`.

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

- `tests/unit/runtime/execution/budget/` (includes `test_iis_w5_07_cost_and_closure.py`, `test_iis_w5_07_live_wiring.py`).
- Existing runtime, adapter and deadline tests: the root now closes its scope and binds a wall-only projection.
- Concurrent ledger traces, failure, cancel, deadline and restart cases on a composed host.
- Snapshot written by the base code restored by this code; rollback to base code drops `cost` and `closed`.
- Negative oracles: double release, race overcommit, counter reset on delegation, late work after cancel.

## Boundary tests (local, diagnostic only)

`budget/test_iis_w2_03_goal_reservation.py` (reservation before child admission) and `budget/test_iis_w5_07_single_ledger_gate.py` (ledger implementations only in the budget package).

## Hosted run (local tests, not a qualification)

`tests/unit/applications/test_iis_w5_07_hosted_child_cancel.py`: cancelling a hosted child that spent keeps the cost, releases its hold once and admits no later work.

Open: no environment profile field declares a money limit; the test passes limit and price to the host ledger factory.
