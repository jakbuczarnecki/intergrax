# AHS-W5-01: search-wide budget enforcement record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W5-01; contracts C-PROD, C-XP consumed; evidence V-PROD, V-XP). Sources: RM section 7.3 and section 9 W5; REG section 4; TR section 4 (maximum runtime cost regression and stop conditions).

This record claims no qualification PASS. It states what was reused, which gaps were closed and which test witnesses which acceptance clause. No example price is used as a real price: the tests use fixed token and cost amounts, no price table.

## Reused (no second budget authority, X-4)

- `W2TrialRunner` (`trials.py`): per-arm grants of `limits / max_executions`, reservation before dispatch, settlement after, whole-batch check against the canonical root pool, unknown accounting blocks admission (W2-03).
- `SQLiteAdasAggregateAccounting`: durable reserve and settle; a reservation is charged until it is settled; it refuses a reservation over the execution count, the token allowance or the cost allowance.
- `AdasExperimentBudgetGuard` (`experiment_budget.py`): reads the accounting authority and refuses on unknown, unavailable, stale, deadline, executions, tokens or cost.
- XP-02 canonical accounting contracts (`AccountingLimits`, `AggregateUsage`) are unchanged. No new budget, ledger or counter authority was added; the envelope and the report below hold no budget and grant nothing.

## Gaps closed

1. **No declared envelope.** Limits were spread over `AccountingLimits` (executions, tokens, cost, deadline), the runner width and the objective's candidate cap. `search_envelope.py` adds `AdasSearchEnvelope` (tokens, cost, deadline, parallelism, executions, candidates), built once from the authorized objective limits (`from_w2_limits`); its `accounting_limits` are what the authority is opened with. `W2DesignSearchController` builds it and passes every dimension to the runner.
2. **Candidate count was not enforced at admission.** `W2TrialRunner.max_candidates` (baseline excluded; label `baseline`) refuses a batch that would cross it with `admission_rejected_candidates`, before any reservation. Parallelism stays bounded by the validated width (1 or 2, W2D-4).
3. **A refused batch burned execution slots.** Previously the arms of a batch were reserved one by one; when a later arm was refused, the earlier ones were released with zero consumption but still counted as executions. The runner now checks the whole batch against the authority's remaining executions, tokens and cost (through `AdasExperimentBudgetGuard`) before reserving anything. Arms in flight are charged at their reservation, so the check sees them. The release path remains only for a race.
4. **Exhaustion left no evidence.** Every stop of the dispatch loop is kept as an `AdasStopRecord` (reason, detail, refused arm labels) next to the durable reservation records.
5. **No consumption report.** `W2TrialRunner.budget_report()` and `W2DesignSearchController.budget_report(search_run_id)` return `AdasSearchBudgetReport`: the envelope, reserved amounts (unsettled reservations), consumed amounts (settled actuals), charged (reserved plus consumed), exhausted and exceeded dimensions, peak parallelism, candidates admitted, seconds to the deadline and the stop records. `SQLiteAdasAggregateAccounting.read_records` and `read_limits` expose the durable rows; `rederive_totals` recomputes the totals from them alone. `consistent` is true only when charged amounts are known, the bound limits equal the declared envelope, and the records equal the authority's own reading and the runner's dispatch count.

Unknown is never zero: a settled arm with an unknown amount makes the consumed total `None`, counts in `unknown_arms`, leaves `consistent` false and blocks admission. An accounting authority without a record view (for example the owner adapter) gives a report with unknown amounts, not zeros.

## Acceptance clauses and witnesses

Tests: `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py`.

| Clause | Witness |
|---|---|
| A search whose next arm would exceed the envelope does not dispatch it | `test_batch_that_exceeds_the_execution_envelope_dispatches_nothing_and_keeps_its_slots` (per `max_parallel_nodes`; the refused batch also takes no slot, the last slot is still admitted), `..._token_envelope_...`, `..._cost_envelope_...` (a foreign reservation holds part of the scope), `test_fifth_arm_is_refused_when_the_envelope_is_fully_charged`, `test_expired_deadline_refusal_is_kept_as_evidence`, `test_unknown_accounting_blocks_admission_instead_of_reading_as_zero`, `test_unreadable_accounting_blocks_admission` |
| Reservations plus consumption never exceed the envelope, including in flight | `test_reservations_plus_consumption_never_exceed_the_envelope_while_arms_are_in_flight` (sampled from inside each dispatch, width 1 and 2, `max_parallel_nodes` 1, 2, 4; in-flight arms are charged); `test_overshoot_is_recorded_reported_and_blocks_further_admission` (an arm that consumes more than its grant is recorded as it happened, reported as exceeded and stops admission) |
| Execution and candidate counts are enforced like the other limits | `test_candidate_count_is_enforced_before_reservation`, `test_a_batch_that_would_cross_the_candidate_limit_is_refused_whole`, `test_the_baseline_is_not_a_candidate`, `test_execution_count_is_enforced_like_the_other_limits`, `test_search_never_admits_more_candidates_than_the_objective_declares` (search level) |
| Report shows envelope, reserved and consumed values re-derivable from canonical records | `test_envelope_declares_every_dimension_from_the_authorized_objective`, `test_report_shows_envelope_reserved_and_consumed_and_rederives_from_canonical_records` (a reopened store re-derives the same totals; they equal the persisted search result), `test_report_shows_reserved_amounts_of_a_stopped_search`, `test_refusal_is_kept_as_evidence_next_to_the_records`, `test_unknown_consumption_is_reported_as_unknown_never_zero`, `test_report_without_a_record_view_leaves_amounts_unknown`, envelope validation tests |

Regression: `test_ahs_w2_03_probing.py`, `test_w2_search.py`, `test_sqlite_aggregate_accounting.py`, `test_w5_experiment_budget.py`, `test_ahs_xp_02_aggregate_accounting.py` and the CI witness `test_w1_aud08_type_witness.py` pass. Test fakes keep the exact signatures of the ports they implement.

## Limits

- Wall-clock time as an envelope dimension is the search deadline (enforced at admission and as the per-arm wall grant); no separate time budget exists.
- The hard aggregate limit bounds reservations at admission. A running arm cannot be stopped by the accounting; its token grant is enforced by the execution, and a cost overshoot (`RunBudget` has no cost cap) is detected at settlement, recorded without clipping, reported as `exceeded` and blocks further admission. Evidence is never trimmed to fit.
- The report is taken when the search ends (controller) or on demand (runner); it is not persisted with `W2SearchResult`, whose schema is unchanged.
- The record view is provided by the durable ADAS-side accounting used on the W2 path. The owner adapter offers none yet; the report then shows unknown amounts. Extending the owner is for the Execution owner.
- No qualification run with vendor routes; deterministic fake port only (V-PROD at unit level).
