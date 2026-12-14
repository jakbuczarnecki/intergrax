# AHS-W2-03: sequential and parallel probing record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-03; contract C-PROD; evidence V-PROD).

This record claims no qualification PASS. It states what was reused, which gaps were closed and which test witnesses which acceptance clause.

## Reading of "1, 2 and 4 parallel nodes"

Two different widths exist and are not mixed (roadmap section 9 W2, D-1': `max_parallel_nodes` "is unrelated to the trial parallel width").

- **Trial width** (`max_parallel_trials`): how many arms run at once. W2D-4 caps it at 2, so the witnessed values are 1 and 2. A width above 2 stays refused (`test_trial_width_above_the_cap_is_refused`).
- **Arm `max_parallel_nodes`** (W2D-1'): the admitted configuration value of an arm, from {1, 2, 4}.

Every clause below is witnessed for each trial width in {1, 2} crossed with each `max_parallel_nodes` value in {1, 2, 4}.

## Reused (no second budget authority, X-4; AHE-I10)

`W2TrialRunner` (`trials.py`) already held no budget. Reservation and settlement go to the existing aggregate accounting port (`SQLiteAdasAggregateAccounting`), consumption to the canonical execution budget ledger, the arm envelope is `limits / max_executions`, the whole batch is checked against the canonical pool, and an unknown or failed settlement blocks admission. The probing code, the controller (`w2_search.py`) and the store were not changed in behaviour; the ledger and the accounting were not changed at all.

## Gaps closed

- **Comparability binding.** `W2TrialRunner.run` validates the whole request set before the first arm is reserved or dispatched. The first arm (the baseline) fixes the binding: tenant, workspace, task input, scenario inputs (the dataset the arms run), model settings, search run and objective. A differing arm raises `AdasTrialStopped("comparability_mismatch", <field>)`; the detail names the field only. An arm that carries its own run budget (a different envelope) and a duplicate arm label are refused the same way.
- **Model settings carrier.** `AdasRootExecutionRequest.model_settings_digest` (optional, default `None`, appended last) carries the model settings of an arm. The controller fills it for every arm: `AgentStaticGate.w2_baseline_model_settings_digest` hashes the baseline orchestration profile, that is the ADAS profile store payload without the admitted surfaces (`merge_strategy`, `max_parallel_nodes`), read when each request is built. The caller never supplies it. If the settings change between arms, or the baseline cannot be resolved, the search fails closed with `comparability_mismatch` before the arm is reserved or dispatched. The canonical adapter ignores the field.
- **Cancel before composition.** `W2DesignSearchController` checks cancellation before `_compose_and_verify`, so nothing is composed, stored or archived after cancel.
- **Per-arm child grant.** Each arm now gets its own `RunBudget` object of the common envelope instead of one object shared by the batch.

## Acceptance clauses and witnesses

Tests: `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_03_probing.py`.

| Clause | Witness (each over trial width 1 and 2, `max_parallel_nodes` 1, 2 and 4 where the node value applies) |
|---|---|
| Comparability mismatch fails closed before dispatch | `test_search_arm_with_different_resolved_model_settings_fails_closed_before_dispatch` and `test_every_search_arm_carries_the_resolved_model_settings_digest` (search level, controller-computed digest); `test_comparability_mismatch_fails_closed_before_dispatch` (task input, dataset, model settings, arm envelope, scope: the valid sibling is not dispatched, nothing is reserved); `test_search_comparability_mismatch_fails_closed_before_dispatch` (foreign task input and foreign dataset digest: zero dispatch); `test_comparable_arms_pass_the_same_binding` (negative control) |
| Distinct root ID, no shared state | `test_every_arm_has_a_distinct_root_and_its_own_grant`; `test_shared_root_identity_is_refused` (a shared root ID stops the search and blocks further admission); `test_duplicate_arm_identity_is_refused_before_dispatch`; `test_search_arms_are_isolated_and_reservations_stay_inside_the_limit` |
| Repeated gate failure stops the search | `test_repeated_gate_failure_stops_the_search` (only the baseline is dispatched); `test_one_gate_failure_does_not_stop_the_search` (negative control) |
| Parallel reservations never exceed the search limit | `test_parallel_reservations_never_exceed_the_search_limit` (peak reserved within the allowance, one extra arm refused); `test_batch_that_does_not_fit_the_canonical_pool_is_rejected_whole` (a batch of two is refused whole where a single arm fits) |
| Only trial execution runs in parallel; serial reconciliation | `test_only_trial_execution_runs_in_parallel` (reservation, settlement and ledger consumption never overlap a running arm; settlement in request order) |
| Sequential and parallel evidence equivalent apart from timing | `test_sequential_and_parallel_searches_produce_equivalent_evidence` (status, stop reason, selection, accounting, candidate digests, outcomes, utility deltas, dispatched configurations and per-arm grants compare equal) |
| One unknown-accounting arm blocks admission | `test_one_unknown_accounting_arm_blocks_further_admission` (runner); `test_search_with_one_unknown_accounting_arm_admits_nothing_more` (search: no composite, no new reservation) |
| Cancellation and deadline keep references and dispatch nothing new | `test_cancellation_before_dispatch_dispatches_nothing`; `test_expired_deadline_dispatches_nothing_new`; `test_search_cancellation_keeps_dispatched_references_and_dispatches_nothing_new`; `test_search_deadline_stops_dispatch_and_keeps_references`; `test_cancelled_before_start_dispatches_nothing`. The pre-existing task-cancellation witness in `test_w2_search.py` is unchanged. |

## Limits

- No qualification run, no real model execution: the port is a deterministic fake (V-PROD witness at unit level only).
- "Dispatched" means admitted and scheduled. A batch admitted before cancel or the deadline finishes, and its references are kept; nothing is admitted after it, and no composite is built, stored or archived after cancel.
- Concurrent use of the durable ledger by parallel arms is not extended: reconciliation is serial after each batch, as the traceability row requires; true concurrent ledger use needs the owner.
- **Residual for the execution owner.** The binding covers the baseline orchestration profile only. It does not attest the effective model and sampling settings on the execution side: the canonical adapter neither receives the digest nor reports the settings it used. Closing this needs the execution owner to accept the digest and report the effective settings; AHS-W2-06 is the likely consumer.
