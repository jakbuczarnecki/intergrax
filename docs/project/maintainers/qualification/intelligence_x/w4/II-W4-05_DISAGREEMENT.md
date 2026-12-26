# IIS-W4-05 - Conflict and disagreement resolution

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`
Base: `118780211bcaafce808df6d1b25cf3cabba46014`. Status: code and tests written; no test was run.

`C` = `intergrax/contracts`, `R` = `intergrax/runtime`, `A` = `intergrax/applications/_shared`.

## 1. Rules

| Rule | Code |
| --- | --- |
| Two outcomes: `SYNTHESIZED` with `justifying_evidence_refs`, or `DEADLOCK` / `PERSISTENT_DISAGREEMENT` with an escalation question (conflict, missing evidence, who may decide) | `R/execution/council_deliberation.py` `execute_council_deliberation`, `_escalation_question` |
| Competing positions resolve only when admitted evidence supports exactly one and the synthesis has its position key; counts, confidence and order are never read | `_evidence_justification` |
| A single position taken by all: the synthesis may not depart from it | `_evidence_justification` |
| Position identity is an explicit key: `position_key(payload)`, default payload equality; `None` means "cannot tell" and agrees with nothing. Stances, escalation and the synthesized content are judged by it; lineage parents prove nothing | `_position_key`, `_same_position`, `_distinct_positions` |
| Composed Council key for `AgentExecutionResult`: status, stripped summary, canonical JSON of `structured_data` and `artifacts`. Identity, cost, duration, confidence, tool lists and remarks are ignored. `FAILED`, empty or non-JSON answers have no key. A host may pass a stricter or domain key | `A/decision_wiring.py` `agent_result_position_key` |
| Positions of all rounds count; later convergence does not erase earlier dissent | `_round_stances`, `_recorded_disagreement` |
| No `admit_evidence` callable: every reference is excluded as `admissibility_not_checked` | `_round_stances` |
| An analyzer that omits a participant position is refused | `_round_stances` |
| Excluded evidence (proposal, reference, reason) and absent participants stay on the record | `C/decision_disagreement.py` `DecisionDisagreementArtifact.excluded_evidence`, `.absent_participants` |
| No new public type, owner, verifier or store | optional fields on the existing artifact |

## 2. State

| Fact | State |
| --- | --- |
| Code exists | yes |
| Wired to a host | no: `A/decision_wiring.py` `compose_application_council` and `ApplicationDecisionWiring.council` exist, default `None`; no host passes one |
| Behaviour proven | no |

## 3. Host call (IIS-W2-06)

| Step | Exact call |
| --- | --- |
| Declare | in `A/harness_host_runtime.py`, at the `wire_application_decision(...)` call: add `council=compose_application_council(strategy=..., work_port=..., concurrent_work_policy=..., disagreement_analyzer=..., synthesizer=..., admit_evidence=..., escalation_authority=...)` only when the host declares a Council |
| Request | `await decision_wiring.council(deliberation_input=..., budget_ledger=...)` |
| Accept | a `SYNTHESIZED` candidate goes through `decision_wiring.gate` like any candidate; a `DEADLOCK` is escalated with its `disagreement` and is never accepted |
| Evidence admission | the host supplies `admit_evidence(identity, reference) -> reason or None` over its own evidence records (scope, tenant, existence, rejection) |

## 4. Limits

| Limit | Effect |
| --- | --- |
| Fewer than two proposals | the deadlock carries no disagreement artifact, so absence is visible only from `proposal_refs` |
| Non-resilient mode (direct callers) | a participant failure raises; the composed Council is resilient |
| Failure and timeout | one reason, `failed_or_timed_out`; the concurrent work primitive does not separate them |
| Conflict detection | position key equality; semantically close but different answers stay a conflict (fail closed). Run-specific values inside `structured_data` or `artifacts` also make a conflict |
| Payload without `__eq__` (direct callers) | the default key never matches a new object; such a caller must pass `position_key` |
| `tests/unit/runtime/execution/test_council_deliberation.py` | four `SYNTHESIZED` cases now cite admitted evidence for the chosen position; a no-evidence `DEADLOCK` counterpart is added |
| `testing_support/decision_e2e/council.py` | fixture evidence supports the recommendation `monitor`; key is the lower-cased recommendation. Without any `monitor` proposal and without unanimity the result is `DEADLOCK` |
| Affected callers | `tests/integration/decision_system/test_real_council.py` (expects `SYNTHESIZED`; depends on the live models answering `monitor`), `test_budget_exhaustion.py` (assertion admits the new result) |
| Verifier disagreement | owned by IIS-W6-07; not duplicated |

## 5. Cost limit carry-through

| Place | State |
| --- | --- |
| `A/cost_runtime_bridge.py` `merge_run_budget` | keeps `max_cost_micros` |
| `C/delegated_execution_provider.py` `DelegatedExecutionBudgetBounds`, `R/execution/delegated_execution/context_projection.py` `_map_budget_bounds` | carried; omitted from the payload when absent |
| Council deliberation budget | no new work when the ledger refuses cost admission |
| Grant allowance (`R/execution/budget/ledger.py`, `models.py` `reservation_remaining_to_run_budget`) | the child's own cost reservation, validated against the parent's remainder |
| Remaining allowance (`snapshot_reservation_remaining`) | reservation less own spend and child reservations; `ledger.py` `_cost_reservation_remaining_unlocked` |
| Cost is not a reserved dimension of `BudgetReservationScope` | no limit: `None`; limit without own reservation: `0`, as other non-reserved dimensions; exhausted, overrun or unknown charge: `0` |
| Shared allocation | no allowance at all, as before; the projection receives no cost bound |

Open defect, `R/execution/budget/cost_dimension.py` `CostAccount.available` (outside this write scope): a child's lineage
also subtracts its own hold from the root remainder, so a child that reserved the whole remainder is refused priced work
by admission while its allowance shows the reservation. Fail closed; needs an owner.

## 6. Phase B must run or confirm

- `tests/unit/runtime/execution/test_iis_w4_05_disagreement.py`, `test_council_deliberation.py`, `test_delegated_execution_provider.py`, `budget/test_iis_w5_07_live_wiring.py`.
- `tests/unit/contracts/test_decision_disagreement.py`, `tests/unit/applications/test_harness_cost_wiring.py`.
- A composed host requesting the Council, with a real evidence admission.
