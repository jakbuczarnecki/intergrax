# IIS-W4-05 - Conflict and disagreement resolution

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`
Base: `118780211bcaafce808df6d1b25cf3cabba46014`. Status: code and tests written; no test was run.

`C` = `intergrax/contracts`, `R` = `intergrax/runtime`, `A` = `intergrax/applications/_shared`.

## 1. Rules

| Rule | Code |
| --- | --- |
| Two outcomes: `SYNTHESIZED` with `justifying_evidence_refs`, or `DEADLOCK` / `PERSISTENT_DISAGREEMENT` with an escalation question (conflict, missing evidence, who may decide) | `R/execution/council_deliberation.py` `execute_council_deliberation`, `_escalation_question` |
| Competing positions resolve only when admitted evidence supports exactly one and the synthesis equals it; counts, confidence and order are never read | `_evidence_justification` |
| A single position taken by all: the synthesis may not depart from it | `_evidence_justification` |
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
| Conflict detection | payload equality; semantically equal but unequal payloads count as a conflict (fail closed) |
| `tests/unit/runtime/execution/test_council_deliberation.py` | cases that expect `SYNTHESIZED` from differing positions without evidence now contradict the rule; outside this write scope |
| Verifier disagreement | owned by IIS-W6-07; not duplicated |

## 5. Cost limit carry-through

| Place | State |
| --- | --- |
| `A/cost_runtime_bridge.py` `merge_run_budget` | keeps `max_cost_micros` |
| `C/delegated_execution_provider.py` `DelegatedExecutionBudgetBounds`, `R/execution/delegated_execution/context_projection.py` `_map_budget_bounds` | carried; omitted from the payload when absent |
| Council deliberation budget | no new work when the ledger refuses cost admission |
| Delegated live path | the ledger grant allowance reports no cost (`R/execution/budget/models.py`), so the projection receives none |

## 6. Phase B must run or confirm

- `tests/unit/runtime/execution/test_iis_w4_05_disagreement.py`, `test_council_deliberation.py` (update expected), `test_delegated_execution_provider.py`.
- `tests/unit/contracts/test_decision_disagreement.py`, `tests/unit/applications/test_harness_cost_wiring.py`.
- A composed host requesting the Council, with a real evidence admission.
