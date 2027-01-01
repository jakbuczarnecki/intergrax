# IIS-W4-05 - Conflict and disagreement resolution

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`
Base: `118780211bcaafce808df6d1b25cf3cabba46014`. Status: IMPLEMENTED; targeted unit tests with fake model adapters run; not qualified.

`C` = `intergrax/contracts`, `R` = `intergrax/runtime`, `A` = `intergrax/applications/_shared`.

## 1. Rules

| Rule | Code |
| --- | --- |
| Two outcomes: `SYNTHESIZED` with `justifying_evidence_refs`, or `DEADLOCK` / `PERSISTENT_DISAGREEMENT` with an escalation question (conflict, missing evidence, who may decide) | `R/execution/council_deliberation.py` `execute_council_deliberation`, `_escalation_question` |
| Competing positions resolve only when admitted evidence supports exactly one and the synthesis has its position key; counts, confidence and order are never read | `_evidence_justification` |
| A single position taken by all: the synthesis may not depart from it | `_evidence_justification` |
| Position identity is an explicit key: `position_key(payload)`, default payload equality; `None` means "cannot tell" and agrees with nothing. Stances, escalation and the synthesized content are judged by it; lineage parents prove nothing | `_position_key`, `_same_position`, `_distinct_positions` |
| Composed Council key for `AgentExecutionResult`: status, stripped summary, canonical JSON of `structured_data` and `artifacts`. Identity, cost, duration, confidence, tool lists and remarks are ignored. `FAILED`, empty or non-JSON answers have no key. A host may pass a stricter or domain key | `R/nexus/orchestration/graph_runner.py` `agent_result_position_key` |
| Positions of all rounds count; later convergence does not erase earlier dissent | `_round_stances`, `_recorded_disagreement` |
| No `admit_evidence` callable: every reference is excluded as `admissibility_not_checked` | `_round_stances` |
| An analyzer that omits a participant position is refused | `_round_stances` |
| Excluded evidence (proposal, reference, reason) and absent participants stay on the record | `C/decision_disagreement.py` `DecisionDisagreementArtifact.excluded_evidence`, `.absent_participants` |
| No new public type, owner, verifier or store | optional fields on the existing artifact |
| Built-in analyzer (used unless the caller passes one): one position per proposal with the references as cited; no model call, no judgement. The artifact requires a conflict entry, so unanimity carries "no difference between the positions" | `R/execution/agent_result_council.py` |
| Built-in synthesizer: the one position everybody holds, or the only position with a reference the same `admit_evidence` admits; otherwise `UNRESOLVED_CONFLICT` | same |
| Built-in participant: a child Execution on the governed structured inference path (authority, budget, cost, deadline, identity), no tools. It keeps only cited references present in its messages; no usable structured answer is a failed participant | same, `inference_participant_work_port` |

## 2. State

| Fact | State |
| --- | --- |
| Code exists | yes |
| Wired into a run | yes, section 7: `build_harness_host_runtime(council=...)` reaches the graph-final phase; default `None`. Or `council_strategy=...` with an explicit `llm_adapter`, optionally `council_inference_profiles`, `council_evidence_admission`, `council_escalation_authority`; refused without structured output or governance evidence persistence |
| Composed by a shipped application | no: none passes `council`; which one turns it on by default is an open product choice |
| Evidence admission over run records | `artifact_evidence_admission(store)`: the evidence id is the content digest of a tool-produced artifact of the tenant, task, run and attempt; everything else is excluded |
| Behaviour proven | unit level only, fake adapters; no live model, no qualification |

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
| Built-in position identity | the answer text must be equal after stripping; paraphrases stay a conflict and escalate |
| Built-in citation check | a reference counts as given when it appears as a token in the messages; admission still decides whether it supports anything |
| Without `council_evidence_admission` | only a unanimous answer is synthesized; the host owns no artifact store to bind by itself |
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

Fixed in `ab901ce7de`: `R/execution/budget/cost_dimension.py` `CostAccount.available` no longer subtracts a child's own
hold twice, so a child that reserved the whole remainder can use it. Not run.

## 6. Phase B must run or confirm

- `tests/unit/runtime/execution/test_iis_w4_05_disagreement.py`, `test_council_deliberation.py`, `test_delegated_execution_provider.py`, `budget/test_iis_w5_07_live_wiring.py`.
- `tests/unit/contracts/test_decision_disagreement.py`, `tests/unit/applications/test_harness_cost_wiring.py`.
- A composed host requesting the Council, with a real evidence admission.
- `tests/unit/runtime/nexus/orchestration/test_iis_hw_l_council_caller.py`.

## 7. Caller inside a run (HW-L)

Contract decision (orchestrator, option A): one optional field `PlanStep.alternative_group`; steps with the same value
answer the same question independently. No new public type. An absent field is omitted on serialization.
Rejected option B: host-declared single-answer criterion ids, grouping the steps that cover one. Steps covering a
criterion may be complementary parts of it, which would then be deliberated as rivals.

| Point | Behaviour |
| --- | --- |
| Validation (`plan_validator.py`, also on revision) | one group per plan, 2 to 5 steps, same `covers_criteria`, no dependency inside the group, no step depending on a member |
| Trigger (`graph_runner.py`, before the graph-final gate) | a declared group with at least two completed results whose position keys differ or are missing |
| Same position, or a single result | no Council; the normal path |
| Council input | task message plus each existing result as untrusted context with its evidence references; the Council writes its own proposals |
| Disagreement record | existing results kept as positions marked as run results, never as Council proposals |
| `SYNTHESIZED` | the candidate replaces the group results and passes the existing graph-final gate |
| Deadlock, Council failure, exhausted budget, no Council, no graph-final gate | existing human pause with both positions; never accepted |
| Cancel | checked before and after the Council; a cancelled run ends `CANCELLED` |
| Resume | the outcome is recorded in the member nodes' metadata, keyed by plan revision and members; it is not repeated |

Position rule: `structured_data` keys the runtime writes about a run are left out of the position key, so identical
answers agree despite different telemetry. Excluded: `acp.trace.v1`, `shadow_workspace_id`, `shadow_artifact_count`,
`sandbox_session_id`, `sandbox_operation_count`, `cancellation_requested`, `governance`, `agent_validation_errors`.
Kept: `search_summary`, `ingest_summary`, `domain_summary`, `pending_handoff` (the agent's own decision) and every
unknown key, so a difference there is a conflict (fail closed). A result with an empty summary, no artifacts and only
excluded keys has no position.
The ACP cases run real ACP agents. A real UAEP agent run covers the same answer
(`test_same_position_starts_no_council`), but not the exclusion: two nodes of one task get equal UAEP runtime values.

| Limit | Effect |
| --- | --- |
| No step may depend on a group member | `graph_executor.py` starts dependents before the graph-final phase |
| One group per plan | a second group is refused with a typed error |
| Human reply to the conflict | a human verdict carries only approve, reject or escalate, so it cannot name a position; the run ends `FAILED` with `alternative_group_unresolved` |
| Result restored from a checkpoint without a record | it keeps no payload, so it counts as a conflict (fail closed) |
| Evidence admission | the host passes `admit_evidence=artifact_evidence_admission(store)`; without it every reference stays excluded. Only artifact evidence has a run-bound record check |
| Council ports | the built-in ones of section 1; the `CouncilStrategy` (participants, roles, visibility, rounds) stays the host's declaration |
| Controlled stop reason (HW-J) | the pause reports `waiting_for_human` and a cancelled run `cancelled`, both from the task state. A run ended `FAILED` with `alternative_group_unresolved` after an approved answer reports no reason: none of the existing ones fits and none is added |
| Record durability | it reaches a checkpoint only when one is written (plan revision or human pause) |
