# AHS-W2-05: composite verification and selection record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-05).

This record claims no qualification PASS. It states what was reused, which gaps were closed, which test witnesses which clause, and what the witnesses do not prove.

## Reused (not rebuilt)

`W2DesignSearchController._compose_and_verify` and `_select` (`w2_search.py`), `compose_candidates` with its composite static gate (`composition.py`), `AgentCandidateEvaluator.select` (`candidate_evaluator.py`), the result model `W2SearchResult` and `W2CandidateVerdict` (`w2_store.py`) and the W2-03 budget refusal path (`trials.py`, unchanged) were qualified as they are. No evaluator, budget or `trials.py` code was edited.

## Gaps closed (`w2_search.py`, minimal)

- The composite verdict now records the rule ids of its own static gate (`composite_surface_admitted`, `composite_values_allowed`); before, the result carried no gate evidence for the composite.
- A winner must carry a measured `utility_delta`; a missing gain is never read as zero in the ranking (`utility_delta is None` was previously coerced by `or 0.0`).
- `_select` abstains when no candidate was measured instead of reaching `all([])` and reporting `RETAIN_BASELINE` with no evidence. This branch is defensive: the objective validation (`max_root_executions >= 2`) makes it unreachable through the public path, so it has no witness of its own.

## Contract

- A composite is evaluated in its own right: it runs as its own root execution and its verdict carries its own evaluation, execution reference and digest. Parents' success is not inherited; the composite is gated again (W2-04) and evaluated again.
- Selection outcomes `SELECT_CANDIDATE`, `RETAIN_BASELINE` and `ABSTAIN` are values of `SearchSelectionOutcome`, disjoint from `AgentCandidateStatus`. `_select` writes no archive snapshot, so no outcome changes a lifecycle state; a selected candidate is not promoted (AHE-I6).
- Missing mandatory evidence on either arm yields `ABSTAIN` (AHE-I8); no gain over a passing baseline yields `RETAIN_BASELINE`.
- Ranking keeps every evaluated or rejected candidate in `W2SearchResult.candidates`. Highest measured gain wins; on a tie the single change wins over the composite.
- An exhausted budget (the W2-03 `admission_rejected_budget` refusal) stops the search: the composite has no evaluation, nothing is selected, outcome `ABSTAIN`.

## Acceptance clauses and witnesses

Tests: `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_05_selection.py` (the `_lab` helper of `test_w2_search.py` gained an optional `evaluator` argument).

| Clause | Test | Fails when |
| --- | --- | --- |
| positive witness propose, probe, compose, select, restart on SQLite | `test_positive_witness_propose_probe_compose_select_restart` | composite gate evidence is missing from the result (checked: fails on the base code) |
| composite regresses though parents succeeded: rejected | `test_composite_that_regresses_is_rejected_although_its_parents_succeeded`, `test_composite_that_only_matches_the_baseline_is_not_selected` | the composite outcome is inferred from its parents (checked by mutation: both fail) |
| insufficient evidence yields `RETAIN_BASELINE` or `ABSTAIN` | `test_no_measured_gain_retains_the_baseline`, `test_missing_mandatory_evidence_abstains` | missing evidence is reported as retained baseline (checked by mutation); the composite is composed without an improving parent (checked by mutation) |
| exhausted budget: no composite selected | `test_exhausted_budget_selects_no_composite` (canonical pool holds three arms, the fourth is refused) | the refusal no longer stops the composite |
| selection never changes a lifecycle state | `test_selection_outcome_never_changes_a_lifecycle_state` | an outcome value equals a lifecycle value, or a candidate gains a snapshot after evaluation |

## Limits of the witnesses

- With the lab dataset a passing parent already scores every scenario, so a composite can at best tie its parents; the tie rule (single wins) is asserted, a composite strictly better than its parents is not witnessed.
- The lifecycle and exhausted-budget tests guard behaviour that the code already had by construction; the base code passes them. Only the gate-evidence assertion fails on the base code.
- A regressing composite is rejected as `ABSTAIN` when the lab baseline itself does not pass, since `AgentCandidateEvaluator.select` abstains without a passing baseline; that rule belongs to the evaluator (AHS-W3) and is not changed here.
- Search-wide budget enforcement beyond the W2-03 refusal path is AHS-W5-01.
