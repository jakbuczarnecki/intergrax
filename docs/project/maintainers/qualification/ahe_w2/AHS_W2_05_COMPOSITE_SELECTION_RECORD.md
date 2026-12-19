# AHS-W2-05: composite verification and selection record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-05).

This record claims no qualification PASS. It states what was reused, which gaps were closed, which test witnesses which clause, and what the witnesses do not prove.

## Reused (not rebuilt)

`W2DesignSearchController._compose_and_verify` and `_select` (`w2_search.py`), `compose_candidates` with its composite static gate (`composition.py`), `AgentCandidateEvaluator.select` (`candidate_evaluator.py`), the result model `W2SearchResult` and `W2CandidateVerdict` (`w2_store.py`) and the W2-03 budget refusal path (`trials.py`, unchanged) were qualified as they are. No evaluator, budget or `trials.py` code was edited.

## Gaps closed (`w2_search.py`, minimal)

- A composite whose own evaluation outcome is not `SELECT_CANDIDATE` ends with `stop_reason` `composite_rejected:evaluation`; a composite that is accepted by its own evaluation but loses the tie to a single keeps `composite_verified`. Nothing reads the string besides tests; it is persisted as text in the result.
- The `composite_rejected:` prefix now covers both a compose-time refusal (`composite_rejected:<rule_id>`) and an evaluation rejection (`composite_rejected:evaluation`); the suffix tells them apart.
- `gate_rule_ids` of a verdict means the rules the candidate violated (empty on a pass) for singles and composites alike. A composite violating its gate is refused at compose time (`CompositionRejected`) and never becomes a verdict, so a verdict of a composite always has `()`; the rules it satisfied are persisted with its lineage (`W2CompositeCandidate.static_gate_rule_ids`). A violation cannot be produced through a search: the combined values are each admitted singly; the conflict classes are witnessed in W2-04.
- Defensive, unreachable through the public path (no witness of their own): a winner must carry a measured `utility_delta` (the evaluator never returns `SELECT_CANDIDATE` without one), and `_select` abstains when no candidate was measured (`max_root_executions >= 2` always leaves one measured arm).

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
| positive witness propose, probe, compose, select, restart on SQLite | `test_positive_witness_propose_probe_compose_select_restart` | the tie rule is reversed so the composite wins a tie (checked by mutation); the composite is not its own execution, evaluation or lineage |
| composite regresses though parents succeeded: rejected | `test_composite_that_regresses_is_rejected_although_its_parents_succeeded`, `test_composite_that_only_matches_the_baseline_is_not_selected` | the composite outcome is inferred from its parents (checked by mutation: both fail) |
| insufficient evidence yields `RETAIN_BASELINE` or `ABSTAIN` | `test_no_measured_gain_retains_the_baseline`, `test_missing_mandatory_evidence_abstains` | missing evidence is reported as retained baseline (checked by mutation); the composite is composed without an improving parent (checked by mutation) |
| exhausted budget: no composite selected | `test_exhausted_budget_selects_no_composite` (canonical pool holds three arms, the fourth is refused) | the refusal no longer stops the composite |
| selection never changes a lifecycle state | `test_selection_outcome_never_changes_a_lifecycle_state` | an outcome value equals a lifecycle value, or a candidate gains a snapshot after evaluation |

## Limits of the witnesses

- Under the current evaluator a composite can never be strictly selected over its parents: `passed` requires quality 1.0, utility uses `cost_normalized=0.0`, and composition requires passing parents, so a composite can at best tie and the tie goes to the single candidate. Letting a composite win needs a cost or latency term, which is AHS-W3/AHS-W5 work. Residual for AHS-W2-06 and for the W2-CERT positive witness (AHS-W2-09): the witness here proves composite, probe, own evaluation and restart, not a composite strictly better than its parents. The tie rule is asserted and fails when reversed.
- A regressing composite ends as `ABSTAIN`, never `RETAIN_BASELINE`: its evaluation is complete and failed (`missing:` reasons), and the evaluator returns `RETAIN_BASELINE` only against a passing baseline, which the lab baseline is not. The test pins `passed is False`, `evidence_complete is True` and the `missing:` reasons. Under a passing baseline `RETAIN_BASELINE` would be the outcome; that rule belongs to the evaluator (AHS-W3).
- The lifecycle and exhausted-budget tests guard behaviour that the code already had by construction; the base code passes them.
- Search-wide budget enforcement beyond the W2-03 refusal path is AHS-W5-01.
