# AHS-W2-02: bounded candidate proposal record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-02; contract C-PROD; evidence V-PROD).

This record claims no qualification PASS. It states what was reused, what changed and which test witnesses each acceptance clause. No scaffold code is added (W2-07 / W2-08 outcome B).

## Reused (already present)

- `AgentDesignStrategy` (protocol), `RuleBasedVariantStrategy` (W1, one candidate) and `RuleBasedW2VariantStrategy` (W2, bounded single-delta candidates) in `strategies.py`.
- `AgentDesignContext` (40.2) in `hooks.py`: frozen, closed model with tenant, workspace, objective, search run, task class, correlation and trace identifiers; blank values are refused.
- `W2AggregateResourceLimits` already refuses limits above 3 candidates, 4 root executions, 1 iteration and 2 parallel trials.
- Digest-based dedup against the baseline digest and caller-supplied known digests.

## Changed

- `ForeignScopeError` and the hard constant `W2_MAX_CANDIDATES_CAP = 3`: the W2 strategy clamps its limit to the cap even if an objective was built without validation.
- Both strategies take an optional `context: AgentDesignContext`. When given, the request is checked against it (tenant, workspace, objective, search run and, for W2, task class). Any mismatch raises `ForeignScopeError` naming the fields, and nothing is proposed. Drafts carry only identifiers that equal the context. Callers that pass no context behave as before. The `AgentDesignStrategy` protocol is unchanged.
- The strategies stay rule-based only (W2D-3): no model call, deterministic order, `generated_by="rule_based_variant"`.

## Acceptance witnesses

All in `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_02_strategy.py`.

| Clause | Tests |
|---|---|
| never more candidates than the cap | `test_caps_are_declared_and_enforced_by_the_limit_model`, `test_limits_above_the_cap_are_refused` (negative: 4, 5, 2, 3), `test_search_never_proposes_more_than_cap`, `test_unvalidated_objective_cannot_exceed_hard_cap`, `test_w1_strategy_refuses_when_cap_is_not_one` |
| duplicates and baseline-equivalent not admitted | `test_known_digests_are_never_readmitted`, `test_repeated_search_proposals_are_distinct`, `test_baseline_digest_is_never_proposed`, `test_baseline_digest_in_known_set_is_not_proposed_even_if_forced`, `test_w1_strategy_never_proposes_baseline_equivalent` |
| context is the only scope source; foreign scope refused | `test_matching_context_yields_context_scoped_drafts`, `test_w2_foreign_context_is_refused` (tenant, workspace, objective, run, task class), `test_w1_foreign_context_is_refused`, `test_context_model_is_frozen_closed_and_non_blank` |
| rule-based only | `test_strategy_is_deterministic_rule_based_and_matches_the_protocol` |

Existing `test_strategies.py`, `test_experience.py` and `test_hooks.py` pass unchanged.

## Limits

- The context is optional on the strategy call to keep existing callers (controller, experience path) unchanged; refusal applies to every caller that supplies one. Making it mandatory in the controller is not part of this item.
- The context carries no baseline or objective body; the objective stays the proposal input and the context is the scope authority checked against it.
- Parallel probing, composition and selection are later items (W2-03 onward).
