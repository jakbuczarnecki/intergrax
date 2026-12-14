# AHS-W2-02: bounded candidate proposal record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-02; contract C-PROD; evidence V-PROD).

This record claims no qualification PASS. It states what was reused, what changed and which test witnesses each acceptance clause. No scaffold code is added (W2-07 / W2-08 outcome B).

## Reused (already present)

- `AgentDesignStrategy` (protocol), `RuleBasedVariantStrategy` (W1, one candidate) and `RuleBasedW2VariantStrategy` (W2, bounded single-delta candidates) in `strategies.py`.
- `AgentDesignContext` (40.2) in `hooks.py`: frozen, closed model with tenant, workspace, objective, search run, task class, correlation and trace identifiers; blank values are refused.
- `W2AggregateResourceLimits` already refuses limits above 3 candidates, 4 root executions, 1 iteration and 2 parallel trials.
- Digest-based dedup against the baseline digest and caller-supplied known digests.

## Changed

- `ForeignScopeError` and the hard constant `W2_MAX_CANDIDATES_CAP = 3`.
- `RuleBasedW2VariantStrategy.propose` requires `context: AgentDesignContext`. A call without it is a `TypeError`. The request (objective, run, task class) is checked against the context; a mismatch raises `ForeignScopeError` naming the fields and nothing is proposed. Draft tenant, workspace, objective, run and domain-binding task class are built from the context.
- `W2DesignSearchController` builds the context from its admission context (tenant, workspace) plus the objective id, task class, envelope correlation and trace, and the run id, and passes it to the strategy (`W2ProposalStrategy`, `propose_w2_with_experience` and `LabW2ExperienceStrategy` carry it). A foreign objective scope is still refused before the strategy is called.
- Cap: the proposal limit is `min(objective max_candidates, max_proposals, 3)`. The constructor argument `max_proposals` (default 2, allowed 1..3) replaces the fixed two-singles constant. Default 2 is kept on purpose: the composite of W2-04/05 counts as a candidate against the cap of 3 (`composite_skipped:search_limits` otherwise), so two singles plus one composite is the accepted shape. `max_proposals=3` reaches three distinct single candidates when three non-baseline variants exist, and the search can then not add a composite.
- W1 `RuleBasedVariantStrategy`: the context stays optional, because the `AgentDesignStrategy` protocol and the accepted W1 test strategies (fixed-signature subclasses and wrappers in the W1 witness tests) would break if the W1 controller passed it. With a context it applies the same checks (now including task class) and builds tenant and workspace from the context. The W1 controller (`search_controller.py`) already validates the baseline binding against the admission context (`authoritative_tenant_id`, `authoritative_workspace_id`) before it proposes, so the objective the W1 strategy reads is bound to the admitted scope. W1 stays one candidate.
- The strategies stay rule-based only (W2D-3): no model call, deterministic order, `generated_by="rule_based_variant"`.

## Acceptance witnesses

All in `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_02_strategy.py`.

| Clause | Tests |
|---|---|
| never more candidates than the cap | `test_caps_are_declared_by_the_limit_model`, `test_limits_above_the_cap_are_refused`, `test_search_never_proposes_more_than_the_objective_cap`, `test_strategy_reaches_the_cap_of_three_distinct_candidates`, `test_hard_cap_clamps_an_unvalidated_objective_and_strategy` (fails if the cap term leaves `min()`), `test_max_proposals_outside_the_cap_is_refused` |
| duplicates and baseline-equivalent not admitted | `test_known_digests_are_never_readmitted`, `test_proposals_are_distinct_by_digest_and_identity`, `test_baseline_equivalent_variants_are_excluded_exactly`, `test_a_variant_that_equals_the_baseline_digest_is_not_admitted`, `test_w1_strategy_proposes_the_complement_and_never_the_baseline` |
| context is the only scope source; foreign scope refused | `test_w2_drafts_carry_the_context_scope_not_the_objective_scope`, `test_w2_call_without_a_context_is_refused`, `test_w2_foreign_context_is_refused` (five fields), `test_w1_matching_context_is_accepted`, `test_w1_foreign_context_is_refused` (five fields, including run id and task class), `test_context_model_is_frozen_closed_and_non_blank`, `test_w2_search_passes_a_context_built_from_the_admission_scope`, `test_w2_search_foreign_scope_never_reaches_the_strategy`, `test_w2_search_strategy_refusal_fails_the_search_without_dispatch` |
| rule-based only, protocol shape | `test_strategies_conform_to_the_protocol_and_are_deterministic` |

Existing strategy, static gate, W2 search, experience, hooks and controller tests pass with the context threaded through their W2 calls.

## Limits

- The W1 strategy context is optional (see above); the W2 one is required.
- Parallel probing, composition and selection are later items (W2-03 onward).
