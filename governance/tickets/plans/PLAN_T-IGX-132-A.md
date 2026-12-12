# PLAN T-IGX-132-A — AHE W2-B01: scoped W2 configuration deltas and bounded distinct candidates

## Scope

Batch W2-B01 (AHE-W2-01, AHE-W2-02) of `PLAN_T-IGX-105-A.md` sections 5 and 8.1. Configuration-only, LAB-only.

Write set (7 product and test paths, plus this ticket and plan):

- `intergrax/runtime/adaptive/agent_design_search/contracts.py`
- `intergrax/runtime/adaptive/agent_design_search/static_gate.py`
- `intergrax/runtime/adaptive/agent_design_search/strategies.py`
- `intergrax/runtime/adaptive/agent_design_search/__init__.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_contracts.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_static_gate.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_strategies.py`

Design decisions (recommended options):

- ADAS-owned surface table: `merge_strategy` is `domain`, `max_parallel_nodes` is `invariant`.
- Separate W2 delta, draft, limits and objective models; only the `AgentCandidateRecord.configuration_delta` annotation widens to a union. The W1 draft, objective, limits and run models are unchanged.
- The W2 configuration digest covers both admitted fields; the W1 digest is unchanged.
- The static gate is the value control: strict integer in {1, 2, 4}, never unset, never equal to the prior value.
- Caps (D-4): at most 3 candidates (2 single from this batch), 4 root executions, 1 iteration, parallel width 2.

## Test contract

- RED/GREEN `test_static_gate.py`: `test_w2_domain_delta_rejected_for_other_task_class`, `test_w2_domain_delta_cannot_be_declared_invariant`, `test_w2_foreign_tenant_domain_reference_rejected`, `test_w2_excluded_surface_rejected_with_rule_id`, `test_w2_each_candidate_gated_and_rejection_archived`, `test_w2_max_parallel_nodes_outside_allow_list_rejected_with_rule_id`, `test_w2_max_parallel_nodes_bool_or_unset_replacement_rejected`.
- RED/GREEN `test_contracts.py`: `test_w2_delta_requires_declared_change_scope`, `test_w2_unbounded_or_over_cap_limits_rejected`.
- RED/GREEN `test_strategies.py`: `test_w2_proposes_distinct_candidates_up_to_cap`, `test_w2_duplicate_configuration_digest_not_proposed`, `test_w2_baseline_equivalent_candidate_not_proposed`.
- KEEP: `test_contracts.py::test_w1_profile_records_validate_unchanged`, `test_strategies.py::test_no_proposal_when_max_candidates_not_one`, every existing ADAS unit and integration node.

```powershell
uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/ tests/integration/runtime/adaptive/agent_design_search/
```

Further gates: `PLAN_T-IGX-105-A.md` section 9.

## Out of scope

W2-B02 and W2-B03 (search policy, controller, bridge, archives, evaluator, composition), resolver, `intergrax/contracts/`, `applications/`, CI, roadmap or register updates, production, promotion, G6/IIAC verdicts.
