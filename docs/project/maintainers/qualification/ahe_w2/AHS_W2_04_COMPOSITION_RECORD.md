# AHS-W2-04: composition and multi-parent lineage record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-04).

This record claims no qualification PASS. It states what was reused, which gaps were closed, which test witnesses which clause, and the tenant-isolation verdict.

## Reused (not rebuilt)

`composition.py` (`compose_candidates`, `W2CompositeCandidate`), `w2_store.InMemoryW2Store.append_composite` and `SQLiteW2Store`, and `W2DesignSearchController._compose_and_verify` from W2-B03 were qualified as they are. The W1 models, the W1 archive and `w2_search.py` are unchanged. Persistence stays additive (`adas_w2_records`, kind `composite`).

## Gaps closed

- `CompositionRejected` now exposes a structured `reason` beside `rule_id`.
- `verify_composite_integrity` (`composition.py`) recomputes what a stored composite claims: two distinct fields, two distinct ordered parents, `merge_strategy` and `max_parallel_nodes` equal to their deltas, the configuration digest from the values, the lineage digest and the composite id from the parents. `append_composite` refuses a composite that fails it (`AgentDesignArchiveError`, rule id only), so a hand-built or tampered composite cannot enter the store.

## Conflict rules (compose time, rule id)

| Class | Rule id |
| --- | --- |
| same field changed by both parents | `same_field_conflict` |
| parent without a complete evaluation of its own | `unevaluated_parent` |
| parent failed, regressed or has no utility delta | `unsupported_parent` |
| parent of another tenant or workspace | `foreign_tenant`, `foreign_workspace` |
| parent of another objective or search run | `binding_mismatch` |
| fewer or non-distinct parents | `parent_count` |
| combined values outside the admitted set; equal to baseline or a parent | `composite_static_gate`, `duplicate_configuration` |

Parent gate verdicts are not inherited: the combined values are validated again and the composite is evaluated like any new candidate.

## merge_strategy semantics

The composite carries the `merge_strategy` of the parent that changes that field and the `max_parallel_nodes` of the other; the baseline fills a field neither changes. The values are admitted against the objective, and the digest `w2_configuration_digest(merge_strategy, max_parallel_nodes)` must differ from the baseline and from both parents. The composite digest and `lineage_digest` use the sorted parent ids, so neither depends on parent order.

## Acceptance clauses and witnesses

Tests: `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_04_composition.py`, every test parametrized over the in-memory and the SQLite store (`memory`, `sqlite` ids).

Scope of the store parametrization: the conflict classes are decided by `compose_candidates`, which does not touch the store, so those tests are store-independent (the parametrization only repeats them). Only the scope refusals, the integrity refusals (`verify_composite_integrity`, rule ids `merge_strategy_mismatch`, `parallel_nodes_mismatch`, `digest_mismatch`, `same_field_conflict`, `parent_count`, `composite_static_gate`), the parent run, objective and baseline refusals and the restart are exercised through a store. Integrity tests append to an empty store, so the append-once check cannot be what refuses; removing the `verify_composite_integrity` call makes them fail.

- Each conflict class refused with a structured reason: `test_each_conflict_class_is_refused_with_a_structured_reason`.
- Digest order independent and different from every parent and the baseline: `test_digest_is_order_independent_and_differs_from_every_parent`.
- The `merge_strategy` witness follows the deltas; tampered values, digests, parent order are refused at the store: `test_merge_strategy_witness_must_follow_the_deltas`.
- Lineage survives a restart (SQLite reopened; memory keeps the instance): `test_lineage_survives_a_restart`.
- Foreign workspace, parent of another search run and incomplete evaluation at compose time: `test_workspace_run_and_incomplete_evaluation_are_refused_at_compose`. Parents of another run, objective or baseline at the store: `test_store_refuses_parents_of_another_run_objective_or_baseline`.
- A cross-tenant parent is refused without exposing contents: `test_cross_tenant_parent_is_refused_without_exposing_contents`.

## Tenant-isolation verdict on multi-parent lineage

Verdict: isolated for the tested paths, no leak found.

- Compose time: a parent of another tenant, workspace, objective or run is rejected by the static gate with a rule id and a fixed reason; neither names the foreign value.
- Store reads are keyed by tenant and workspace; a read under another tenant or workspace returns `None`.
- Store writes: a composite of another scope raises `AgentDesignArchiveScopeError("composite belongs to another scope")`; a composite re-scoped to another tenant finds no tenant-scoped parent snapshot and raises the fixed `parent is not an evaluated candidate ...` error. Neither message contains a parent id, digest or lineage.
- Limits of the verdict: it covers the W2 composite path and the in-memory and SQLite stores; no other store implementation exists and none was assessed.
