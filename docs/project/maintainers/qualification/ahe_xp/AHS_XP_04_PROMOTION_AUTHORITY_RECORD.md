# AHS-XP-04 promotion authority record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (task AHS-XP-04, goal near line 307).

## Delivered port

- `intergrax/runtime/adaptive/promotion_authority.py` issues and verifies one scope-bound `PromotionDecision` (proposal, gates, approval, tenant, task class, artifact type, exact version).
- `AdaptationExecutor.decide_promotion` is the ADAS-facing port; it fails closed (raises) instead of returning a refusal value.
- `apply` verifies the decision and the lineage (`created_by` equals the proposal id) before the pointer swap.
- A required human decision fails closed when it is not recorded or when no approval store is configured.

## Tests

- `tests/unit/runtime/adaptive/test_promotion_authority_decision.py`: forged gate flag, unpassed gates, artifact type mismatch, scope binding, human decision paths, rollback scope.
- `tests/unit/runtime/adaptive/test_adaptation_executor_promotion_authority.py`: tenant, task class and lineage checks on shadow, canary and apply.

## Review fixes (independent review of d919674b)

1. MEDIUM: `shadow()` trusted the stored `passed_all_gates` flag. It now recomputes with `gates_actually_passed`, as apply does. Test: `test_forged_gate_flag_is_refused_in_shadow`.
2. LOW: `canary()` did not check the artifact type. It now requires `artifact_type` and applies the same scoped check as apply (the argument is required, so the check cannot be skipped). Test: `test_canary_refuses_artifact_type_mismatch`.

## Re-verification fixes (gate flags self-attested)

1. MEDIUM: `capability_gate_passed` and `golden_scenario_gate_passed` defaulted to True and the caller-built package was trusted, so a consistent forged package passed shadow, canary and apply. Now:
   - both flags default to not passed (`adaptation_models.py`);
   - `gates_actually_passed` re-evaluates the envelope gate itself (the pattern of `RuntimeArchitectureGovernanceBridge.submit_proposal`) instead of trusting the stored result;
   - `shadow`, `apply` and `decide_promotion` call `require_issued_package`: the package must equal the package the governance pipeline issued and recorded in the AHI-owned `IssuedPackageLedger` (`ProposalStoreIssuedLedger` over the proposal run store the engine appends to). No ledger, no issued record, or a changed package fails closed.
2. The module docstring claim is now true: the decision cannot be built from a self-attested package.
3. Tests: `tests/unit/runtime/adaptive/test_ahs_xp_04_05_promotion_enforcement.py` (forged consistent package on shadow and apply, package altered after issue, missing ledger, flag defaults).

Review follow-up (same PR):

- D1 (MEDIUM): the ledger matched only proposal id and tenant. `IssuedPackageLedger.get_issued` now takes `task_class` and `ProposalStoreIssuedLedger` filters on the run's `task_class`, so a package issued for one task class is refused under another. Tests: `test_package_issued_for_one_task_class_is_refused_under_another`, and `test_proposal_store_ledger_filters_on_tenant_task_class_and_id` on the real ledger over `InMemoryProposalStore`.
- D4 (LOW): `canary()` now also requires the issued package (looked up by the version lineage `created_by`, scope-bound, gates re-derived, draft version must match). Test: `test_canary_requires_the_issued_package`.

Residual limit: the ledger is only as trustworthy as the proposal run store; a caller with write access to that store is inside the AHI trust boundary. Ledger lookup scans the tenant's runs (no keyed lookup yet).

## Owner acceptance

- The Operator, as AHI owner, gave conditional acceptance on 2026-12-13 for the case where independent verification confirms all criteria.
- The independent review of PR #1883 at 6cc434c9 met all XP-05 criteria. For XP-04 it found D1 and D4, which this commit fixes.
- The acceptance is bound to the merge commit of PR #1883 after the re-check; it covers no other commit.

## Out of scope

The ADAS-side consumer of `decide_promotion` belongs to AHS-W6-01 (spec lines 308 and 752).
