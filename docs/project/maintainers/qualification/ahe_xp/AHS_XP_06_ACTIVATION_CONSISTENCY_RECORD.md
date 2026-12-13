# AHS-XP-06 activation consistency record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (task AHS-XP-06, goal near line 331). Builds on the AHS-XP-04 promotion authority (`AHS_XP_04_PROMOTION_AUTHORITY_RECORD.md`).

## Delivered port

- `intergrax/runtime/adaptive/activation_consistency.py` defines the activation operation record (operation identity, kind, scope, expected and new version, state, result), the conflict error and the restart reconciliation rule.
- `AdaptationExecutor.apply(..., operation_id=...)` and `AdaptationExecutor.rollback(..., operation_id=...)` are the ADAS-facing port. They run after the AHS-XP-04 authority checks; `apply` still requires a verified `PromotionDecision`.
- `AdaptationExecutor.reconcile_activations()` is the restart entry point.
- `AdaptiveProfileMutationStore` (protocol, in-memory and SQLite implementations) gained `begin_activation`, `get_activation`, `reconcile_activations` and an `operation_id` argument on `commit_apply` and `commit_rollback`. The SQLite store keeps operations in table `profile_activation_operations` of the adaptive profile database; no new construction site exists, the existing wiring owns the store.

## Behavior

- Stage 1 records the operation as pending. Stage 2 swaps the pointer and marks the operation committed in one `BEGIN IMMEDIATE` transaction, so a swap never lacks its record.
- Compare-and-set: a stale `expected_active_version_id` is refused (`ProfileActivePointerConflictError`), the pointer and version statuses stay unchanged, and the operation is recorded as aborted.
- Idempotency: the same operation identity with the same parameters returns the recorded result without a second mutation. The same identity with different parameters, or a commit for an operation that was never begun, raises `ActivationOperationConflictError` (fail closed).
- Restart: a pending operation whose pointer is still at the expected version is aborted and may be retried with the same identity; any other pointer state marks it superseded. Only the in-memory test double commits a pending operation whose pointer is already at the recorded new version; on SQLite a pending operation is never committed by reconciliation (see Reconciliation below). Reconciliation reports `consistent=False` when the active version does not have status `active`, for aborted and committed outcomes alike; the composition point logs such a report at error level.
- Rollback restores the previous version recorded in the pointer, retires nothing else, and is idempotent per operation identity.
- `operation_id` is optional for existing callers of the executor. The governed AHI path always passes it: `RuntimeArchitectureGovernanceBridge.apply_approved` and `rollback_profile` derive `<tenant_id>/apply/<mutation_id>` and `<tenant_id>/rollback/<mutation_id>`. A repeat of a committed mutation keeps its recorded expected (and rollback target) version, so it replays instead of conflicting.
- A rollback records its target version at begin and refuses to run when the pointer's previous version is no longer that target.
- A committed operation replays before promotion is re-decided (`AdaptationExecutor.apply`), so a replay is a pure read of the record.
- Reconciliation: the pointer must be at the recorded new version, reached from the expected one, to count as committed. On the SQLite store the swap and the record are one transaction, so a pending operation is always aborted (or superseded); only the in-memory test double infers a swap from the pointer. A rollback that crashed and was followed by another activation is never reconciled as committed.
- `adaptive_wiring.wire_adaptive_profile`, the composition point that builds the SQLite stores and the executor, calls `reconcile_activations()` at start.
- A failed `BEGIN IMMEDIATE` no longer issues a `ROLLBACK` that masks the original error. A failed write of an abort record is logged, not swallowed silently.

## Tests

`tests/unit/runtime/adaptive/test_activation_consistency.py`, each case on the in-memory and the SQLite store:

- stale expected version refused and recorded as aborted;
- repeated operation identity idempotent;
- operation identity reused with other parameters refused (negative witness);
- commit without a begun operation refused (negative witness);
- crash before the swap reconciles to the previous version and the retry succeeds, across a store restart;
- crash after the swap reconciles to committed with one active version;
- rollback restores the recorded previous version, is idempotent, and a stale rollback is refused;
- a crashed rollback reconciles as aborted, and one superseded by a later apply (v2 to v3) is never committed; a changed rollback target is refused;
- a committed apply replays without re-deciding promotion; two threads on separate connections activating from the same expected version produce one winner and one recorded abort;
- `test_activation_consistency_governed_path.py`: the governed bridge records and replays apply and rollback by mutation id; `wire_adaptive_profile` uses the SQLite store and reconciles a pending operation at start.

The in-memory cases also run in `test_activation_consistency_inmemory.py` (no SQLite, no threading, no `no_ci`) so CI guards the invariants. The SQLite and threaded tests carry `no_ci` like the other AHI executor tests: SQLite and threading are excluded from the CI gate selection (`scripts/ci/check_ci_gate_test_purity.py`), so they run in the targeted pre-push runs only.

## Residual limits

- Startup reconciliation is not scoped to a tenant and does not guard against operations still in flight in another process: a pending operation of a live process could be marked aborted. The activation commit then fails closed (its retry re-arms the record), so no inconsistent version results.

- Test-double limitation: the `RegisteringLedger` in `tests/unit/runtime/adaptive/promotion_support.py` ignores tenant and task class when it answers `get_issued`, so these tests do not prove issuance scoping. The production ledger (`ProposalStoreIssuedLedger`) is tested separately in the AHS-XP-04/05 tests.
- Only a committed operation replays. A retry of an aborted or pending operation passes the full promotion, issued-package and evidence checks again (test `test_retry_of_uncommitted_operation_with_bad_package_is_refused_not_replayed`).

## Acceptance by the AHI owner

The AHI owner must accept this record and the code at a specific commit SHA (the merge SHA of the PR that carries it). No qualification status is claimed here.

## Out of scope

- Assigned to AHS-W6-04 (activation consumer in ADAS-facing promotion): workspace-scoped activation (`commit_workspace_apply`, `commit_workspace_rollback`) and the tenant rollback called from `agent_design_search/promotion_bridge.py` (`commit_rollback`, `commit_workspace_apply`, `commit_workspace_rollback`) keep their compare-and-set without operation records until that task routes them through `operation_id`. This record claims no operation identity for them.
- The in-memory store is a test double: its multi-step status changes are not crash-atomic. Durable crash consistency is provided by the SQLite store.
- The ADAS-side consumer (transactional activation, AHS-W6-04, and rollback verification, AHS-W6-05) is not part of this task.

## Owner acceptance

- The Operator, as AHI owner, gave conditional acceptance on 2026-12-13, subject to independent verification.
- The independent re-review of PR #1885 at 76daa04c7 met criteria 1 to 4 with no blocking defects; the follow-up commit on that branch fixes its LOW findings.
- The acceptance is bound to the merge commit of PR #1885, bd0bc6b371e154d108de6f243f1756ef114afd19.
- The `promotion_bridge` paths (workspace activation and tenant rollback in `agent_design_search/promotion_bridge.py`) are AHS-W6-04 scope.
