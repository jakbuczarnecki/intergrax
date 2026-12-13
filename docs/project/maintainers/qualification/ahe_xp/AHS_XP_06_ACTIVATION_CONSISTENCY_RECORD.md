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
- Restart: a pending operation whose pointer is still at the expected version is aborted and may be retried with the same identity; a pending operation whose pointer is already at the new version is committed; any other pointer state marks it superseded. Reconciliation reports whether the active version has status `active`.
- Rollback restores the previous version recorded in the pointer, retires nothing else, and is idempotent per operation identity.
- `operation_id` is optional for existing callers; ADAS consumers (AHS-W6-04) must pass it.

## Tests

`tests/unit/runtime/adaptive/test_activation_consistency.py`, each case on the in-memory and the SQLite store:

- stale expected version refused and recorded as aborted;
- repeated operation identity idempotent;
- operation identity reused with other parameters refused (negative witness);
- commit without a begun operation refused (negative witness);
- crash before the swap reconciles to the previous version and the retry succeeds, across a store restart;
- crash after the swap reconciles to committed with one active version;
- rollback restores the recorded previous version, is idempotent, and a stale rollback is refused.

## Acceptance by the AHI owner

The AHI owner must accept this record and the code at a specific commit SHA (the merge SHA of the PR that carries it). No qualification status is claimed here.

## Out of scope

- Workspace-scoped activation (`commit_workspace_apply`, `commit_workspace_rollback`) keeps its existing compare-and-set without operation identity.
- The in-memory store is a test double: its multi-step status changes are not crash-atomic. Durable crash consistency is provided by the SQLite store.
- The ADAS-side consumer (transactional activation, AHS-W6-04, and rollback verification, AHS-W6-05) is not part of this task.
