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

## Acceptance by the AHI owner

The AHI owner must accept this record and the code at a specific commit SHA (the merge SHA of the PR that carries these fixes). Acceptance covers the port, the fail-closed behavior and the tests above. No qualification status is claimed here.

## Out of scope

The ADAS-side consumer of `decide_promotion` belongs to AHS-W6-01 (spec lines 308 and 752).
