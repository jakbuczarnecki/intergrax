# AHS-XP-05 profile promotion evidence record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (task AHS-XP-05).

## Delivered

- `intergrax/runtime/adaptive/profile_promotion.py`: stage-aware mandatory evidence (`mandatory_evidence_for_stage`, `evaluate_profile_promotion`); shadow needs the base items, canary adds shadow evaluation, production adds canary evaluation.
- `ProfileEvidenceStore` / `InMemoryProfileEvidenceStore`: AHI-owned store of the bundle recorded per version and target status.
- `AdaptationExecutor` enforces the evaluator on the promotion path (previously `evaluate_profile_promotion` had no production caller):
  - `shadow` requires a complete bundle for DRAFT to SHADOW;
  - `canary` requires a complete bundle for the SHADOW to CANARY transition;
  - `apply` requires a complete production-stage bundle (including canary evaluation), also when applied from shadow.
  - No evidence store, no bundle for the version and stage, or an incomplete bundle: the call is refused with the missing items named.
- `ProfileEvidenceReferenceResolver` port: when an executor is given a resolver, every reference of a mandatory item must resolve against its owning store, otherwise `Unresolved <item> reference` is a refusal reason.

## Tests

- `tests/unit/runtime/adaptive/test_profile_promotion_evidence_xp05.py`: per-stage completeness, blank references, no cross-stage substitution.
- `tests/unit/runtime/adaptive/test_ahs_xp_04_05_promotion_enforcement.py`: shadow, canary and apply refused without evidence, incomplete production bundle refused, complete evidence applies, reference resolver refusal.

## Production status

Production cannot promote a profile until AHS-W6-02 lands. The evidence store is in memory, nothing writes to it, and the production issued-package ledger is empty, so the executor refuses every shadow, canary and apply in production wiring. This is the intended fail-closed state, not a defect.

## Residual limits

- Evidence bundles are keyed by `version_id` only (and target status); tenant scope rests on globally unique version ids.

- No store-backed resolver ships: the owning stores of rollback plan, change ticket and security evidence are outside AHI. Without a resolver, references are checked only for presence (not blank). Wiring leaves the resolver unset.
- The evidence store is in memory in application wiring (`ApplicationAdaptiveWiring.evidence_store`); who records bundles is the producer side (AHS-W6-02 consumes `attested_evidence_for_stage`).
- Tying the human decision to a stage through the XP-07 store is out of scope and belongs to AHS-W6-01.

## Owner acceptance

- The Operator, as AHI owner, gave conditional acceptance on 2026-12-13 for the case where independent verification confirms all criteria.
- The independent review of PR #1883 at 6cc434c9 met all XP-05 criteria. No XP-05 finding is open.
- The acceptance is bound to the merge commit of PR #1883, 522558f4ec453c3a52dc800a176dd391f87b921c, after the re-check; it covers no other commit.
