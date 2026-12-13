# ECS-S5-36 - EQOA-A5-007 disposition

Contract C-DSP (one disposition per item, section 1.8). Specification:
`docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (task ECS-S5-36).
The independent verdict is `INDEPENDENT_VERDICT.md` (written by another session; not edited here). The findings
register, the roadmap and the specification are not edited by this change.

## Disposition: completed requalification (scoped)

**Scope, stated exactly:** the ROADMAP-REPLAY-X counters, recomputed by the gate (`all_counters()`) on the identified
revision `7b85af7aea8b54cb4e2b24cfb9b922cab2ccc607`, exit 0, all six values 0, with the six replay-x test files green
(82 passed). Nothing more. It is not a claim about any other revision, about replay of the window, or about FCS.

## Check against the finding text

EQOA-A5-007 (`campaign_a/findings/FINDINGS.jsonl`, register `FINDINGS_REGISTER.md` line 26; next action REQUALIFY):
the stage's own closure counters were non-zero at the audit baseline
(`historical_evidence_invalidated_by_later_changes = 2`, and `vendor_neutrality_replay_failures = 1` found by the
corrective loop). The finding's recommendation: extend the disposition SSOT, "or re-run ROADMAP-REPLAY-X at the
integrated baseline and re-pin". The finding asks that the counters, which the stage asserted zero, be shown zero
again by an executed run. ECS-S2-03 re-pinned the base (`4cc2afcb9`); this item recomputes both named counters and the
other four at `7b85af7ae` with exit 0 and preserved logs. That settles what the finding states. It does not settle
the wider closure condition of register row EDER-F-0163 (counters 0 at FCS, independent acceptance, roadmap text
corrected); those are not part of the finding text and are recorded as exact blockers in
`A5_007_EXACT_BLOCKERS.md`, which is not a disposition and not a pass.

## Limits of the disposition (disclosures)

1. The zero holds only at `7b85af7ae`. On later `development` (`16533be31`) the production-delta counter is expected
   non-zero (one unscoped path, `b7cc95a8b`; confirmed by the independent verifier on `609ff979b`).
2. Zero means no new unscoped production delta since the re-pin base `4cc2afcb9`. It is not a replay: 951 of the 962
   window paths have no evidence and none has a replay PASS.
3. `unresolved_replay_blockers` is computed over 0 register rows (`denominator = register_rows=0`); its 0 is vacuous.
4. The window-coverage rule has no ancestry condition: a record's bound commit need not be an ancestor of the run
   revision (three bound commits are off its ancestry; they carry five evidence entries); equal bytes make this harmless for the stated rule only.
   "Covered" rows keep class UNKNOWN; covered is bookkeeping, not a class or a replay.

## What the independent verifier decides

Whether this single disposition, with the scope above, is valid for A5-007. The verdict recorded in
`INDEPENDENT_VERDICT.md` on the earlier wording is FAIL; a re-verdict is for another session.
