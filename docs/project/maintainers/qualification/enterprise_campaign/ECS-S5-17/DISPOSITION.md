# ECS-S5-17 (WB03) stage DIS, and stubs for AUD, COR, DRV, CLS

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-17 WB03 DES-EXE-EVD-DIS)

Evidence: `EVIDENCE.md` (run revision `2756394d326a7ddc61a7033ab842d0dffa38a94c`). Dispositions below are the producer's, against the preregistered oracles; they are not audited.

## DIS
| Finding | Disposition | Basis |
|---|---|---|
| EQOA-A4-026 | ALREADY_CORRECTED_VERIFIED (producer, pending AUD) | P1 oracle met: exit 0, 22 passed, both files collected (12 + 10). Verifier factory rejects unset/unknown mode; intake requires a verifier. |
| EQOA-A4-037 | ALREADY_CORRECTED_VERIFIED (producer, pending AUD) | P3 oracle met: exit 0, 31 passed, all three files collected (4 + 5 + 22), including `test_od_037_guard_human_decision_persistence.py`. |
| EQOA-A3-027 | ALREADY_CORRECTED_VERIFIED (producer, pending AUD) | P4 oracle met: exit 0, 9 passed, store-precedence pinning wiring confirmed at the run revision. |
| EQOA-A4-031 | BLOCKER (exact) | P2 oracle not met: P2B passed (2 passed), but P2A shows `uaep_executor.py:373` `if self._context_engine is not None and self._llm_adapter is not None:` with no `else` or fail-closed branch, so context assembly is silently skipped when the engine or adapter is unset. Preregistered rule: not closed whatever P2B returns. Blocker: Operator decision OD-031 (explicit fail-closed on the unset UAEP assembly path, accepting that partial hosts will stop). Owner: Operator. Unblocking input: OD-031 recorded as accepted; then COR changes `uaep_executor.py` and adds the four tests named in `EQO_OPERATOR_UNLOCK_PACKET.md` (OD-031 row). No Operator decision taken here and no product code changed. Note: the path is a product-tier edit, so COR also needs the IIAC activation check (changes under `intergrax/` after ae467c8c). |

Confirmed product defects recorded for COR: none in A4-026, A4-037, A3-027. A4-031 is a confirmed open design gap (G-DEC), awaiting OD-031.

## AUD (see V_AUD_INDEPENDENT_VERIFICATION.md)
Independent verdict bound to run revision `2756394d326a7ddc61a7033ab842d0dffa38a94c` not yet produced. To be written by a separate independent verifier; the producer does not self-audit.

## COR (see COR_DRV_CLS_RECORD.md)
A4-026, A4-037, A3-027: N/A, no defect confirmed (final only after AUD). A4-031: correction pending OD-031; negative tests required on correction.

## DRV (see COR_DRV_CLS_RECORD.md)
Revalidation required if the pin moves after AUD. Since the run, `origin/development` moved to `3f2dc796e0d253b0ec39c2f52bad8a0e918f0567` with an empty diff on code and tests.

## CLS (see COR_DRV_CLS_RECORD.md)
Area not closed. Closure needs AUD and, for A4-031, the OD-031 decision plus COR.

Superseding records: AUD in V_AUD_INDEPENDENT_VERIFICATION.md; COR, DRV, CLS in COR_DRV_CLS_RECORD.md. The stub text above is historical.
