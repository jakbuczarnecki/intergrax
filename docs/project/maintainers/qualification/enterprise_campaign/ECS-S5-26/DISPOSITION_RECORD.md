# ECS-S5-26 (WB12): DIS disposition record

Stage: DIS (producer). Evidence: `EVIDENCE.md` and `evidence/` (run revision `48aaf49c113a80c5b688aac13507859d0c13ed96`, gap class G-DEF / G-DEC). Oracles: `PREREGISTRATION.md`. No pytest group failed (49 passed, 1 skipped).

## Dispositions

| Finding | Observation (manifest entry) | Disposition |
|---|---|---|
| EQOA-A3-019 PASS rows tied to certification-time SHAs | cmd 2 `a3_019`: 47 PASS rows; 19 without a bound SHA; 28 with product commits since their SHA. | `CONFIRMED_EVIDENCE_GAP` (`CONFIRMED_STALE_OR_UNBOUND_ROW_EVIDENCE`), recorded for COR. Revalidation of the 47 rows is an independent step (AUD/DRV), not done here. |
| EQOA-A4-039 two unrelated ProofReceipt models, two ProofReceiptStore definitions | cmd 2 `a4_039`: 2 `ProofReceipt` and 2 `ProofReceiptStore` definitions (paths in EVIDENCE). cmd 1 `PRC`: 6 passed. | `CONFIRMED_DEFECT` (`CONFIRMED_NAME_COLLISION`), recorded for COR, not fixed. `EXACT_BLOCKER` (G-DEF): the single receipt model owner is a reserved design decision. Missing input: receipt-model owner decision. Owner: Operator via the PROD-Q / execution-evidence owners. |
| EQOA-A4-047 scenario-facing contracts without a single semantic owner | cmd 2 `a4_047`: 15 scenario-named modules in 12 groups; no scenario readiness owner document. | `CONFIRMED_EVIDENCE_GAP` (`CONFIRMED_NO_OWNER_DOC`). `EXACT_BLOCKER` (G-DEC): the scenario contract owner is an Operator/architecture decision. Missing input: that decision. Owner: Operator / architecture owner. |
| EQOA-A5-010 DUP-X freedom not re-examined for new modules | cmd 2 `a5_010`: 168 modules added since `a7d83925`; 3 colliding public class names. cmd 1 DUP-X gates green (27 passed; semantic matrix skipped). | `CONFIRMED_EVIDENCE_GAP` (`CONFIRMED_CANDIDATE_DUPLICATES`): candidate list `GraphEdge`, `GraphNode`, `PromotionStage` for the DUP-X owner to judge; green gates do not examine new modules. `EXACT_BLOCKER`: owner judgement per candidate (owner: DUP-X). |
| EQOA-A8-020 Protocol-v2 remediation (LCI trusted tenant scope, receipt identity) planned only, untracked | cmd 2 `a8_020`: trusted tenant parameter present in both LCI adapters (that part is implemented); 5 of 6 token-optimization receipt classes have no tenant field (one is an enum-like status class, so the count is an upper bound); 0 tracking mentions in roadmap/FRZ. | `CONFIRMED_EVIDENCE_GAP` (preregistered label `CONFIRMED`): failing parts are the receipt tenant attribution and the missing tracking entry. `EXACT_BLOCKER` (G-DEC): receipt identity decisions. Missing input: Operator decision on receipt identity. Owner: Operator / Token Optimization owner. |
| EQOA-A2-031 NPSC-4.2 "FAIL retained" text vs refreshed gate | cmd 1 NPSC group: 16 passed, 0 failed. cmd 2 `a2_031`: 3 roadmap lines still record FAIL. | `CONFIRMED_DOC_DRIFT` (`CONFIRMED_TEXT_DRIFT_GATE_GREEN`): gate green, roadmap text not superseded. COR: documentation record, independent. |

Counts: 6 findings; 1 `CONFIRMED_DEFECT` (A4-039, with G-DEF blocker); 5 `CONFIRMED_EVIDENCE_GAP` or doc drift (A3-019, A4-047, A5-010, A8-020, A2-031), of which A4-047 and A8-020 carry G-DEC blockers and A5-010 an owner-judgement blocker. No regression.

## Pending stages (not produced here)

| Stage | State |
|---|---|
| AUD | done: see `V_AUD_INDEPENDENT_VERIFICATION.md` (CONFIRMED_SCOPED, bound to run revision `48aaf49c1`) |
| COR | done: see `COR_DRV_CLS_RECORD.md` section 1 (no defect corrected; no negative test due) |
| DRV | done: see `COR_DRV_CLS_RECORD.md` section 2 (re-run at `3dcc92246`, unchanged) |
| CLS | done: see `COR_DRV_CLS_RECORD.md` sections 3 and 4 |
