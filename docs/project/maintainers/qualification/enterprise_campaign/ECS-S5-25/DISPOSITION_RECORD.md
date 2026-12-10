# ECS-S5-25 (WB11): DIS disposition record

Stage: DIS (producer). Evidence: `EVIDENCE.md` and `evidence/` (run revision `ce8b857c1bcb4c6f4ed43af91a2ef53eb8cfd97d`, gap class G-IQ). Oracles: `PREREGISTRATION.md`. All pytest groups passed (254 passed, 0 failed, 2 skipped).

## Dispositions

| Finding | Observation (manifest entry) | Disposition |
|---|---|---|
| EQOA-A6-007 CHANGED-SINCE not fail-closed for a new package | cmd 2 `a6_007`: the synthetic new product package path is returned as unmapped (default-deny). cmd 1: ent-audit files passed. | `REFUTED_AT_REV` (`REFUTED_DEFAULT_DENY`). |
| EQOA-A7-037 skip/xfail markers outside the EBH-7 register | cmd 2 `a7_037`: 150 markers in 121 files; 0 reasonless; 118 files outside the register `_ebh7_skip_disposition_register.py`. | `CONFIRMED_EVIDENCE_GAP` (preregistered label `CONFIRMED`): the reasonless part is refuted (0), the register-coverage part is confirmed (118 of 121 files). Recorded for COR: a repo-wide disposition register. Exact blocker for COR: owner decision whether markers with a reason need register rows (owner: EBH-7 skip-register owner). |
| EQOA-A1-008 FRZ rows never name the roadmap-linked stages | cmd 2 `a1_008`: 225 FRZ rows; the 8 stage ids (EBH-2E, EBH-2F, EBH-2F-R1, EBH-2F-R1-R1, EBH-2F-R2, EBH-2G-R2-R2, GOV-X1-FINAL, GOV-X1-GR10) each name 0 rows as a whole token. | `CONFIRMED_EVIDENCE_GAP` (`CONFIRMED_NOT_TRACEABLE`). `EXACT_BLOCKER`: whether the matrix uses another key for these stages is an owner judgement. Missing input: owner mapping of FRZ rows to the 8 stages. Owner: ARCH-FREEZE acceptance-matrix owner. |
| EQOA-A1-012 COMPAT-X-R5 closure rests on one gate | cmd 1 group R5: 37 + 5 passed, 0 failed. | `REFUTED_AT_REV` (`GATE_HOLDS_AT_REV`). The accepted scoped limitation (breadth, full suite not run) is an Operator item, D-2; none is accepted here. |
| EQOA-A1-015 PROD-Q-P0 replay rests on an untracked log; P2/P3 not replayed | cmd 1 groups P0 (133 passed, 2 skipped) and P23 (10 passed), run at an identified revision with in-tree junit and manifest. | `REFUTED_AT_REV` (`REPLAY_GREEN_AT_REV`): the in-tree replay record now exists; the historical log stays untracked. |
| EQOA-A2-023 P0/P2/P3 B6 closures lack independent exact-SHA audit | cmd 1 groups P0 and P23 green at `ce8b857c1`. | `EXACT_BLOCKER` (`REPLAYED_INDEPENDENCE_PENDING_AUD`): a producer cannot supply independence. Missing input: independent exact-SHA verdict. Owner: AUD stage verifier. |
| EQOA-A2-024 P0 closed-world inventory gate not replayed | cmd 1 group P0: 133 passed, 0 failed, 2 skipped (Windows process-group tests). | `REFUTED_AT_REV`: gate replayed green at the run revision; limitation: 2 platform skips in `test_prod_q_p0_integrity.py`. |
| EQOA-A2-051 COMPAT-X-R2-P0-R2 accepted with 47 failures, no later disposition | cmd 1 group R2: 49 passed, 0 failed. cmd 2 `a2_051`: 9 tracked known-red register files exist; 0 roadmap lines link the 47 figure to COMPAT-X-R2-P0-R2. | `REGISTER_PRESENT_PENDING_AUD`: R2 gates are green at the run revision and registers exist, but the 47 historical failures are not individually re-run and no roadmap line records their disposition. `EXACT_BLOCKER`: the known-red accounting owner's root-cause classification of the 47. Owner: known-red register owner. |
| EQOA-A7-003 FRZ-DEBT-04/05 prove "no new" rows, not a zero inventory | cmd 2 `a7_003`: the reconciliation document exists; DG-001, DG-002 and OPEN-BP-01 are not named in it. | `CONFIRMED_EVIDENCE_GAP` (`CONFIRMED_INVENTORY_GAP`), recorded for COR: add the 3 entries to the reconciliation or record why they are excluded. |
| EQOA-A7-007 zero-PROHIBITED / zero-duplicate counts pinned to pre-baseline heads | cmd 2 `a7_007`: pins resolve; product files changed since pins: `202239f7` 1262, `8245b747` 1257, `a2ed11f0` 1257. cmd 1 group DUP: 2 passed. | `CONFIRMED_EVIDENCE_GAP` (`CONFIRMED_PINS_STALE`): a green DUP run does not re-derive the register counts. `EXACT_BLOCKER`: re-derivation of the PROHIBITED and duplicate registers at the run revision. Owner: the registers' owner (EBH-7 / GOV-X1). |

Counts: 10 findings; 4 `REFUTED_AT_REV` (A6-007, A1-012, A1-015, A2-024); 4 `CONFIRMED_EVIDENCE_GAP` (A7-037, A1-008, A7-003, A7-007); 2 `EXACT_BLOCKER` primary (A2-023 independence, A2-051 known-red classification). No product defect confirmed, no regression.

## Pending stages (not produced here)

| Stage | State |
|---|---|
| AUD | done: `V_AUD_INDEPENDENT_VERIFICATION.md` (CONFIRMED_SCOPED, bound to run revision `ce8b857c1`) |
| COR | done: see `COR_DRV_CLS_RECORD.md` section 1 (corrected A6-007 and A2-051 oracles with negative tests; dispositions of A1-012, A1-015, A2-051 corrected by appended rows; the other findings keep an owner and exact blocker) |
| DRV | done: see `COR_DRV_CLS_RECORD.md` section 3 |
| CLS | done: see `COR_DRV_CLS_RECORD.md` sections 4 and 5 |
