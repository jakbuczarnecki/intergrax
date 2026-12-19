# ECS-S5-21 (WB07): DIS disposition record

Stage: DIS (producer). Evidence: `EVIDENCE.md` and `evidence/` (run revision `dda5f69752ca5635196ef65af27f6ad9818473b9`). Oracles: `PREREGISTRATION.md`.

## Dispositions

| Finding | Observation (manifest entry) | Disposition |
|---|---|---|
| EQOA-A2-043 certified surfaces changed after closure without requalification | cmd 1: decision-recovery files and `harness_01` gates 55 passed, 0 failed. cmd 2: baseline `258bbf6a` resolves; 27 commits on the named surfaces since baseline; 9 qualification documents outside campaign dossiers name the EBH-2E/2G/2H or HARNESS-W4 surfaces together with requalification. | `RECORD_PRESENT_PENDING_AUD`: gates pass at the run revision and a requalification record exists; whether those 9 documents cover the 27 post-baseline commits is judged by the independent audit (AUD), not by the producer. No defect confirmed. |
| EQOA-A2-049 P6 classifier defaults directories to canonical resume | cmd 1: prefix test 1 passed; adversarial bundle 2 passed, 1 skipped (session manifest missing). cmd 2: all 6 directory prefixes classify an uninventoried module as `G_UNCLEAR`; `auto_canonical_prefixes` is empty. | `REFUTED_AT_REV` (`REFUTED_FAIL_CLOSED`). Limitation recorded: one bundle test skipped for a missing session manifest (`TRACE_X_P6_PASS1`); the static classification probe carries the verdict. |
| EQOA-A4-034 dormant and duplicate retry-budget mechanisms | cmd 2: 5 concrete mechanisms in `intergrax/`: `RetryBudget` (fastapi_core/execution/governance/contracts.py, 1 reference outside its file), `_InlineRetryBudgetLogicalCall` (llm_adapters/_shared/resilience.py), `StepRetryBudget` (runtime/reliability/step_retry_budget.py), `_LocalRetryBudgetLogicalCall` and `LocalProviderRetryBudget` (runtime/resilience/local_provider_retry_budget.py); the last 4 have 0 product references outside their own files. | `CONFIRMED_DEFECT` (structural duplication, 4 dormant mechanisms), recorded for COR, not fixed here. Plus `EXACT_BLOCKER` (G-DEF): the one-owner design (which mechanism stays, which are removed or bound) is a reserved design decision. Missing input: owner decision. Owner: HARNESS-W4 / PROD-Q retry-budget owner via the Operator-reserved decision path. Unblocks: COR for this finding. |
| EQOA-A4-045 artifact reference vocabularies beside DurableArtifactRef without mapping | cmd 2: 19 `*ArtifactRef*` / `*ArtifactReference*` classes besides `DurableArtifactRef`, 15 without a mapping in their module or an architecture document (list in `evidence/static_results.json`). | `CONFIRMED_DEFECT` (15 unmapped vocabularies), recorded for COR, not fixed here. Plus `EXACT_BLOCKER` (G-DEF): choosing the single owner vocabulary and the mapping or retirement per class is a reserved decision. Missing input: owner decision. Owner: PDC-X D8 artifact-reference owner. Unblocks: COR for this finding. |

Counts: 4 findings; 2 `CONFIRMED_DEFECT` (each with a G-DEF exact blocker), 1 `REFUTED_AT_REV`, 1 `RECORD_PRESENT_PENDING_AUD`.

## Pending stages (not produced here)

| Stage | State |
|---|---|
| AUD | done: `V_AUD_INDEPENDENT_VERIFICATION.md` (PASS_WITH_CORRECTIONS, bound to run revision `dda5f69`) |
| COR | done: `COR_DRV_CLS_RECORD.md` (A2-049 residual fixed in tests; A2-043, A4-034, A4-045 carry exact blockers and owners) |
| DRV | done: `COR_DRV_CLS_RECORD.md` |
| CLS | done: `COR_DRV_CLS_RECORD.md` (final dispositions, eight-stage table, acceptance statement) |
