# ECS-S5-16 (WB02) run, evidence and disposition record (EXE, EVD, DIS)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, ECS-S5-16 (WB02, G-IQ).
Producer record. It is not an independent audit; AUD is a separate task. It changes no product code, matrix or register and takes no Operator decision.

## DES, EXE, EVD

- DES: `PREREGISTRATION.md`, sha256 `59aab0ee3f95d6e3957641242a4f88c60a3c9fb09c7b0d8b98d7c412ad7d07fa` (`PREREGISTRATION.sha256`), commit `0878776defd7ff8bb9ac7a89efa03333b1e66db9`, pushed to `origin/ecs-s5-16-wb02-des-exe-evd-dis` before any probe ran.
- EXE: probes P0..P7 run once on revision `0878776defd7ff8bb9ac7a89efa03333b1e66db9` (`origin/development` `2a8cef17b` plus the preregistration files). No deviation from the preregistered commands.
- EVD: `RUN_MANIFEST.json` (commands by id, exit codes, results, sha256 of each log in `logs/`).

| Probe | Exit | Result |
|---|---|---|
| P0 | 0 | 66 passed, 1 skipped (vectorstore contract needs the `dev-ci-rag` extra) |
| P1 | 0 | propagation audit OK |
| P2 | 0 | 16 passed |
| P3 | 1 | no match (0 lines) |
| P4 | 0 | GAP-TEN-UNK-05: STRUCTURAL, N/A with evidence (not E2E) |
| P5 | 0 | 68 passed, 4 skipped (w6 tenant E2E gate file, lines 27 and 29: 2 + 2) |
| P6 | 0 | OD-EBH7-SCOPE-RESIDUAL OPEN; W1-PROD-DELTA RETAIN pending architectural reconciliation |
| P7 | 0 | REASONING_AND_COGNITION 0, CONTEXT_ENGINEERING 1, PLATFORM_FOUNDATION 1, ORCHESTRATION 1, SKILLS 0 |

## DIS (producer view, awaits AUD)

| Finding | Disposition | Evidence and reasoning |
|---|---|---|
| EQOA-A4-006 | EVIDENCED_NO_DEFECT | P1 exit 0 and P0 exit 0 on the run revision: the gate targets the current emitter files (`uaep_executor.py`, `trace_middleware.py`) and passes. |
| EQOA-A4-027 | EXACT_BLOCKER | The preregistered oracle is met (P2 exit 0, P3 empty for `applications/local_workspace_application/serving`). The post hoc scan S1 (not preregistered, so not an oracle result) shows `tenant_id: str = "lab"` request-model defaults in `applications/lab_application/serving/fastapi_router.py:23` and `applications/intergrax_assistant_application/serving/fastapi_router.py:17`, matching the residual noted in `EC17_W2_CAMPAIGN_B_RECEIPT.md`. Missing input: an owner decision whether these lab and assistant non-strict surfaces are accepted limitations or defects. Owner: TENANT-X owner / PROD-Q (Operator-reserved decision). Not recorded as a defect for COR until that decision. |
| EQOA-A7-009 | EXACT_BLOCKER | P4 confirms the register states STRUCTURAL N/A, not E2E; P5 shows no replayed E2E for it. Missing input: a replayed E2E or an Operator disposition. Owner: Tenant platform. |
| EQOA-A7-028 | EXACT_BLOCKER | P6: `OD-EBH7-SCOPE-RESIDUAL` OPEN and `W1-PROD-DELTA` RETAIN, both still open. Missing input: the EBH-7 Operator decision and the architectural reconciliation. Owner: EBH-7 / Operator. |
| EQOA-A7-031 | EXACT_BLOCKER | P5: 4 skips in `test_ebh_7_w6_tenant_e2e_behavioral_gates.py` (reasons: proofs run in `tenant_platform_e2e`, or need a dedicated fixture). The mapping of the four skips to EBH7-TEN-E2E-04/07/11/14 was not preregistered and is left to AUD. Missing input: routed-proof replay or an Operator EBH-7 disposition. Owner: EBH-7. |
| EQOA-A8-006 | EXACT_BLOCKER | P7: REASONING_AND_COGNITION and SKILLS state no tenant text (count 0); the single mention in each other hub file is a field, a layer label or a fairness row (`logs/P7_lines.log`), not a tenant or security rule. Missing input: a tenant/security rule section or pointer in each hub. Owner: Domain owners; PROD-Q. |

Counts: 6 findings; 1 evidenced no defect; 5 exact blockers; 0 confirmed product defects for COR; 0 unaccounted.

## Pending stages

- AUD: pending (independent verdict bound to revision `0878776defd7ff8bb9ac7a89efa03333b1e66db9`).
- COR: pending AUD. No confirmed defect at this stage; negative tests are required only if AUD confirms one (A4-027 if the owner classifies the lab surfaces as defects).
- DRV: pending AUD (revalidation if the pin moves).
- CLS: pending AUD.
