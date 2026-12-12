# ECS-S5-16 (WB02) independent V-AUD verification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, instance ECS-S5-16, stage AUD only.
Auditor: independent of the producer run (PR 1487, head `e8fc49ee3fc95f19fa5ea0f434a809f9e3f2b4fc`). No product code, matrix or register is changed; no Operator decision is taken.

## 1. Preregistration integrity

- `sha256sum PREREGISTRATION.md` at commit `0878776defd7ff8bb9ac7a89efa03333b1e66db9` = `59aab0ee3f95d6e3957641242a4f88c60a3c9fb09c7b0d8b98d7c412ad7d07fa`; equals `PREREGISTRATION.sha256` and `RUN_MANIFEST.json`. MATCH.
- Order: `0878776de` (DES, 2026-12-10 18:36:55 +0100, adds only the two preregistration files) is the parent-side ancestor of `e8fc49ee3` (EXE/EVD/DIS, logs and manifest, 18:45:49 +0100); `git merge-base --is-ancestor` exit 0. The preregistration predates the logs. PASS.
- The manifest lists no deviations; the re-run used the preregistered commands verbatim.

## 2. Revision binding and re-run

Detached checkout of `0878776de` in the auditor worktree, each command run once, one pytest at a time, no `-n`. Log digests are not comparable (pytest prints wall-clock time, log files carry timings); exit codes and result lines are compared.

| Probe | Producer exit / result | Auditor exit / result | Match |
|---|---|---|---|
| P0 | 0 / 66 passed, 1 skipped | 0 / 66 passed, 1 skipped (vectorstore contract needs `dev-ci-rag` extra) | yes |
| P1 | 0 / audit OK | 0 / `runtime event tenant propagation audit: OK` | yes |
| P2 | 0 / 16 passed | 0 / 16 passed | yes |
| P3 | 1 / empty | 1 / empty | yes (empty output equals digest `e3b0c442...b855`) |
| P4 | 0 / 1 line | 0 / `GAP-TEN-UNK-05 ... STRUCTURAL - N/A with evidence (not E2E)` (register line 5) | yes |
| P5 | 0 / 68 passed, 4 skipped | 0 / 68 passed, 4 skipped; skip lines identical to the producer log | yes |
| P6 | 0 / OPEN, RETAIN | 0 / `OD-EBH7-SCOPE-RESIDUAL` OPEN (line 14), `W1-PROD-DELTA` RETAIN (line 9), note on line 3 states neither is waived or closed | yes |
| P7 | 0 / 0,1,1,1,0 | 0 / REASONING_AND_COGNITION 0, CONTEXT_ENGINEERING 1, PLATFORM_FOUNDATION 1, ORCHESTRATION 1, SKILLS 0 | yes |

Read at disposition (P7 lines, re-derived): CONTEXT_ENGINEERING.md:592 `tenant_id: str` (a field), PLATFORM_FOUNDATION.md:238 "HTTP/CLI serving layer (routes, auth, tenant config)" (layer label), ORCHESTRATION.md:250 "Tenant / host concurrency" fairness row. None is a tenant or security rule.

## 3. Per-finding verdict

| Finding | Producer disposition | Verdict | Basis |
|---|---|---|---|
| EQOA-A4-006 | EVIDENCED_NO_DEFECT | CONFIRMED | P1 and P0 exit 0 reproduced; hypothesis (gate broken) not reproduced. |
| EQOA-A4-027 | EXACT_BLOCKER | CONFIRMED_SCOPED | Oracle met on the preregistered scope (P2 exit 0, P3 empty for `local_workspace_application/serving`). Post hoc scan at the run revision reproduces `tenant_id: str = "lab"` in `applications/lab_application/serving/fastapi_router.py:23` and `applications/intergrax_assistant_application/serving/fastapi_router.py:17`. The auditor also finds the same default in `applications/poc_template_application/serving/fastapi_router.py:17`, `applications/lab_application/host/tool_wiring.py:105` (`tenant_id="lab"`) and `applications/lab_application/mcp/server.py:35` (`default_tenant_id="lab"`), which the producer disposition does not name. Blocker names the missing input (owner decision: accepted limitation or defect for lab/assistant non-strict surfaces) and owner (TENANT-X owner / PROD-Q). The input is Operator-reserved, so no defect is confirmed for COR; the owner decision must cover all five sites. |
| EQOA-A7-009 | EXACT_BLOCKER | CONFIRMED | P4 states STRUCTURAL N/A, not E2E; P5 contains no replayed E2E for GAP-TEN-UNK-05. Missing input (replayed E2E or Operator disposition) and owner (Tenant platform) are exact. Not a product defect. |
| EQOA-A7-028 | EXACT_BLOCKER | CONFIRMED | `OD-EBH7-SCOPE-RESIDUAL` OPEN and `W1-PROD-DELTA` RETAIN reproduced; the currency note explicitly does not close them. Missing input: EBH-7 Operator decision and architectural reconciliation; owner EBH-7 / Operator. |
| EQOA-A7-031 | EXACT_BLOCKER | CONFIRMED | Four skips in `tests/qualification/ebh_7/test_ebh_7_w6_tenant_e2e_behavioral_gates.py` (parametrized `test_ebh7_w6_tenant_e2e_executes_registered_proof`, progress dots 4, 7, 11, 14 in scenario order): EBH7-TEN-E2E-04 and EBH7-TEN-E2E-11 (line 27, async/governed_execution proofs, "run in tenant_platform_e2e module"); EBH7-TEN-E2E-07 and EBH7-TEN-E2E-14 (line 29, `proof_needs_tmp_path=True` in `_tenant_e2e_scenarios.py` lines 145 and 217, "run in dedicated fixture test"). Mapping derived from the skip conditions in the test source and `_tenant_e2e_scenarios.py` plus the dot positions; not from the `-rs` output, which prints no IDs. 07 has a dedicated test in the same file (`test_ebh7_w6_tenant_e2e_scenario_07_durable_cross_tenant`, passing), so its skip is a duplicate-run skip. 04, 11 and 14 rest on equivalents in `tenant_platform_e2e` that this probe did not re-execute. Missing input: routed-proof replay or Operator EBH-7 disposition; owner EBH-7. |
| EQOA-A8-006 | EXACT_BLOCKER | CONFIRMED | Two hubs have no tenant text; three have a single out-of-scope mention (above). Missing input: a tenant/security rule section or pointer per hub; owner Domain owners; PROD-Q. |

Counts: 6 findings; 4 CONFIRMED, 1 CONFIRMED_SCOPED, 0 REFUTED; 1 evidenced no defect, 5 exact blockers, 0 product defects confirmed.

## 4. Overall verdict

CONFIRMED (the producer dispositions stand, bound to run revision `0878776de`). A4-027 is CONFIRMED_SCOPED: its blocker is exact but understates the residual sites (five, not two).

## 5. Next stages

- COR: no defect is confirmed, so no correction or negative test is due. COR is N/A with this evidence for A4-006, A7-009, A7-028, A7-031, A8-006 (evidence deficiencies or retained Operator items, not product defects). A4-027 stays blocked on the TENANT-X owner / PROD-Q decision; COR starts only if that decision classifies a site as a defect, and then covers all five sites.
- DRV: `origin/development` is now `e693f17fe` (was `2a8cef17b` at the run base; `3f2dc796e` in between). `git diff --stat 0878776de origin/development` over every probed path (the four test sets and `check_runtime_event_tenant_propagation.py`, `local_workspace_application/serving`, `EBH_7_GAP_REGISTER.md`, `EBH_7_OPERATOR_DECISION_REGISTER.md`, `tests/qualification/ebh_7`, the five hub documents) is empty: no probed path changed. Product trees did change (`intergrax/contracts/evaluation_contracts.py`, `intergrax/llm_adapters/providers/ollama_adapter.py`, `intergrax/runtime/events/schema_guard.py`, one architecture admission module; 66 insertions, 12 deletions). `schema_guard.py` is in the runtime events package that P1 and P0 exercise indirectly, so DRV should re-run P1 and P0 at the final pin; P2..P7 need no re-run unless their inputs change.
- CLS: may close A4-006 as no defect. A7-009, A7-028, A7-031, A8-006 and A4-027 remain open as exact blockers (owners above); none is closable by this task, and none is an accepted limitation until the Operator decides.
