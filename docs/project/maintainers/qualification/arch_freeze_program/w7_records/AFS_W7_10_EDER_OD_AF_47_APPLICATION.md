# AFS-W7-10 - application of OD-AF-47 ruling 6 to the EDER register

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10).

Ruling: `OD-AF-47` (`docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`, published separately), cited by each edited row at commit `51f6d4469d4b19a06bb671611daa17a1edb2c15c`. M3 = `026479a835588a281517cf302e390e6770b725bc`. The product, application, agent and test trees of the working HEAD are identical to M3.

This record changes no status, disposition, lifecycle state, closure condition, reopen condition, audit binding or acceptance record. Nothing is marked fixed or closed. Publication of this record is not evidence.

## Edited rows (50: 40 text corrections, 10 limitations)

Each row changes `residual_risk` and gains `operator_ruling_ref`. The older scope text in `exception_scope_ref` is left as recorded; `residual_risk` is the corrected text.

| Row | Subject | Change | Source checked |
|---|---|---|---|
| EDER-D-0327 | F02-09 S2b immediate in-process reopen NOT PROVEN (DIM13/DIM14 debt) | corrected text replaces residual_risk | AFS_PRD05_HOOK_DURABILITY_S2B_RECORD.md section 2; AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence |
| EDER-D-0633 | DUPX-F-COMPAT-R3-FENCE: COMPAT-R3 bypass ratified as lab-only fenced residual (DUP-08/09, Major) | corrected text added as residual_risk | DUP_X_FINDINGS_REGISTER.md, DUP_X_OPERATOR_DECISION_REGISTER.md, DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md (no DUP-X run located at M3) |
| EDER-D-0634 | DUPX-CAND-02: registry_v2 projection - see delta dossier (DUP-03, DUP-13) | corrected text added as residual_risk | DUP_X_FINDINGS_REGISTER.md, DUP_X_OPERATOR_DECISION_REGISTER.md, DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md (no DUP-X run located at M3) |
| EDER-D-0635 | DUPX-CAND-03: CANONICAL Class D - caller matrix (DUP-10) | corrected text added as residual_risk | DUP_X_FINDINGS_REGISTER.md, DUP_X_OPERATOR_DECISION_REGISTER.md, DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md (no DUP-X run located at M3) |
| EDER-D-0636 | DUPX-CAND-04: Harness projection - delta dossier (DUP-03, DUP-11, DUP-14) | corrected text added as residual_risk | DUP_X_FINDINGS_REGISTER.md, DUP_X_OPERATOR_DECISION_REGISTER.md, DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md (no DUP-X run located at M3) |
| EDER-D-0637 | DUPX-CAND-06: context dedup wrapper - delta dossier (DUP-01, DUP-05) | corrected text added as residual_risk | DUP_X_FINDINGS_REGISTER.md, DUP_X_OPERATOR_DECISION_REGISTER.md, DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md (no DUP-X run located at M3) |
| EDER-D-0638 | DUPX-CAND-09: DISTINCT observability export routing - delta dossier (DUP-10, DUP-12) | corrected text added as residual_risk | DUP_X_FINDINGS_REGISTER.md, DUP_X_OPERATOR_DECISION_REGISTER.md, DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md (no DUP-X run located at M3) |
| EDER-D-0639 | DUPX-CAND-13: Ephemeral store - delta dossier (DUP-01) | corrected text added as residual_risk | DUP_X_FINDINGS_REGISTER.md, DUP_X_OPERATOR_DECISION_REGISTER.md, DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md (no DUP-X run located at M3) |
| EDER-D-0640 | DUPX-CAND-15: COMPAT-R3 lab-only (DUP-08, DUP-09) | corrected text added as residual_risk | DUP_X_FINDINGS_REGISTER.md, DUP_X_OPERATOR_DECISION_REGISTER.md, DUP_X_OD_DUPX_08_CLOSURE_SIGNATURE_RECORD.md (no DUP-X run located at M3) |
| EDER-F-0069 | PRE-ENT W6 cross-audit evidence is uncommitted local scratch; SKILL-X blocker G-SKILL conflicts with roadmap closure | corrected text replaces residual_risk | PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md scoped rulings (DP-44) |
| EDER-F-0096 | Tier-2 agent-registry bypass gate was already violated at the CTRL-X, GOV-X2 and HARNESS-FINAL certified SHAs (9 non-test agents/* files); no qualification record covers the gate | corrected text replaces residual_risk | PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md (EQOA-A3-016); gate run locally |
| EDER-F-0220 | Five execution-path domains have no roadmap stage, no FRZ family and no control plane of their own | corrected text replaces residual_risk | PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md (EQOA-A8-004) |
| EDER-F-0229 | Domain docs claim implementation/qualification maturity without a roadmap stage or FRZ link (uncertified self-claims) | corrected text replaces residual_risk | the row's own title and closure_condition |
| EDER-D-0011 | FIND-FORMAL-B6: ARCH-FREEZE blocked (FRZ-EVOL; FRZ-AUD; FRZ-FRZ-11) | corrected text replaces residual_risk | tracked OD_ENT_01.json; ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md |
| EDER-D-0012 | FIND-ACCEPTED-BASELINE: FREEZE blocked (FRZ-FRZ-13) | corrected text replaces residual_risk | tracked OD_ENT_01.json; ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md |
| EDER-D-0231 | FRZ-EVOL-07 promoted qualification-layer only (LIM-05) | corrected text replaces residual_risk | ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md; EVOL_X_CLOSURE_EVIDENCE_INDEX.md (LIM-05) |
| EDER-F-0007 | IIAC policy activation is not IN_FORCE at BASELINE_SHA: 71 ACT-N11 product paths changed after the audited SHA | corrected text replaces residual_risk | verify_iiac_policy_activation.py --require-in-force run locally |
| EDER-F-0163 | ROADMAP-REPLAY-X own invalidation counter is non-zero at baseline: unscoped product delta since the DUP-X pin | corrected text replaces residual_risk | AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence |
| EDER-D-0103 | REQ-MCP-S-02: No enable/disable exposure policy | corrected text replaces residual_risk | AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence; test_mcp_server_x_p7_l2_composition_exposure.py |
| EDER-D-0469 | No table or ledger row; bare ID never appears in the qualification record | corrected text replaces residual_risk | PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md ledger row CONFIG-X-FINAL |
| EDER-D-0047 | FRZ-SEC-04: Operator production profiles (DIM6/DIM17) - Path B live-scoped (checklist L66). | corrected text replaces residual_risk | ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md |
| EDER-D-0100 | REQ-MCP-P-02: Negotiation deferred to FastMCP single transport | corrected text added as residual_risk | MCP_SERVER_X_GAP_REGISTER.md |
| EDER-D-0108 | REQ-MCP-O-01: No separate MCP readiness probe | corrected text added as residual_risk | MCP_SERVER_X_GAP_REGISTER.md |
| EDER-D-0650 | REQ-MCP-P-04: Reference cancel/disconnect/unknown on P5 batch | corrected text added as residual_risk | PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md (DP-45); AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence |
| EDER-D-0720 | Parent reconciliation of child results | corrected text added as residual_risk | the row's own title and closure_condition |
| EDER-D-0721 | Child verification belongs to child batches | corrected text added as residual_risk | the row's own title and closure_condition |
| EDER-D-0743 | Closed-world scope only; FRZ-CFG-05 is not a global literal/secret audit | corrected text added as residual_risk | the row's own title and closure_condition |
| EDER-D-0758 | Acceptance conditional on QUAL-X regularisation (OD-ROUTE-DS5); void if QUAL-X audit reopened | corrected text added as residual_risk | the row's own title and closure_condition |
| EDER-D-0783 | Campaign process closure only; ALL_PRE_ENT_PREDECESSORS_INDEPENDENTLY_CERTIFIED not claimed | corrected text added as residual_risk | the row's own title and closure_condition |
| EDER-F-0097 | HARNESS-FINAL: FRZ-HRN-08 'no PARTIAL/GAP remains' is contradicted by the record's own scorecard row U and CE-02 debt; FRZ-HRN-03..07 rest on prose matrices without a SHA in the row | corrected text added as residual_risk | AFS_W7_D1_HARNESS_FINAL_RECORDS.md |
| EDER-D-0750 | 47 failed / 1633 passed targeted run at R2-P0-R2 never dispositioned | corrected text added as residual_risk | AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence |
| EDER-D-0527 | 7+1 failing tests not classified in own record | corrected text replaces residual_risk | HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md |
| EDER-F-0075 | W7/W8/SCHED-01 closed with unclassified or unowned failing gates: 7 failed tenant/identity tests and 1 failed GR6 test absent from W7 unresolved table; npsc42 allowlist failure handed to HARNESS-FINAL, which never mentions it | corrected text added as residual_risk | HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md; the row's own title and closure_condition |
| EDER-D-0746 | Surface changed after fac9a43f (llm_provider_registry, integrations, config_x tests re-edited) | corrected text added as residual_risk | AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence |
| EDER-D-0764 | 67 passed/1 skipped is historical at 33ecf19cc; suite and matrix changed after the pin | corrected text added as residual_risk | AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md |
| EDER-D-0765 | OD-EBH5-03/05/06 remain OPEN/RECOMMENDED/TRACKED at baseline | corrected text added as residual_risk | EBH_5_OPERATOR_DECISION_REGISTER.md |
| EDER-D-0318 | separate hook_error/hook_timeout durable proof = debt | corrected text replaces residual_risk | AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence |
| EDER-D-0658 | Retrieval-poisoning filter consumed on both paths; RAG service fallback is fail-open (False when profile absent) | corrected text added as residual_risk | AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence; PDC_GAP_REGISTER.md |
| EDER-D-0659 | Lease/fencing proven across processes (today: two schedulers in one process) | corrected text added as residual_risk | AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence; PDC_GAP_REGISTER.md |
| EDER-D-0040 | GAP-LOCAL-UNTRACKED: keep exports/, platform_proofs/test_*, .cursor/plans/ out of commits | corrected text added as residual_risk | git ls-files and .gitignore |
| EDER-D-0296 | P09-B tracked freeze debt (HTTP duplicate-POST cardinality, exactly-once, etc.) | limitation text replaces residual_risk | W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md section 3; S2b record section 3 |
| EDER-D-0325 | F02-09 S2b / DIM13-14 debt; DIM18 AST debt; P09-B debt; OP-01..04; IMPL-01; cross-process SQLite | limitation text replaces residual_risk | the row's own title and closure_condition; S2b record; OD-AF-26 (SQLite single writer) |
| EDER-D-0289 | Excluded: unqualified entrypoints, live DR, non-hosted degraded=null | limitation text replaces residual_risk | the row's own title and closure_condition |
| EDER-D-0287 | Excluded: unqualified entrypoints, live DR, non-hosted degraded=null, global terminal census, HOST-DIAG-3 default, integrated overload E2E, P3-ENV-01 | limitation text replaces residual_risk | the row's own title and closure_condition; DG_001A_HOSTED_DEFAULT_HOST_DIAG_3_QUALIFICATION.md |
| EDER-D-0282 | unproven entrypoints / legacy CREATE / global bypass census not certified | limitation text replaces residual_risk | the row's own title and closure_condition; W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md section 2 |
| EDER-D-0297 | DIM6/DIM17/IMPL-01 mandatory dependencies OPEN | limitation text replaces residual_risk | search for callers of compose_history_continuity_authority; W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md section 2 |
| EDER-D-0342 | IMPL-01, R7-Q, PROD-Q open | limitation text replaces residual_risk | search for callers of compose_history_continuity_authority; W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md section 2 |
| EDER-D-0349 | D03-B, D03-C, IMPL-01, R7-Q, PROD-Q blocked | limitation text replaces residual_risk | search for callers of compose_history_continuity_authority; W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md section 2 |
| EDER-D-0747 | 3 pre-existing pyright errors on execution_bound_integration_resolution.py accepted as out of scope | limitation text added as residual_risk | local pyright run on the file |
| EDER-F-0128 | Silent vendor/backend defaults when unconfigured: embedding provider -> ollama, vector store -> in-memory, notification backend -> log (invalid value also -> log); CONFIG-X scan has a blind spot for vendor-slug defaults | limitation text replaces residual_risk | selector and LLM profile code at M3; AFS_W7_05_M3_RUN_INDEX.md and AFS_W7_05_M3_evidence |

## Rows that need evidence (no status change)

Basis: [`AFS_W7_10_EDER_GROUP_B_EVIDENCE_M3.md`](AFS_W7_10_EDER_GROUP_B_EVIDENCE_M3.md) and each row's `closure_condition`.

| Row | Evidence at M3 | Ready for an independent reviewer to confirm closure | Still short of |
|---|---|---|---|
| EDER-D-0736 | 15 passed, JUnit and test ids committed | Yes, test evidence is complete | The CTRL-X roadmap row does not cite the result yet; the closing change must add it |
| EDER-D-0362 | 23 passed | Test evidence only; the reviewer also serves the required independent audit | An AFS-W7-15 record of the closing evidence |
| EDER-D-0774 | tests/qualification/evol_x 292 passed | No | A re-audit or delta audit at the current SHA, or a roadmap row bound to TES 3c4a641b plus the delta manifest with the changed paths listed |
| EDER-D-0278 | 35 passed, 2 skipped | No | POSIX/Windows descendant evidence; AFS-W7-17 record |
| EDER-F-0092 | 8 passed | No | AFS-W7-06 inventory, 12/12 confirmed; independent audit |
| EDER-D-0107 | 22 and 41 passed | No | Test that the dev bypass is refused in production; R-P8-01 closure; independent audit |
| EDER-F-0172 | No closing run | No | A6-006 closed and the NPSC-4.2 result recorded; independent audit |
| EDER-F-0176 | Not run locally | No | Family-level frz_coverage mapping for all 85 checks; independent audit |
| EDER-F-0177 | Local run failed (broad-run guard); hosted runs 50854181566 and 50854187977 had no failure | No | Debt gate and AUD-ENF-1 parts of the closure condition; independent audit |
| EDER-F-0019 | Not run (live Redis) | No | Live Redis run or a recorded limitation with owner; independent audit |
| EDER-D-0190 | Not run (live Redis) | No | As F-0019 |
| EDER-D-0191 | Not run (live Redis) | No | As F-0019 |
| EDER-D-0192 | Not run (live Redis) | No | As F-0019 |
| EDER-D-0227 | Not local | No | Operator promotion or a recorded accepted limitation in the freeze admission record |
| EDER-D-0310 | Not local | No | An independent audit record; AFS-W7-10 record |
| EDER-D-0319 | Not local | No | An independent audit record; AFS-W7-10 record |
| EDER-D-0061 | Not covered by the group B run | No | Operator runbook linked from FRZ-PRD-12, non-author review, named owner |
| EDER-D-0050 | Not covered by the group B run | No | Named owner and an Operator scope decision for FRZ-SEC-09 cited by the checklist row |
| EDER-D-0383 | Not covered by the group B run | No | AFS-W7-15 record of closing evidence or accepted residual |

## Rows left for the Operator

- No edited row was refused by the debt classification of the publication gate.
- EDER-D-0633 to EDER-D-0640: the DUP-X decision register and the OD-DUPX-08 signature record name no candidate, so each `closure_condition` (a tracked SHA-pinned record naming the candidate) stays open. OD-AF-47 lists the rows for text correction and is not claimed to satisfy that condition.
- The cited commit of OD-AF-47 must stay reachable: if the record lands by squash, the 50 `operator_ruling_ref` values need the landed SHA.
