# AFS-W2-03: independent verification record for EDER register rows (second record)

- **Specification:** `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-03).
- **Assessed tree:** `development` at or just before `17a23cd94c88eeecae387ad4859f9a25f3182592` (the verdict files name their own start head, `4cc2afcb9` where stated).
- **Independence statement:** every verdict below was produced by a separate reviewer sub-agent of the implementer session, with read-only file access and **no shell**. It ran **no test and no gate**; every run count it quotes comes from an already committed record. It did not edit any file. The reviewer is an AI agent; it may share a model family with the implementer; no organisational or human independence is claimed.
- **Verdicts are reproduced unchanged** (appendices A to E, line endings normalised to LF). A verdict is evidence, not a disposition: the register disposition of each row is set by the implementer after opening the cited file and line itself, and rows are closed only where that check held.
- **This record changes no qualification status.** It is cited from `register.jsonl` as `independent_audit_ref` for the rows it supports.
- **Not covered by this record:** rows assessed PARTIAL, OPEN-TASK, OPEN-UNOWNED, STILL-OPEN or UNPROVEN stay open; their owner tasks (where a verdict names one) are listed in the appendix tables only. Rows whose closure condition requires a prior triage (`next_track` UNCLASSIFIED, impact class UNKNOWN) were not closed on these verdicts.

Path prefixes inside the appendices (`R`, `Q`, `RM`, ...) are defined at the top of each appendix; `R` is the repository root and the absolute `D:\Projekty\intergrax` prefix refers to the assessed checkout.

---

## Correction note (review of PR 1662)

The verdicts in the appendices are a **technical pre-verification** by a reviewer sub-agent of the implementer session. They are **not a G6 audit** (no new chat, no Operator authorization) and **not organisationally independent**. They therefore do not satisfy the independent-audit requirement for a move to `CLOSED` where `needs_independent_audit` is `yes`, and they do not decide the rows where it is `tbd`. The word "independent" in this record's title and header describes only the read-only, no-shell reviewer. The verdict texts below are unchanged.

Register effect of the correction:
- 28 rows with `needs_independent_audit=no` stay CLOSED. Their `reviewed_by` names the sub-agent plainly; `closure_evidence` cites this record as path@commit (technical pre-verification); they carry no `independent_audit_ref`.
- 96 rows are restored to their `development` state (INGESTED). `needs_independent_audit` is not changed on any row.

Evidence prepared, awaiting G6 audit (yes), 40 proposed closures:
EDER-F-0009, EDER-F-0010, EDER-F-0011, EDER-F-0013, EDER-F-0014, EDER-F-0018, EDER-F-0021, EDER-F-0027, EDER-F-0030, EDER-F-0032, EDER-F-0040, EDER-F-0041, EDER-F-0044, EDER-F-0048, EDER-F-0054, EDER-F-0057, EDER-F-0082, EDER-F-0085, EDER-F-0089, EDER-F-0095, EDER-F-0098, EDER-F-0100, EDER-F-0112, EDER-F-0113, EDER-F-0114, EDER-F-0115, EDER-F-0130, EDER-F-0164, EDER-F-0174, EDER-F-0176, EDER-F-0178, EDER-F-0179, EDER-D-0011, EDER-D-0012, EDER-D-0070, EDER-D-0074, EDER-D-0084, EDER-D-0102, EDER-D-0103, EDER-D-0106

Evidence prepared, awaiting G6 audit (yes), 3 proposed supersessions (these name no surviving EDER row, so they also fail the SUPERSEDED requirement of the register README):
EDER-D-0167, EDER-D-0168, EDER-D-0169

Evidence prepared, awaiting the needs_independent_audit decision (tbd), 40 proposed closures:
EDER-F-0037, EDER-F-0051, EDER-F-0061, EDER-D-0077, EDER-D-0081, EDER-D-0597, EDER-D-0598, EDER-D-0599, EDER-D-0600, EDER-D-0601, EDER-D-0602, EDER-D-0603, EDER-D-0604, EDER-D-0605, EDER-D-0606, EDER-D-0607, EDER-D-0608, EDER-D-0609, EDER-D-0610, EDER-D-0611, EDER-D-0612, EDER-D-0613, EDER-D-0614, EDER-D-0615, EDER-D-0616, EDER-D-0617, EDER-D-0618, EDER-D-0619, EDER-D-0620, EDER-D-0621, EDER-D-0622, EDER-D-0623, EDER-D-0624, EDER-D-0625, EDER-D-0626, EDER-D-0627, EDER-D-0628, EDER-D-0629, EDER-D-0630, EDER-D-0631

Proposed supersessions with `needs_independent_audit=no` (13 rows), restored because the register triage test contract (`tests/unit/qualification/test_ec_register_triage.py`, outside this change) allows only INGESTED, TRIAGED and CLOSED; each names its surviving row in the verdicts and can be applied once that contract is widened:
EDER-D-0025, EDER-D-0026, EDER-D-0028, EDER-D-0029, EDER-D-0030, EDER-D-0032, EDER-D-0033, EDER-D-0034, EDER-D-0678, EDER-D-0679, EDER-D-0680, EDER-D-0681, EDER-D-0699

## Appendix A: Candidate rows (79 rows)

Source file: `eder-candidates-verdicts.md` (verbatim below).

Line numbers are from the files as they are now. I ran no tests (I have no shell); test results quoted below come from committed records.

Path abbreviations:
- RM = `D:\Projekty\intergrax\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- Q = `D:\Projekty\intergrax\docs\project\maintainers\qualification`
- CL = `Q\PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`
- ARCH = `D:\Projekty\intergrax\docs\project\architecture`
- CAP = `D:\Projekty\intergrax\docs\project\capabilities`
- R = `D:\Projekty\intergrax`

```text
EDER-F-0009 | CONFIRMED | RM:1042 | 3.0.6 status is CLOSED operator-scoped; agrees with table and ledger
EDER-F-0010 | CONFIRMED | RM:565 | PROD-Q consistently OPEN for the live slice
EDER-F-0011 | CONFIRMED | RM:480 | Rows relabelled OPEN RESIDUAL - READY FOR AUDIT; rule at L333-335
EDER-F-0012 | PARTIAL | RM:577 | ENT-AUDIT-X cell still "[x] ... CLOSED" against declared grammar; "CE-01 current" remains at L2071, L2073
EDER-F-0013 | CONFIRMED | RM:306 | ECAP expanded; ID taxonomy classifies subordinate ids
EDER-F-0014 | CONFIRMED | RM:337 | Table/ledger status difference resolved by current status rule
EDER-F-0017 | PARTIAL | Q\HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md:16 | Still "CLOSED (independently accepted)"; SCHED-01 record L178 still READY FOR AUDIT
EDER-F-0018 | CONFIRMED | RM:335 | Status rule and labels corrected
EDER-F-0021 | CONFIRMED | RM:2209 | Ledger row corrected
EDER-F-0022 | PARTIAL | RM:2208 | Ledger still says "IMPL-01 NOT STARTED" without a historical mark
EDER-F-0027 | CONFIRMED | RM:2237 | Cited roadmap text corrected
EDER-F-0030 | CONFIRMED | RM:2253 | Cited roadmap text corrected
EDER-F-0032 | CONFIRMED | RM:2077 | Cited roadmap text corrected
EDER-F-0037 | CONFIRMED | Q\GOV_X1_GOVERNANCE_AUTHORITY_BOUNDARY_RECERTIFICATION.md:3 | Status-owner/superseded notes present in all five records
EDER-F-0040 | CONFIRMED | RM:2065 | Cited roadmap text corrected
EDER-F-0041 | CONFIRMED | RM:2019 | Cited roadmap text corrected
EDER-F-0044 | CONFIRMED | RM:2010 | Wave-1 ledger row refreshed
EDER-F-0048 | CONFIRMED | RM:581 | Cited roadmap text corrected
EDER-F-0051 | CONFIRMED | Q\ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:80 | SHA 69d8b111 shown; P6 record L147 names the existing reentry_admission.py
EDER-F-0054 | CONFIRMED | Q\enterprise_campaign\ECS-S5-25\COR_DRV_CLS_RECORD.md:47 | Record states P0 gate replayed at two SHAs: 133 passed, 2 platform skips (L58-65)
EDER-F-0055 | PARTIAL | Q\CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7 | Audit reports tracked; delegation record still an unpublished session artefact; no TOOL-LIFE logs
EDER-F-0056 | PARTIAL | RM:568 | Scope note fixed; pinning change T-IGX-032-A unmentioned; requalification open (ECS-S5-23 record L16, L85)
EDER-F-0057 | CONFIRMED | RM:2234 | Cited roadmap text corrected
EDER-F-0061 | CONFIRMED | Q\ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:26 | OD-EVOL and OD-ENT rows now SUPERSEDED, EXECUTED or COMPLETE (L26-31)
EDER-F-0062 | STILL-OPEN | Q\EBH_5_OPERATOR_DECISION_REGISTER.md:11 | OPEN/RECOMMENDED/TRACKED rows remain (also L16, L17; EBH_6:12, EBH_7:14); notes give no disposition
EDER-F-0065 | PARTIAL | Q\iiac_evidence\ENT-AUDIT-X\operator_decisions\ENT_AUDIT_X_O1_SIGNING_DELEGATION_RECORD.md:32 | Pins fixed (RM:577, 2242); delegation record still has the W5 pause for OD-ENT-08, uncorrected
EDER-F-0068 | PARTIAL | RM:2243 | Table L578 fixed; ledger names only P8-PROC-01; L2242 keeps "MCP-SERVER-X (not CLOSED)"
EDER-F-0073 | PARTIAL | Q\ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_PARENT_RECERTIFICATION.md:218 | Notes (also L223; W5 L171) only admit logs are not retained; evidence still missing
EDER-F-0074 | PARTIAL | Q\HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md:278 | Gap note only, adds no acceptance stamp; same in W8_BG_01 record L209
EDER-F-0075 | PARTIAL | Q\HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md:282 | Seven failures still unlisted and unclassified; npsc42 resolution unstated (W8_BG_01 record L214)
EDER-F-0078 | STILL-OPEN | R\tests\qualification\trace_x\_trace_x_p6_restart_resume_classification.py:57 | Broad prefixes (L57-93) still auto-classify any new resume module as canonical
EDER-F-0085 | CONFIRMED | CL:267 | Cited checklist text corrected
EDER-F-0089 | CONFIRMED | CL:94 | Cited checklist text corrected
EDER-F-0095 | CONFIRMED | CL:152 | GOV-X* placeholder replaced; TRC-12 FRZ-TEN text marked HISTORICAL
EDER-F-0097 | PARTIAL | Q\HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:76 | Row U still "transport parity partial"; L316 records pause parity as open residual
EDER-F-0100 | CONFIRMED | CL:119 | Cited checklist text corrected
EDER-F-0103 | PARTIAL | CL:220 | FRZ-REL-07 closer omits TOOL-LIFE-X; REG rows L249-257 name only QUAL-X
EDER-F-0104 | PARTIAL | CL:205 | SEC-02/03/08/09 and REG-04/07 (L206, 211, 212, 252, 255) still lack evidence
EDER-F-0115 | CONFIRMED | R\scripts\maintenance\check_runtime_event_tenant_propagation.py:14 | Gate path follows relocated uaep_executor.py; ECS-S5-16 record states exit 0
EDER-F-0116 | PARTIAL | R\intergrax\runtime\execution\context_engine_resolver.py:29 | Named loaders guarded; this dynamic loader is not; ECS-S5-19-C01 awaits Operator security decision
EDER-F-0129 | PARTIAL | R\intergrax\runtime\notifications\factory.py:66 | Concrete provider imports remain (transport\bootstrap.py:40, capacity\production_adapters.py:110); closed list ratifies them, no seeded negative test
EDER-F-0130 | CONFIRMED | CAP\architecture\MCP_SERVER.md:3 | Status and components updated; plan table marked historical
EDER-F-0138 | CONFIRMED | ARCH\MEMORY_ARCHITECTURE.md:6 | Scope label: domain-ledger certification, not IIAC or ARCH-FREEZE closure
EDER-F-0174 | CONFIRMED | R\intergrax\platform\enterprise_audit\impact_map.py:260 | Eight evol_x support files mapped and used by changed_since.py:99
EDER-F-0178 | CONFIRMED | R\intergrax\platform\enterprise_audit\impact_map.py:24 | Unclassified product paths default-deny to the full check set
EDER-F-0180 | CONFIRMED | Q\ent_audit_x\ANNEX_F_GAP_REGISTER.md:10 | Historical note plus reconciliation table at L72-78
EDER-F-0181 | CONFIRMED | Q\ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:5 | Notes cover B6 and baseline; DG-003/005 and P1-ARCH-01 reconciled
EDER-F-0183 | CONFIRMED | R\docs\project\technical\guides\ARCHITECTURE_DEBT_REGISTER.md:24 | Annex L30-38 gives date, commit and reopen condition
EDER-F-0185 | CONFIRMED | Q\EBH_6_CONDITIONAL_REMEDIATION_REGISTER.md:5 | Historical notes here and in EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md:5
EDER-F-0190 | CONFIRMED | Q\DUP_X_FINDINGS_REGISTER.md:61 | Owner/severity/reopen annex here and in EBH_6 hardcoding register L64
EDER-F-0191 | CONFIRMED | Q\platform_domain_completeness\PDC_INDEX.md:33 | Superseded by P9 debt/exception registers; per-row disposition map from L64
EDER-F-0195 | PARTIAL | Q\platform_domain_completeness\PDC_GAP_REGISTER.md:140 | Duplicates deduped; D6-R022 still counted in lane D8; F-D7-16 fix still listed open (PDC_DEBT_REGISTER:222)
EDER-F-0203 | CONFIRMED | Q\historical_certification_campaign\HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md:7 | Marked point-in-time; blockers file header likewise
EDER-F-0211 | CONFIRMED | Q\EBH_6_OPERATOR_DECISION_REGISTER.md:5 | Superseded/closure recorded; DUP_X register L14 heading corrected
EDER-F-0217 | CONFIRMED | ARCH\CRITIC_VERIFICATION.md:3 | Tombstone restored; FRZ-CTL-05 restated to DECISION_VERIFICATION (CL:229)
EDER-F-0221 | UNPROVEN | ARCH\PLATFORM_FOUNDATION.md:110 | Other owners named; missing evidence of package-list pruning and an agent-lifecycle owner row
EDER-F-0223 | PARTIAL | ARCH\MODALITY.md:173 | Recovery pointers added; MODALITY and LLM_ADAPTERS:437 name no lifecycle owner; REASONING_AND_COGNITION has no section
EDER-F-0232 | CONFIRMED | ARCH\PLATFORM_PLUGINS.md:28 | Note states program closure is not freeze acceptance
EDER-F-0235 | CONFIRMED | CAP\README.md:97 | Three unpaired files indexed with disposition; check_docs_domain_pairs.py:78 checks unindexed files
EDER-D-0024 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:59 | Field split of DG-001; surviving row EDER-D-0023
EDER-D-0025 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:59 | Field split of DG-001; surviving row EDER-D-0023
EDER-D-0026 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:59 | Field split of DG-001; surviving row EDER-D-0023
EDER-D-0028 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:107 | Field split of DG-003; surviving row EDER-D-0027
EDER-D-0029 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:107 | Field split of DG-003; surviving row EDER-D-0027
EDER-D-0030 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:107 | Field split of DG-003; surviving row EDER-D-0027
EDER-D-0032 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:156 | Field split of DG-005; surviving row EDER-D-0031
EDER-D-0033 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:156 | Field split of DG-005; surviving row EDER-D-0031
EDER-D-0034 | CONFIRMED | Q\DIAGNOSTIC_GAP_LEDGER.md:156 | Field split of DG-005; surviving row EDER-D-0031
EDER-D-0073 | CONFIRMED | R\intergrax\runtime\tools\tool_operation_recovery.py:16 | Error enum comes from contracts; grep finds no direct Nexus import in runtime/tools
EDER-D-0167 | CONFIRMED | Q\ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:26 | Decision row marked SUPERSEDED
EDER-D-0168 | CONFIRMED | Q\ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:27 | Decision row marked SUPERSEDED
EDER-D-0169 | CONFIRMED | Q\ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:28 | Superseded by IIAC
EDER-D-0170 | CONFIRMED | Q\ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:29 | EXECUTED; baseline 480550d80
EDER-D-0172 | CONFIRMED | Q\ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:31 | COMPLETE; closure publication 3726c1da
EDER-D-0678 | CONFIRMED | Q\CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:213 | Duplicate of EDER-D-0665
EDER-D-0679 | CONFIRMED | Q\CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:214 | Duplicate of EDER-D-0666
EDER-D-0680 | CONFIRMED | Q\CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:215 | Duplicate of EDER-D-0667
EDER-D-0681 | CONFIRMED | Q\CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:216 | Duplicate of EDER-D-0668
EDER-D-0699 | CONFIRMED | Q\EBH_6_OPERATOR_DECISION_REGISTER.md:9 | Cross-reference only; primary row EDER-D-0698 (EBH_5 register L19)
```

**Counts:** CONFIRMED 59, PARTIAL 17, STILL-OPEN 2, UNPROVEN 1. Total 79.

**Limits on the evidence:**
- **EDER-F-0054 and EDER-F-0115:** these rest partly on replay results in the committed ECS-S5-25 and ECS-S5-16 records, which I did not re-run.
- **EDER-F-0065:** the roadmap and decision register record OD-ENT-08 as complete. What remains is the delegation flaw, and I found no correcting record for it.

DONE: 79 rows

---

## Appendix B: Batch 1 (60 rows)

Source file: `eder-g09-batch1-verdicts.md` (verbatim below).

Assessment of the 60 rows against the current checkout (HEAD 4cc2afcb9 at session start). This role cannot run commands, so FIXED on code means a static read plus any recorded run I cite. I executed no gate.

Path prefixes:
- `Q` = `D:\Projekty\intergrax\docs\project\maintainers\qualification`
- `RM` = `D:\Projekty\intergrax\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `R` = `D:\Projekty\intergrax`
- `W204` = `Q\ARCH_FREEZE_W2_04_CLOSED_WORLD_BND03_TYP_RECORD.md`
- `ADD` = `Q\historical_certification_campaign\HISTORICAL_CERTIFICATION_CAMPAIGN_ADDENDUM_2026-11-08.md`
- `CHK` = `Q\PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`
- `MCP` = `Q\mcp_server_x`

**Rows (input order)**

EDER-D-0001 | OPEN-TASK | AFS-W7-10 | All six FRZ-DEBT rows are still OPEN at CHK:283-288.
EDER-D-0003 | OPEN-TASK | AFS-W7-10 | FRZ debt row still open in the checklist.
EDER-D-0004 | OPEN-TASK | AFS-W3-15 | Still open; final acceptance AFS-W7-10.
EDER-D-0005 | OPEN-TASK | AFS-W3-15 | Still open; final acceptance AFS-W7-10.
EDER-D-0006 | OPEN-TASK | AFS-W3-14 | Still open; final acceptance AFS-W7-10.
EDER-D-0007 | OPEN-TASK | AFS-W7-10 | FRZ debt row still open in the checklist.
EDER-D-0008 | OPEN-TASK | AFS-W7-10 | FRZ debt row still open in the checklist.
EDER-D-0009 | OPEN-TASK | AFS-W3-14 | W204:92 assigns it to W3-14 and W2-03.
EDER-D-0010 | OPEN-TASK | AFS-W7-04 | W204:93,122 assigns it there.
EDER-D-0011 | FIXED | RM:576-577 | B6 SHAs now recorded; W204:94 closes the finding.
EDER-D-0012 | FIXED | RM:577 | Accepted baseline 480550d80b25 named; W204:94 closes it. FRZ-FRZ-13 promotion is separate.
EDER-D-0021 | OPEN-TASK | AFS-W4E-01 | Required checks on `development` are still absent (W204:124).
EDER-D-0070 | FIXED | R\intergrax\skills\skill_execution_pinning_wiring.py:38-39 | Wiring fixed; 13 passed at 75128ba94 (EC_Q1 receipt:17).
EDER-D-0074 | FIXED | R\intergrax\skills\skill_execution_pinning_wiring.py:38-39 | Same defect and receipt as D-0070.
EDER-D-0084 | FIXED | W204:134-138 | Remediated in 01b3e1961; `test_bnd03b_product_manifest_registry_gate.py` recorded green.
EDER-D-0102 | FIXED | R\intergrax\contracts\mcp_server_definition.py:115 | Definition contract exists; delivered at e21453caf.
EDER-D-0103 | FIXED | R\intergrax\contracts\mcp_server_definition.py:101 | Exposure policy contract exists.
EDER-D-0106 | FIXED | R\intergrax\contracts\mcp_server_definition.py:179 | Exposure schema fingerprint exists.
EDER-D-0107 | PARTIAL | R\intergrax\applications\_shared\mcp_harness_principal.py:42-59 | Composition fails closed without auth; R-P8-01 still open in records (AFS-W6-06).
EDER-F-0007 | OPEN-TASK | AFS-W4-02 | Still real; covered by that task's scope.
EDER-F-0025 | PARTIAL | RM:569 | DR-3 annotation added; label unchanged, re-audit remains (AFS-W6-03).
EDER-F-0033 | PARTIAL | RM:2234 | P0 SHA corrected; stage label remains (AFS-W6-03).
EDER-F-0047 | FIXED | RM:579 | PDC-X row reconciled; PASS_SCOPED at 969cbd964c67, closure feaa2a87d41c.
EDER-F-0049 | OPEN-TASK | AFS-W6-05 | Still real; covered by that task.
EDER-F-0058 | OPEN-UNOWNED | Q\EBH_6_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:11 | Auditor is generic only. Needs a document fix: identity and independence basis, or a recorded limitation.
EDER-F-0059 | OPEN-TASK | AFS-W6-04 | Still real; AFS-W6-11 also applies.
EDER-F-0081 | PARTIAL | CHK:259,264,265,268,299,311 | Some labels fixed; off-vocabulary labels remain (AFS-W7-05).
EDER-F-0082 | FIXED | Q\ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:7 | 21 stale rows reconciled; WAVE1 handoff:3 marks the old count historical.
EDER-F-0084 | PARTIAL | Q\enterprise_campaign\ECS-S5-28\A3_004_DISPOSITION_RECORD.md:33-41 | Independent sample delivered (30/33 agree); three rows await replay (AFS-W6-08).
EDER-F-0092 | PARTIAL | AFS-W7-06 | Code fixed; revalidation remains.
EDER-F-0093 | OPEN-TASK | AFS-W7-06 | Still real; covered by that task.
EDER-F-0098 | FIXED | R\tests\qualification\state_x\test_g02_citation_targets_exist.py:134-141 | Gate now checks every cited test name.
EDER-F-0101 | OPEN-TASK | AFS-W7-12 | Spans families; also W7-16, W7-17, W7-18 and W7-19.
EDER-F-0110 | OPEN-TASK | AFS-W7-05 | Still real; AFS-W6-08 also applies.
EDER-F-0112 | FIXED | R\tests\unit\architecture\test_bnd03_tier0_upward_edges_gate.py:156 | No such imports found; W204:101 closed, gates recorded green at 8794fa531.
EDER-F-0113 | FIXED | R\scripts\maintenance\check_agent_registry_bypass.py:13-30 | Allows only `integrations.contracts`; no violating agent import found. Gate not rerun.
EDER-F-0114 | FIXED | R\scripts\maintenance\check_dependency_ownership.py:36-37 | jsonschema and tzdata are owned as CORE_FOUNDATION. Gate not rerun.
EDER-F-0127 | PARTIAL | R\docs\project\architecture\LLM_ADAPTERS.md:587 | Calls and integration gate fixed; document cites an agent script that omits ollama.
EDER-F-0164 | FIXED | R\tests\unit\architecture\test_bnd03_tier0_upward_edges_gate.py:92-131 | Scan now covers all of `intergrax/`, static and dynamic.
EDER-F-0167 | PARTIAL | R\intergrax\applications\_shared\evaluation_assembly_resolver.py:51-52 | Resolver fails closed; drift gate still pinned to a historical SHA (AFS-W5-01).
EDER-F-0168 | OPEN-TASK | AFS-W6-05 | Still real; covered by that task.
EDER-F-0213 | PARTIAL | Q\enterprise_debt_register\register.jsonl:285 | Severity key on all 1073 rows; 37 are still UNRATED (AFS-W2-03).
EDER-D-0016 | PARTIAL | W204:170 | Rulesets exist on both branches; `development` has no required check (AFS-W4E-01).
EDER-D-0023 | PARTIAL | Q\DIAGNOSTIC_GAP_LEDGER.md:61 | DG-001 slices A-D closed; B0-B5 surface remains. No AFS task names it; code.
EDER-D-0065 | FIXED | ADD:23 | DR-1 ratified, by delegated signature (ADD:19).
EDER-D-0066 | PARTIAL | ADD:24 | DR-2 decided; T-IGX-021-B/C not started. No AFS task names them.
EDER-D-0067 | FIXED | ADD:25 | DR-3 decided by delegate and annotated at RM:569.
EDER-D-0068 | FIXED | R\tests\unit\architecture\test_bnd03_tier0_upward_edges_gate.py:116-157 | Gate covers the decided scope, with negative controls.
EDER-D-0069 | PARTIAL | ADD:29 | DR-9 rulings recorded; affected FRZ rows stay OPEN (AFS-W7-15, W7-17, W7-19).
EDER-D-0071 | PARTIAL | ADD:26 | DR-4 scope decided; promotion remains (AFS-W7-16).
EDER-D-0085 | PARTIAL | R\intergrax\applications\_shared\profile_resolution\persistence.py:223,271 | Skill pin stores fixed; profile pin stores still return True. Code; AFS-W3-09 is a lead only.
EDER-D-0086 | FIXED | Q\enterprise_quality_oversight\eqo_closure\runs\pre_g2_context_recovery_reconciliation_11_2944320d\FILE_LEVEL_EXECUTION_MATRIX.json:145-152 | Named test file: 10 passed, 0 failed at 2944320d.
EDER-D-0094 | OPEN-TASK | AFS-W6-03 | Still real; covered by that task.
EDER-D-0095 | PARTIAL | RM:576 | EVOL-X row reconciled, signatures delegated; independence confirmation remains (AFS-W6-13).
EDER-D-0096 | FIXED | R\intergrax\skills\skill_execution_pinning_wiring.py:38-39 | P2-C regression; 13 passed at 75128ba94.
EDER-D-0097 | OPEN-TASK | AFS-W6-07 | DR-10 replay approved but not run (ADD:56); AFS-W7-16 also applies.
EDER-D-0099 | PARTIAL | MCP\MCP_SERVER_X_CONTRACT_AND_PROTOCOL_MATRIX.md:12,18 | SDK range and transport pinned; no protocol revision named. Document plus test; no AFS task.
EDER-D-0101 | FIXED | R\intergrax\contracts\mcp_server_definition.py:24 | Shared error-code enum exists on the contract.
EDER-D-0104 | OPEN-UNOWNED | R\intergrax\applications\_shared\mcp_host_mount.py:82-103 | Mounts one definition per call. Needs code and test, or a recorded scope decision.
EDER-D-0109 | PARTIAL | R\intergrax\applications\_shared\mcp_engine_concurrency.py:54 | Tool-call cap only; no session cap. R-P7-03 (custom-tool result bound) open. Code; no AFS task.

**Counts:** FIXED 21, PARTIAL 18, OPEN-TASK 19, OPEN-UNOWNED 2, NA 0, UNPROVEN 0. Total 60.

**Points for the parent**
- **Unowned remainders:** besides D-0104 and F-0058, the rest of D-0023, D-0066, D-0099 and D-0109 is named by no AFS task. D-0085 and F-0127 have no confirmed owner.
- **Cheap closures:** F-0127 and F-0058 are document edits, and D-0099 is mostly one.
- **Weakest FIXED rows:** F-0113 and F-0114 rest on static reads with no recorded run. Run both gate scripts once before writing the disposition.
- **Decision rows:** D-0065 and D-0067 rest on delegated answers, not the Operator's own signature.

**Batching the remaining 542 rows**
1. **By source register.** Registers with a closing or currency table (MCP gap register, historical residual findings, DR addendum, ENT-AUDIT-X Annex F) answer many rows in one read. Check cited code separately, because register claims can overstate, as in D-0099.
2. **By FRZ family.** Rows saying an FRZ row is open share one answer: the family's W7 task (DEBT to W7-10, labels to W7-05).
3. **By historical stage.** Stage-status, SHA and auditor rows go to W6-03, W6-04, W6-05 or W6-13, with one read of the stage's roadmap row.
4. **By gate or run.** Import-boundary, vendor and dependency rows close with one run of each gate at one SHA. An executor with a shell should do these.
5. **By triage group** (triage report sizes, which may include rows from this batch):
   - DOC_PATCH_PENDING (46 + 25) and STALE_SNAPSHOT (19 + 11) first; these are mostly quick reads.
   - CURRENCY_UNVERIFIED (125 + 36) next, sorted by cited document.
   - TRIAGE_PENDING-CHANGED (186) after that, sorted by code area.
   - TRIAGE_PENDING-UNKNOWN (121) last; these need a source lookup before assessment.
6. **Duplicates first.** Group by cited file and title. Of D-0070, D-0074 and D-0096 (one fix, one receipt), two could be marked as duplicates.

DONE: 60 rows

---

## Appendix C: Batch 2 (70 rows)

Source file: `eder-g09-batch2-verdicts.md` (verbatim below).

# AFS-W2-03: assessment of the 70 rows in `eder-g09-batch2.jsonl`

I only read files. I ran no test or gate, so every pass or fail count below is quoted from a record. Nothing was edited.

Paths are absolute through these prefixes:
- `R` = `D:\Projekty\intergrax`
- `Q` = `R\docs\project\maintainers\qualification`
- `PDC` = `Q\platform_domain_completeness`
- `HC` = `Q\historical_certification_campaign`
- `RM` = `R\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`

**Three cautions before you use the verdicts**
1. **AFS-W3-14 ownership is weak for the uncomposed-capability rows.** The residual table sends them to T-IGX-051-F (AFS-W3-14), and that task's goal mentions NOT_COMPOSED gates. Its scope list does not name them, and neither does the "What stays open" table in `Q\AFS_W3_14_GATES_RECORD.md:117-125`. The existing `R\scripts\gates\check_not_composed_reachability.py` probes trust admission only. If AFS-W3-14 closes as recorded, these rows lose their owner: D-0116, 0117, 0118, 0120, 0122, 0148, 0150.
2. **No recorded run was found** for D-0027, D-0132, D-0137 or D-0138. D-0027 is FIXED by reading code and tests only.
3. **D-0087 and D-0088 are FIXED on a narrow basis.** They cover publication to development only. The ticket behind them, T-IGX-030-A, closed as PASS_SCOPED.

## Verdicts

**PDC rows (43)**

EDER-D-0112 | OPEN-UNOWNED | `PDC\PDC_OWNERSHIP_MATRIX.md:27` | Names `queueing/registry.py` as composition root; actual: `R\applications\local_workspace_application\host\background_worker_factory.py:142`, `R\intergrax\background_tasks\registry.py:36`. Document fix.
EDER-D-0113 | PARTIAL | AFS-W3-13 | Attestation verified on install and upgrade (`reference_package_install.py:177`, 4 passed); in-process generated keys remain.
EDER-D-0114 | PARTIAL | AFS-W3-13 | Operator trust file wired (`strict_serving_package_trust.py:76`, 12 passed); lab composition keeps an empty revocation source.
EDER-D-0115 | PARTIAL | AFS-W3-13, AFS-W3-14 | No-target stop done; revocation feed subscriber (EX-D1-03) not built.
EDER-D-0116 | OPEN-TASK | AFS-W3-14 | `mark_retired` (`R\intergrax\runtime\registry\agent_registry.py:91`) has no production caller.
EDER-D-0117 | OPEN-TASK | AFS-W3-14 | Skill lifecycle verbs (`R\intergrax\skills\host_lifecycle.py`) have no production caller.
EDER-D-0118 | OPEN-TASK | AFS-W3-14 | Freshness contracts (`R\intergrax\rag\governance\source_freshness.py:50`) are not composed.
EDER-D-0119 | PARTIAL | AFS-W3-12 | Egress default tightened (`Q\AFS_W3_12_TRUST_ISOLATION_RECORD.md:35,60`); no classifier or redaction.
EDER-D-0120 | OPEN-TASK | AFS-W3-14 | `register_memory_retention_sweep_task` (`R\intergrax\memory\retention_sweep.py:339`) has no caller.
EDER-D-0121 | PARTIAL | AFS-W3-10 | Refusal/finish matrix delivered; no red-before proof; 19 failures from absent SDKs.
EDER-D-0122 | OPEN-TASK | AFS-W3-14 | `required_llm_features` only forwarded (`R\intergrax\applications\_shared\llm_resolver.py:202`); no caller supplies it.
EDER-D-0123 | PARTIAL | AFS-W3-11 | Drain controller composed, 4 passed (`Q\AFS_W3_04_STRICT_WIRING_RECORD.md:83`); XD-05 still uses a test double.
EDER-D-0124 | PARTIAL | AFS-W5-08 | OS child watch is NOT_CLAIMED only in the draft manifest (`Q\arch_freeze_program\manifests\README.md:27`).
EDER-D-0125 | OPEN-TASK | AFS-W3-23 (OD-AF-10) | `business_agents_deploy_enabled` still in generic host profile (`sub_profiles.py:517`); should move to application profile.
EDER-D-0126 | PARTIAL | AFS-W3-14 | Digest admission enforced (`golden_dataset_admission.py:72`, 36 passed); no production caller, recorded as a deliberate decision.
EDER-D-0127 | PARTIAL | AFS-W3-14 | `execute_eval_run` called at `candidate_evaluator.py:174`, but only tests construct that evaluator; strict registry open.
EDER-D-0128 | PARTIAL | AFS-W5-08 | Groundedness is NOT_CLAIMED only in the draft manifest; no evaluator exists.
EDER-D-0129 | PARTIAL | AFS-W3-14 | Eval run has a code caller; evaluation evidence is still self-attested.
EDER-D-0130 | PARTIAL | AFS-W3-14 | EX-D5-03 settled (`PDC\PDC_EXCEPTION_REGISTER.md:144`); EX-D5-04 open; no CI job uses `--require-authorization`.
EDER-D-0131 | PARTIAL | AFS-W3-13 | Secret gate and redaction delivered (7+7 passed); product-source test recorded red (`R\governance\tickets\T-IGX-051-B.md:152`).
EDER-D-0132 | PARTIAL | AFS-W3-13 | Host security check called at `harness_host_runtime.py:383,756`; no recorded run found.
EDER-D-0133 | FIXED | `R\tests\qualification\pdc_x\d6\test_xd06_provider_boundary.py` | Passing test plus seeded negative, run recorded at `Q\AFS_W3_14_GATES_RECORD.md:36,103`.
EDER-D-0134 | PARTIAL | AFS-W3-13 | Installed digest enforced (`R\intergrax\core\plugins\installed_digest.py`, 8 passed); bytecode-cache limit, audit pending.
EDER-D-0135 | PARTIAL | AFS-W3-13 | Hash chain built (`security_audit_trail.py:115`, 7 passed); no external anchor, no host wires it.
EDER-D-0136 | PARTIAL | AFS-W3-13 | Validator called by host factory (`harness_host_runtime.py:383`, 5 passed); independent acceptance open.
EDER-D-0137 | PARTIAL | AFS-W3-14 | Recurrence wired opt-in (`harness_host_auxiliary_wiring.py:58`); no recorded run found.
EDER-D-0138 | PARTIAL | AFS-W3-14 | Same recurrence wiring as D-0137; no recorded run found.
EDER-D-0139 | PARTIAL | AFS-W3-14 | `worker_bootstrap.py:187,228` accepts `retry_policy`; no host supplies one.
EDER-D-0140 | PARTIAL | AFS-W3-14 | Same retry seam as D-0139; no host supplies a policy.
EDER-D-0141 | PARTIAL | AFS-W3-11 | Producer sets identity (`R\applications\local_workspace_application\background_ingest\enqueue.py:44`); Q-RC-04 residual open.
EDER-D-0142 | PARTIAL | AFS-W3-14 | Governed read port exists (`agent_runtime_context.py:584`); no host passes artifact governance.
EDER-D-0143 | PARTIAL | AFS-W3-18 | Storage tools are tenant-bound (`R\intergrax\tools\providers\storage\service.py:35`, 20 passed); wave not closed.
EDER-D-0144 | PARTIAL | AFS-W3-18 | Same tenant binding as D-0143; wave not closed.
EDER-D-0145 | PARTIAL | AFS-W3-14 | Same read port as D-0142; no host passes artifact governance.
EDER-D-0146 | PARTIAL | AFS-W3-13 | Retention composed in two hosts (`worker_bootstrap.py:163`, 8 passed); `test_d8_retention.py` recorded red (`R\governance\tickets\T-IGX-051-B.md:157`).
EDER-D-0147 | PARTIAL | AFS-W3-13 | Same retention evidence and red nodes as D-0146.
EDER-D-0148 | OPEN-TASK | AFS-W3-14 | `issue_download_url` has no production caller.
EDER-D-0149 | PARTIAL | AFS-W3-14 | Spiller is called (`plan_context_invocation.py:69`); dormant in hosts, no read tool.
EDER-D-0150 | OPEN-TASK | AFS-W3-14 | `ArtifactReferenceResolver` has no caller; no `artifact.reference` read tool.
EDER-D-0151 | PARTIAL | AFS-W3-13 | Same retention evidence and red nodes as D-0146.
EDER-D-0152 | FIXED | `R\docs\project\architecture\AGENT_DISTRIBUTION.md:2002` | Document reconciled; AC-4 recorded CLOSED.
EDER-D-0153 | PARTIAL | AFS-W3-11 | Compare-and-set fixed, run at `Q\AFS_W3_11_RECOVERY_RECORD.md:24`; DocumentStore and lease-precision limits at `:67-68`.
EDER-D-0154 | OPEN-UNOWNED | `R\docs\project\maintainers\plans\BACKGROUND_TASKS.md:16,21,36,37,39` | Retry, identity and drain statements contradict the code. Document fix.

**Other rows (27)**

EDER-F-0045 | OPEN-TASK | AFS-W5-03 | `RM:2018` still claims "Independently audited" for ENTERPRISE-FREEZE-CONTROL-01 without a record.
EDER-F-0199 | PARTIAL | AFS-W6-05 | `RM:333-335` now states OPEN RESIDUAL; signed closure missing.
EDER-D-0091 | PARTIAL | AFS-W6-05 | Same as F-0199: residual disclosed, signed closure missing.
EDER-D-0092 | PARTIAL | AFS-W6-05 | Same as F-0199: residual disclosed, signed closure missing.
EDER-D-0155 | UNPROVEN | `R\governance\tickets\T-IGX-022-A.md:58`, `T-IGX-022-B.md:64` | Missing: committed signed conditions (only under `.tmp`) and an independent audit; tickets still in_progress.
EDER-D-0156 | PARTIAL | AFS-W6-03 | Correctives landed through T-IGX-030-A and 030-C; tickets 023-A and 023-B still show old states.
EDER-D-0031 | PARTIAL | AFS-W7-12 | Cross-process proven but scoped (`audits\OBS_DIAG_UNIVERSAL_ENTERPRISE_GAP_BASELINE_X1.md:170,182`); gap ledger `:156` stale.
EDER-D-0027 | FIXED | `R\intergrax\runtime\diagnostics\diagnostic_operator_story_projection.py:70` | Projection implemented and used; tests exist (`test_diagnostic_operator_story_dg003.py`); no recorded run found.
EDER-D-0035 | PARTIAL | AFS-W7-05 | EBH-6 accepted but scoped (`Q\EBH_6_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:6`).
EDER-D-0036 | PARTIAL | AFS-W7-05 | Same scoped EBH-6 acceptance as D-0035.
EDER-D-0037 | PARTIAL | AFS-W7-05 | Same scoped EBH-6 acceptance as D-0035.
EDER-D-0077 | FIXED | `HC\HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md:7-9` | All three correctives on development; 48 passed (`Q\AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md:128`).
EDER-D-0080 | PARTIAL | AFS-W6-07 | 14 and 20 passed; F-016 resolved for a 27-path selection only, exit code not captured.
EDER-D-0081 | FIXED | `R\intergrax\skills\skill_execution_pinning_wiring.py:37-39` | Key-value store takes precedence; 9 passed (`Q\enterprise_campaign\ECS-S5-17\EVIDENCE.md:22`).
EDER-D-0087 | FIXED | `HC\HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md:7` | Corrective published to development; same 48-passed run.
EDER-D-0088 | FIXED | `HC\HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md:7` | Corrective published to development; same 48-passed run.
EDER-D-0089 | FIXED | `R\intergrax\runtime\nexus\tools\invoker.py:1977-1981` | Submit failure now marks the operation failed; same 48-passed run (`AFS_W2_08` record `:128,143`).
EDER-D-0090 | FIXED | `R\tests\unit\runtime\nexus\tools\test_tool_life_x_c0_no_boundary_submit_failure_terminal.py:257` | Regression test is on development; same 48-passed run.
EDER-D-0098 | PARTIAL | AFS-W5-04 | P2-C admission green, 13 passed (`Q\enterprise_campaign\ECS-S1-03\EVIDENCE.md:13`); Live Dimension B stays Path B.
EDER-D-0110 | PARTIAL | AFS-W6-06 | `mcp_invocation_id` implemented (`R\intergrax\applications\_shared\mcp_catalog_invocation_bridge.py:337,445,466`); re-audit PASS_SCOPED with open conditions, documents stale.
EDER-D-0022 | FIXED | `R\docs\project\technical\guides\ARCHITECTURE_DEBT_REGISTER.md:7,13` | P1-ARCH-01 closed; 10 passed recorded at `8cde53913`.
EDER-F-0064 | PARTIAL | AFS-W6-06 | Note exists at `RM:409`; ledger row omits MCP-RC; delta qualification pending.
EDER-F-0161 | OPEN-TASK | AFS-W5-03 | `RM:2012` still cites `255590897`; should cite `b466e0a` and `b672811` (`Q\enterprise_campaign\ECS-S3-09\W4_ACCOUNTING_RECORD.md:151`).
EDER-F-0179 | FIXED | `R\intergrax\platform\enterprise_audit\runner.py:298,426-431` | Promotion bounded and disclosed; 84 passed (`Q\AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md:30`).
EDER-F-0176 | FIXED | `R\intergrax\platform\enterprise_audit\digests.py:28,57-76,177` | Explicit family attribution; run and red seed at the same record `:30`.
EDER-F-0008 | OPEN-TASK | AFS-W5-06 | F10 matrix re-render still owed (`R\scripts\qualification\render_ebh7_f10_normative_matrix.py:35`).
EDER-F-0214 | PARTIAL | AFS-W2-02 | Snapshot labels added (`Q\AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md:115-122`); EQOA-A7-035's 122 entries not individually closed.

## Counts

| Verdict | PDC rows | Other rows | Total |
|---|---|---|---|
| FIXED | 2 | 10 | 12 |
| PARTIAL | 31 | 13 | 44 |
| OPEN-TASK | 8 | 3 | 11 |
| OPEN-UNOWNED | 2 | 0 | 2 |
| NA | 0 | 0 | 0 |
| UNPROVEN | 0 | 1 | 1 |
| **Total** | **43** | **27** | **70** |

## Cheap document fixes by file

- **`PDC\PDC_OWNERSHIP_MATRIX.md:27`**: name the real queue composition sites. This settles D-0112.
- **`R\docs\project\maintainers\plans\BACKGROUND_TASKS.md:16,21,36,37,39`**: correct the worker runtime, retry seam, identity producer and drain statements. This settles D-0154.
- **`Q\DIAGNOSTIC_GAP_LEDGER.md:107-109,156-158`**: mark DG-003 implemented and DG-005 proven (scoped). `R\docs\project\maintainers\plans\OBSERVABILITY.md:66,83` still says "NOT PROVEN" (D-0027, D-0031).
- **`Q\mcp_server_x\MCP_SERVER_X_GAP_REGISTER.md:57,85,110`** and **`Q\PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:120`**: R-P7-01 is implemented by MCP-RC, with a PASS_SCOPED re-audit (D-0110).
- **`Q\EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md:24,32,40`**: point to the scoped Protocol 03 acceptance (D-0035 to D-0037).
- **`HC\HISTORICAL_REMAINING_EXACT_BLOCKERS.md:23,26,27`** and **`HC\HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md:33-36,77`**: update Q-06, Q-10 and Q-11 (D-0077, D-0080, D-0081).
- **`RM:2012`, `RM:2018` and its MCP ledger row**: correct the SHAs, remove the unsupported audit claim and add MCP-RC (F-0161, F-0045, F-0064). This is a protected file, so route it through AFS-W5-03.
- **`R\governance\tickets\T-IGX-022-A.md:58`, `T-IGX-022-B.md:64`, `T-IGX-023-A.md:54`, `T-IGX-023-B.md:41`**: settle the lifecycle states (D-0156). For D-0155 the ticket edit alone is not enough, because the evidence is missing.

DONE: 70 rows

---

## Appendix D: Batch 3 (80 rows)

Source file: `eder-g09-batch3-verdicts.md` (verbatim below).

EDER batch 3: all 80 rows assessed against `D:\Projekty\intergrax`, read-only. I ran no tests; every run cited below is a recorded one.

**Path prefixes**
- `RM` = `D:\Projekty\intergrax\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `Q` = `D:\Projekty\intergrax\docs\project\maintainers\qualification`
- `EC` = `Q\enterprise_campaign`
- `CHK` = `Q\PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`
- `SPEC` = `D:\Projekty\intergrax\docs\project\maintainers\delivery-specifications\ARCH_FREEZE_DELIVERY_SPECIFICATION.md`
- `R` = `D:\Projekty\intergrax`

## Verdicts (input order)

```
EDER-D-0240 | FIXED | RM:443 | HARNESS-QINF-01 is closed at 0155580ac.
EDER-D-0209 | PARTIAL | AFS-W7-15 | STATE-X part classified (RM:475); live HTTP/GCA reproduction for FRZ-PRD-04 remains (Q\PROD_Q_PLATFORM_PRODUCTION_QUALIFICATION.md:304).
EDER-D-0210 | FIXED | R\intergrax\integrations\_shared\health.py:9-21 | Profile import is TYPE_CHECKING-only; gate test_ebh_3_dependency_ownership_gate.py:352; recorded run Q\EBH_3_DEPENDENCY_OWNERSHIP_CERTIFICATION.md:256-260.
EDER-D-0211 | FIXED | same as D-0210 | Same cycle; certification line 282 records the debt closed by EBH-3-R1.
EDER-D-0212 | FIXED | same as D-0210 | Same cycle, same evidence.
EDER-D-0213 | OPEN-UNOWNED | RM:2036 | SPEC never names Mongo. Smallest fix: document it as a live-vendor exclusion under X-6.
EDER-D-0214 | OPEN-TASK | AFS-W3-15 | Legacy readers remain (R\intergrax\memory\user_profile_legacy_wire.py); the seam inventory lists no memory file.
EDER-D-0248 | FIXED | R\tests\unit\llm_adapters\test_enterprise_scale_resilience_w2_c_retry_containment.py:164-171 | Workers catch the expected error; recorded run Q\QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md:1193-1231.
EDER-D-0249 | OPEN-UNOWNED | RM:2042 | Child chain is still prose only. Document fix: one SUBSUMED/LINEAGE row, as RM:2065 does.
EDER-D-0234 | FIXED | RM:473 | GOV-X2 is closed; stale "future" wording stays at RM:447.
EDER-D-0235 | NA | RM:473, RM:476 | Scope note; the named stages have since closed.
EDER-D-0252 | NA | RM:504, RM:564, RM:476 | Scope note; the named stages have since closed.
EDER-D-0411 | NA | RM:448, RM:455 | Scope note; CERT and INT-EXTCOMP-X have since closed.
EDER-D-0250 | NA | RM:497, RM:564, RM:473, RM:476 | Scope note; the named stages have since closed.
EDER-D-0251 | NA | RM:456, RM:497 | Ordering note; the order was met.
EDER-D-0179 | OPEN-TASK | AFS-W5-04 | Exclusion X-2 (SPEC:61); live isolation is NOT_CLAIMED.
EDER-D-0180 | FIXED | RM:2062-2069 | Ledger has child rows with SHAs; P2..CERT are marked SUBSUMED at RM:2065.
EDER-D-0215 | OPEN-UNOWNED | RM:466, RM:2070 | Still prose only. Document fix: two child rows or one SUBSUMED row.
EDER-D-0216 | FIXED | RM:471 | CE-01 is closed.
EDER-D-0246 | PARTIAL | EC\ECS-S4-01\V_AUD_INDEPENDENT_AUDIT.md:6,126 | Independent ACCEPT exists (one-shot, SQLite); record and RM:470 do not cite it; no AFS owner found.
EDER-D-0247 | NA | RM:470 | Scope note, no defect.
EDER-D-0244 | NA | RM:564 | Scope note; TENANT-X has since closed.
EDER-D-0245 | NA | RM:471 | Scope note, no defect.
EDER-D-0241 | NA | RM:472 | Scope note; labels are requalified by AFS-W7-05.
EDER-D-0242 | NA | RM:564 | Scope note; global TENANT-X has since closed.
EDER-D-0243 | NA | RM:472 | Scope note, no defect.
EDER-D-0237 | FIXED | R\intergrax\runtime\nexus\nexus_loop.py:466-477 | Typed capability adapter is used; closure in Q\STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md:118. No type-check run located.
EDER-D-0238 | PARTIAL | AFS-W3-17 | Code is typed (nexus_loop.py:1175-1179, task.py:199); EQOA-A3-010 and FRZ-TYP-01/03 remain open.
EDER-D-0239 | PARTIAL | AFS-W7-20 | TRC and TEN pass (RM:476, RM:564); TYP rows are open at CHK:99-104.
EDER-D-0198 | NA | RM:474 | Scope note, no defect.
EDER-D-0199 | NA | RM:474 | Informational ADR reference.
EDER-D-0200 | NA | RM:474 | Contamination was already reverted, production delta 0.
EDER-D-0432 | PARTIAL | AFS-W7-15 | Same debt as D-0209.
EDER-D-0433 | NA | RM:564 | Historical note; TENANT-X has since closed.
EDER-D-0434 | NA | RM:475 | Bookkeeping commit only.
EDER-D-0449 | PARTIAL | AFS-W6-05 | Independent audit ACCEPTED (EC\ECS-S4-02\AUDIT_REPORT.md:96); RM:480 still says READY FOR AUDIT.
EDER-D-0450 | PARTIAL | AFS-W6-05 | Audit ACCEPTED SCOPED (same report:97); Redis variants unverified, RM:489 not updated.
EDER-D-0451 | NA | RM:476 | Scope note, no defect.
EDER-D-0194 | OPEN-UNOWNED | RM:497-500, RM:2126-2128 | Still no CONFIG-X-FINAL row. Document fix: add one row for 1e74c276.
EDER-D-0195 | NA | RM:497 | Co-ownership note; requalification is AFS-W7-05.
EDER-D-0196 | NA | RM:564 | Scope note; TENANT-X has since closed.
EDER-D-0197 | NA | RM:498, RM:2126 | Rejection and lineage are recorded as intended.
EDER-D-0185 | OPEN-UNOWNED | EC\ECS-S3-09\W4_ACCOUNTING_RECORD.md:128 | No owner or acceptance for live Redis. Smallest fix: Operator limitation record.
EDER-D-0186 | PARTIAL | AFS-W7-07 | R5 gates replayed, 37+5 passed (EC\ECS-S5-25, audit line 51); full suite still not run.
EDER-D-0187 | NA | RM:576 | Co-ownership note; EVOL-X is closed.
EDER-D-0188 | FIXED | RM:521, RM:528, RM:2149, RM:2155 | Table and ledger now agree: original rejected, parent closed through its descendant.
EDER-D-0189 | FIXED | RM:518 | R2 is closed with versioned persisted schemas.
EDER-D-0190 | OPEN-UNOWNED | RM:518, RM:520 | Same live Redis debt as D-0185.
EDER-D-0192 | OPEN-UNOWNED | RM:520, RM:2148 | Same live Redis debt as D-0185.
EDER-D-0191 | OPEN-UNOWNED | RM:526 | Static gates pass; live Redis is the same debt as D-0185.
EDER-D-0193 | PARTIAL | AFS-W7-07 | Same as D-0186.
EDER-D-0441 | PARTIAL | AFS-W5-01 | Gates independently replayed, 221 passed (EC\ECS-S5-37); pin is now 881, reclassification remains.
EDER-D-0273 | PARTIAL | AFS-W6-06 | Gate files independently replayed at ce8b857c1; closure-record audit missing (EC\ECS-S5-25 audit line 53).
EDER-D-0274 | OPEN-UNOWNED | R\tests\qualification\prod_q\test_prod_q_p0_integrity.py:235-251 | No POSIX run found; workflows never name prod_q. Fix: one recorded Linux run.
EDER-D-0275 | OPEN-UNOWNED | same file:305-307 | Skip says "ARCHITECTURE DECISION REQUIRED". Fix: record the limitation, or add a job object.
EDER-D-0276 | NA | RM:551 | Scope note, no defect.
EDER-D-0279 | PARTIAL | AFS-W6-06 | Replay supplied; audit of the closure record, lock and corrective remains (EC\ECS-S5-15 audit line 98).
EDER-D-0280 | FIXED | RM:559 | The row now declares the wording historical.
EDER-D-0281 | PARTIAL | AFS-W6-06 | P2 gate file replayed; closure-record audit missing.
EDER-D-0282 | OPEN-TASK | AFS-W7-15 | RM:560 still lists the exclusions; AFS-W6-06 audits the architecture scope.
EDER-D-0283 | NA | RM:560 | Scope note, no defect.
EDER-D-0286 | PARTIAL | AFS-W6-06 | P3 gate file replayed; closure-record audit missing.
EDER-D-0287 | OPEN-TASK | AFS-W7-15 | RM:561 still lists the exclusions, P3-ENV-01 included.
EDER-D-0438 | NA | RM:564 | Scope note, no defect.
EDER-D-0439 | NA | RM:575 | Co-ownership note; EBH-7 is closed (scoped).
EDER-D-0440 | PARTIAL | AFS-W5-01 | Same as D-0441.
EDER-D-0268 | OPEN-TASK | AFS-W5-04 | RM:563 still BLOCKED/OPEN; exclusion X-1, live part stays with PROD-Q.
EDER-D-0269 | OPEN-TASK | AFS-W5-04 | RM:562 still BLOCKED/OPEN; exclusions X-1 and X-2.
EDER-D-0270 | OPEN-TASK | AFS-W5-04 | RM:563: R7-Q not qualified, DIM6 and DIM17 open; exclusion X-1.
EDER-D-0271 | OPEN-TASK | AFS-W7-15 | CHK:237-248 still open.
EDER-D-0272 | NA | RM:565 | Intended restriction, not a defect.
EDER-D-0397 | OPEN-TASK | AFS-W7-16 | CHK:249-258 still open.
EDER-D-0398 | OPEN-TASK | AFS-W5-04 | RM:567; exclusion X-1.
EDER-D-0399 | OPEN-TASK | AFS-W6-07 | RM:567; Population E is open, AFS-W6-08 covers the audit runs.
EDER-D-0400 | NA | RM:567 | Table was superseded by the independent audit.
EDER-D-0401 | PARTIAL | AFS-W6-13 | QUAL-X accepted PASS_SCOPED only; the conditional regularisation remains.
EDER-D-0427 | PARTIAL | AFS-W6-13 | Fresh review ACCEPTED (EC\ECS-S5-34\INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md:9); the formal condition at RM:568 stands.
EDER-D-0428 | PARTIAL | AFS-W6-13 | Code and tests exist, recorded run 232 passed (same review:54); D7 durability, D8 and D9 wiring open.
EDER-D-0429 | PARTIAL | AFS-W6-13 | RM:568-569 now limit the label; the record debt itself remains.
EDER-D-0430 | PARTIAL | AFS-W6-13 | Limits are recorded at RM:568; the functional limits remain.
```

## Counts

| Verdict | Rows |
|---|---|
| FIXED | 12 |
| PARTIAL | 20 |
| OPEN-TASK | 11 |
| OPEN-UNOWNED | 10 |
| NA | 27 |
| UNPROVEN | 0 |
| **Total** | **80** |

## Points for the parent

- **Live Redis is one debt in four rows:** D-0185, D-0190, D-0191 and D-0192. DS-4 is formally done, but I found no decision in it that settles live Redis. One Operator limitation record would close all four; that decision is reserved to the Operator.
- **D-0275 needs a decision:** either an architecture decision or Operator acceptance of the Windows limitation. A wording change alone does not settle it.
- **D-0274 needs a Linux run:** a document edit can only record the limitation.
- **The enterprise campaign audits are not linked from the roadmap.** No roadmap line cites ECS-S4-01, ECS-S4-02 or ECS-S5-34, so D-0246, D-0449 and D-0450 look less advanced than they are.
- **D-0214:** the seam detection rules look for `compat` and shim wording, so they miss the `legacy` memory readers. AFS-W3-15 can pass while this debt stays unlisted.

## Cheap document fixes

**`RM`**
- 447: replace the "GOV-X2 remains future mandatory work" wording.
- 470 and 2071: cite the ECS-S4-01 acceptance with its limits (one-shot scheduling, SQLite store).
- 480 and 489: cite the ECS-S4-02 verdicts. The roadmap owner publishes closure. Gate q14 checks some of this text, so keep it green.
- 497-500: add a CONFIG-X-FINAL row (`1e74c276`).
- After 2042: add a HARNESS-W4-R1 row.
- After 2070: add EBH-3-R1 and EBH-3-R2 rows.
- 520 and 2148: point to the Redis limitation record once it exists.

**`Q\HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md`**
- 3, 178 and 180: add a pointer to the independent audit. Its finding F-07 also says the recurrence statement is stale.

**`Q\SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md`**
- 182: says the corrections await a re-check, but re-check 2 accepted them. Also reword "D1-D7 and D9 were corrected" (residual R7).

**`Q\QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md`**
- 574, 622, 1499, 1544 and 1658: still call the retry-storm warning tracked freeze debt. Add a pointer to the fix at 1193-1231.

**`SPEC`**
- Exclusion X-6: name the Mongo real-vendor evidence and, if accepted, live Redis.

**`R\tests\qualification\tenant_x\_replay_x_carrier_reconciliation.py`** (comments only)
- 19: the comment says 875 + 4 gives 880, but the sum is 879. One carrier is unexplained; check this under AFS-W5-01.
- 22: the stated delta (19 + 56 = 75) does not match the actual 81.

DONE: 80 rows

---

## Appendix E: Batch 4 (81 rows)

Source file: `eder-g09-batch4-verdicts.md` (verbatim below).

Static assessment only: I used reads and greps, and ran no tests. Checkout HEAD was 4cc2afcb9 at session start.

Path prefixes:
- `R` = `D:\Projekty\intergrax`
- `Q` = `R\docs\project\maintainers\qualification`
- `RM` = `R\docs\project\maintainers\plans\PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `SPEC` = `R\docs\project\maintainers\delivery-specifications\ARCH_FREEZE_DELIVERY_SPECIFICATION.md`
- `OD` = `Q\platform_domain_completeness\operator_decisions`

## Verdicts

Where a stage row only says "no FRZ promotion", I mapped it to the family's W7 task, as in batch 1.

```text
EDER-D-0431 | OPEN-TASK | AFS-W7-21 (RM:568) | SKILL-X has no FRZ promotion yet
EDER-D-0442 | PARTIAL | Q\AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md:34,35,128 | C-1/C-2 green in recorded run with --extra mcp; default venv exits 4 (:33); re-audit remains, AFS-W6-03
EDER-D-0443 | OPEN-TASK | AFS-W6-03 (SPEC:1002) | TOOL-LIFE-X independent re-audit residual (RM:569)
EDER-D-0444 | OPEN-TASK | AFS-W6-03 (SPEC:1002) | TOOL-LIFE-X independent re-audit residual (RM:569)
EDER-D-0445 | OPEN-TASK | AFS-W6-03 (SPEC:1002) | TOOL-LIFE-X independent re-audit residual (RM:569)
EDER-D-0446 | FIXED | Q\TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:47 | Document defect: P0 SHA corrected here and at RM:2234
EDER-D-0447 | OPEN-UNOWNED | Q\TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:87,114 | PROD-ACTIVATE not authorized; SPEC silent. Document fix: record as post-freeze, Operator-reserved
EDER-D-0448 | OPEN-TASK | AFS-W5-04 / AFS-W7-15 (RM:565) | PROD-Q live slice still open
EDER-D-0201 | OPEN-TASK | AFS-W6-03 (SPEC:1002-1004) | DIST-SCALE-X; spec sets a scoped ceiling and excludes the 14400 s soak
EDER-D-0202 | OPEN-TASK | AFS-W6-03 (SPEC:1002) | No independent DIST-SCALE-X audit result yet (RM:570)
EDER-D-0203 | OPEN-TASK | AFS-W6-03 (SPEC:1002) | DIST-SCALE-X re-audit residual (RM:570)
EDER-D-0204 | UNPROVEN | Q\CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:217,321 | Left undecided there; missing: what DS-6 asked. ARCH-FREEZE DS-6 shares only the label
EDER-D-0205 | OPEN-TASK | AFS-W7-21; live slice AFS-W5-04 | DIST-SCALE-X has no FRZ promotion (RM:570)
EDER-D-0217 | FIXED | Q\EBH_7_GAP_REGISTER.md:7 | GAP-RPL-51 closed, 56/56 qualified; independent re-verification is D-0218
EDER-D-0218 | OPEN-TASK | AFS-W7-04 | Independent replay re-verification still needed
EDER-D-0219 | PARTIAL | R\tests\qualification\ebh_5\test_ebh_5_reachability_gates.py:56-62 | Graph skip removed, no recorded run; SQLite recovery claim remains, AFS-W5-10 / AFS-W7-04
EDER-D-0220 | OPEN-TASK | AFS-W7-21 (RM:571) | EBH-5 has no FRZ promotion
EDER-D-0221 | OPEN-TASK | AFS-W7-21 (RM:572) | EBH-6 has no FRZ promotion
EDER-D-0222 | FIXED | RM:2237 | Document defect: EBH-6 ledger row now present
EDER-D-0206 | FIXED | R\tests\unit\runtime\architecture\test_npsc4_2_residual_compatibility_gate.py:262-311 | Allowlist refreshed; recorded run PASSED, Q\enterprise_campaign\ECS-S3-05\ECS_S3_05_RESIDUAL_NODES_RUN.md:21
EDER-D-0207 | OPEN-TASK | AFS-W7-21 (RM:573) | DUP-X has no FRZ promotion
EDER-D-0208 | OPEN-TASK | AFS-W6-04 | Cited evidence bundle exists only under untracked .tmp; fresh verdict needs its own evidence
EDER-D-0408 | FIXED | Q\EBH_7_GAP_REGISTER.md:8 | GAP-NPSC-10 closed; same recorded run as D-0206
EDER-D-0409 | OPEN-TASK | AFS-W7-21 (RM:574) | ROADMAP-REPLAY-X has no FRZ promotion
EDER-D-0410 | OPEN-TASK | AFS-W6-04 | Independent re-audit residual
EDER-D-0223 | OPEN-TASK | AFS-W7-21 (RM:575) | EBH-7 has no FRZ promotion
EDER-D-0224 | OPEN-TASK | AFS-W7-04 | Independent replay re-verification still needed
EDER-D-0231 | OPEN-TASK | AFS-W7-05 (RM:576) | EVOL-X freeze rows not settled
EDER-D-0232 | OPEN-TASK | AFS-W6-13 (SPEC:1094-1098) | EVOL-X independent residual still open (RM:576)
EDER-D-0233 | FIXED | RM:576 | Document defect: stage row corrected
EDER-D-0225 | PARTIAL | R\intergrax\platform\enterprise_audit\validators.py:207 | F-W3-001 fixed, KR-26 test recorded green; OPEN-BP-01 remains AFS-W4E-01, Path B AFS-W5-04 / AFS-W7-15
EDER-D-0226 | OPEN-TASK | AFS-W6-13 (RM:577) | ENT-AUDIT-X independent residual still open
EDER-D-0227 | OPEN-TASK | AFS-W7-05 | ENT-AUDIT-X freeze rows not settled
EDER-D-0228 | OPEN-TASK | AFS-W7-21 (RM:577) | ENT-AUDIT-X has no FRZ promotion
EDER-D-0253 | OPEN-TASK | AFS-W6-06 | R-P7-01..06, R-P8-01, LIM-RESEARCH open: Q\PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:120-126,130
EDER-D-0254 | OPEN-TASK | AFS-W2-03 (SPEC:218) | Process findings open at Q\PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:127-129; structural cause AFS-W4E-01
EDER-D-0255 | OPEN-TASK | AFS-W2-03 (SPEC:218) | P8 acceptance is an unsigned chat transcription: Q\mcp_server_x\MCP_SERVER_X_P8_CORRECTIONS_RECORD.md:29
EDER-D-0256 | OPEN-TASK | AFS-W7-21 (RM:578) | MCP-SERVER-X has no FRZ promotion
EDER-D-0002 | OPEN-TASK | AFS-W2-03 | R1-R13 scoped out without enumeration: Q\ARCH_FREEZE_B2_DEBT_REGISTER_RECONCILIATION.md:12
EDER-D-0013 | FIXED | R\.github\workflows\enterprise-audit.yml:56-57 | Platform audit has its own CI workflow; no run located; freeze-SHA runs are AFS-W6-08
EDER-D-0014 | FIXED | R\intergrax\platform\enterprise_audit\data\enterprise_audit_check_manifest.v1.json | Manifest exists with 91 check ids; no recorded run located
EDER-D-0015 | OPEN-TASK | AFS-W5-07 (SPEC:918) | Old baseline SHA remains: Q\INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md:10-14
EDER-D-0017 | FIXED | R\tests\qualification\ebh_5\test_ebh_5_reachability_gates.py:56-62 | Skip replaced by real source check; holds on reading, no recorded run located
EDER-D-0018 | NA | Q\ent_audit_x\ENT_AUDIT_X_FINAL_CORRECTIVE_IMPLEMENTATION_AND_B6_READINESS_PLAN.md:140 | Ruled out, manifest authoritative; no dedupe engine exists, shared entrypoints still serve several checks
EDER-D-0019 | OPEN-UNOWNED | R\docs\project\maintainers\audits\PLATFORM_WIDE_ENTERPRISE_AUDIT.md:1-10 | Still reads IMPLEMENTATION_PENDING. Document fix: one-line reference-only banner
EDER-D-0020 | FIXED | R\intergrax\platform\enterprise_audit\changed_since.py:95-99,160-162 | Fails closed on unmapped evol_x paths; tests exist, no recorded run located
EDER-D-0597 | FIXED | OD\DECISION-PDC-F56.md:5 | Decision recorded in tracked file
EDER-D-0598 | FIXED | OD\DELEGATION-PDC-CLOSE.md:5 | Delegation recorded in tracked file
EDER-D-0599 | FIXED | OD\DELEGATION-PDC-F56-F35.md:5 | Delegation recorded in tracked file
EDER-D-0600 | FIXED | OD\DELEGATION-PDC-P1-P3.md:5 | Delegation recorded in tracked file
EDER-D-0601 | FIXED | OD\DELEGATION-PDC-P6-ECAPFIX.md:5 | Delegation recorded in tracked file
EDER-D-0602 | FIXED | OD\DELEGATION-PDC-P6-IMPACT.md:5 | Delegation recorded in tracked file
EDER-D-0603 | FIXED | OD\DELEGATION-PDC-P6-MODEL.md:5 | Delegation recorded in tracked file
EDER-D-0604 | FIXED | OD\DELEGATION-PDC-P6-REPAIR.md:5 | Delegation recorded in tracked file
EDER-D-0605 | FIXED | OD\DELEGATION-PDC-P6-REPIN.md:5 | Delegation recorded in tracked file
EDER-D-0606 | FIXED | OD\DELEGATION-PDC-P7-ACT.md:5 | Delegation recorded in tracked file
EDER-D-0607 | FIXED | OD\DELEGATION-PDC-P7-REPAIR.md:5 | Delegation recorded in tracked file
EDER-D-0608 | FIXED | OD\DELEGATION-PDC-P7-REPIN.md:5 | Delegation recorded in tracked file
EDER-D-0609 | FIXED | OD\DELEGATION-PDC-RC-HANDOFF.md:5 | Delegation recorded in tracked file
EDER-D-0610 | FIXED | OD\DELEGATION-PDC-STANDING.md:5 | Delegation recorded in tracked file
EDER-D-0611 | FIXED | OD\DELEGATION-PDC-WAVE-1.md:5 | Delegation recorded in tracked file
EDER-D-0612 | FIXED | OD\DELEGATION-PDC-WAVE-2.md:5 | Delegation recorded in tracked file
EDER-D-0613 | FIXED | OD\DELEGATION-PDC-WAVE-3A.md:5 | Delegation recorded in tracked file
EDER-D-0614 | FIXED | OD\DELEGATION-PDC-WAVE-3B.md:5 | Delegation recorded in tracked file
EDER-D-0615 | FIXED | OD\DELEGATION-PDC-WAVE-3C.md:5 | Delegation recorded in tracked file
EDER-D-0616 | FIXED | OD\DELEGATION-PDC-WAVE-A.md:5 | Delegation recorded in tracked file
EDER-D-0617 | FIXED | OD\DELEGATION-PDC-WAVE-B.md:5 | Delegation recorded in tracked file
EDER-D-0618 | FIXED | OD\DELEGATION-PDC-WAVE2.md:5 | Delegation recorded in tracked file
EDER-D-0619 | FIXED | OD\OD-PDC-ADR-01.md:7,25 | Approved Option A, 2026-11-12
EDER-D-0620 | FIXED | OD\OD-PDC-ARCHF-01.md:7,26 | Approved Option A, 2026-11-12
EDER-D-0621 | FIXED | OD\OD-PDC-FRZ-01.md:7,26 | Approved Option A, 2026-11-12
EDER-D-0622 | FIXED | OD\OD-PDC-IIAC-SCOPE.md:7,47 | Approved Option A, 2026-11-12
EDER-D-0623 | FIXED | OD\OD-PDC-PATHB-01.md:7,25 | Approved Option A; decision only, live slice stays AFS-W5-04
EDER-D-0624 | FIXED | OD\OD-PDC-SCOPE-01.md:7,25 | Approved Option A, 2026-11-12
EDER-D-0625 | FIXED | OD\OD-PDC-SCOPE-02.md:7,25 | Approved Option A, 2026-11-12
EDER-D-0626 | FIXED | OD\OD-PDC-SCOPE-03.md:7,25 | Approved Option A, 2026-11-12
EDER-D-0627 | FIXED | OD\OD-PDC-SCOPE-04.md:7,25 | Approved Option A, 2026-11-12
EDER-D-0628 | FIXED | OD\OD-PDC-SCOPE-05.md:7,25 | Approved Option A, 2026-11-12
EDER-D-0629 | FIXED | OD\OD-PDC-SCOPE-06.md:7,25 | Approved Option A, 2026-11-12
EDER-D-0630 | FIXED | OD\OD-PDC-SCOPE-07.md:7,25 | Approved Option A, 2026-11-12
EDER-D-0631 | FIXED | OD\OD-PDC-SEQ-01.md:7,25 | Approved Option A, 2026-11-12
```

**Before you close D-0597 to D-0631:**
- FIXED means the decision is recorded in a tracked file. It does not mean the delegated work was verified.
- The closure condition (`Q\enterprise_debt_register\register.jsonl:836-837`) also requires a SHA-pinned link in the register row. That link still has to be added under AFS-W2-03.

## Counts

| Verdict | Rows |
|---|---|
| FIXED | 45 (10 stage or gap rows, 35 decision records) |
| PARTIAL | 3 (D-0442, D-0219, D-0225) |
| OPEN-TASK | 29 |
| OPEN-UNOWNED | 2 (D-0447, D-0019) |
| NA | 1 (D-0018) |
| UNPROVEN | 1 (D-0204) |
| **Total** | **81** |

Of the code or test rows marked FIXED, only D-0206 and D-0408 have a recorded run that I found. D-0013, D-0014, D-0017 and D-0020 rest on reading the source.

## Cheap document fixes by file

- **`RM`**
  - :573 and :574 still say the NPSC allowlist FAIL is retained.
  - :577 and :2242 still list F-W3-001 as open.
  - :570 should state what happened to DS-6 (D-0204).
- **`Q\ent_audit_x\ANNEX_F_GAP_REGISTER.md:77`**: remove GAP-P-03 and GAP-P-08 from "superseded", because both are still real.
- **`R\docs\project\maintainers\audits\PLATFORM_WIDE_ENTERPRISE_AUDIT.md:8`**: add a reference-only banner (closes D-0019).
- **`Q\TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:114`**: name the owner of OD-R4-G-A07-PROD-ACTIVATE (D-0447).
- **`Q\ROADMAP_REPLAY_X_NPSC_4_2_REPLAY_DISPOSITION.md:24`** and **`Q\DUP_X_NPSC_4_2_DUPX_EXCLUSION_RECORD.md:54-55`**: add a superseded note citing the ECS-S3-05 run.
- **`Q\EBH_7_NPSC_ALLOWLIST_REFRESH_RECORD.md:7,9`**: repair test paths broken by tab characters.
- **`Q\PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:131`** and **`Q\ent_audit_x\ENT_AUDIT_X_ARCH_FREEZE_HANDOFF.md:53`**: mark F-W3-001 fixed.
- **`Q\platform_domain_completeness\PDC_OPERATOR_DECISIONS.md`**
  - :21 still says OD-PDC-X-CLOSE is unsigned, but its record shows confirmation on 2026-11-16.
  - The register lists only two delegations (:19-20); add the rest.
- **`OD\OD-PDC-X-CLOSE.md:3`**: says "not signed", which contradicts :48 in the same file.
- **`Q\enterprise_quality_oversight\campaign_a\FINDINGS_REGISTER.md:179`**: EQOA-A2-028 is still shown OPEN although D-0446 is corrected.

DONE: 81 rows
