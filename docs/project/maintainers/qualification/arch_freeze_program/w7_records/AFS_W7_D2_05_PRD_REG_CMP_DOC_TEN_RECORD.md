# AFS-W7-17 D2-05 - PRD-07, REG-04, CMP-03 / D5-R002, PDC-D6-R019, DOC-02 (D6-R021 / D4-R019), TEN-11 (P21)

Item: AFS-W7-17 (package D2). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Code reference: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`; `git diff 62568be1..2f641205cc -- intergrax tests scripts` is empty. Local evidence: `D:/Projekty/intergrax/.tmp/proof/w7-05/m3pppp-evidence/` (executed tree `2299d6c0`, which differs from M3'''' only in `tests/unit/governance/test_claude_surface_unchanged.py`, see its `CLASSIFICATION.md`).
Sources of the gaps: audit reports `a2e91ac5` (PRD/REG), `a613e052` (TEN/CMP), `a4dfb841` (DOC).
Status: record of facts. No row is marked PASS; no qualification status is claimed; no criterion changes.

## 1. FRZ-PRD-07 - EQOA-A4-002 and HIST03-F-015

Gap (audit a2e91ac5): "no record found that settles EQOA-A4-002 (skill pin reports `is_durable=True`) or decides HIST03-F-015". Evidence the audit cites for the row: the P2-N02/D4 replay is green in P5.

### 1.1 EQOA-A4-002 (MEDIUM): skill execution pin stores reported `is_durable=True` unconditionally

- Delivered earlier by T-IGX-043-D (PR 1415): `docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-06/ECS_S3_06_DECISIONS.jsonl` carries a decision with disposition `DELIVERED_EARLIER` and the consequence text "EXECUTED: T-IGX-043-D (PR 1415)" for this item. The guard test is listed below.
- Test file: `tests/unit/skills/test_skill_execution_pinning_durability_guard.py` (red-first commits `fe1405db41`, `57ba75c9d6`; cases at l.166-211: a strict explicit pinning store without or with a non-bool `is_durable` is refused (l.170-172), and the store wiring asserts `is_durable is True` (l.187, l.193) or `is_durable is False` (l.202, l.208, l.211) according to the backing store).
- `AFS_W3_09_FC4_RED_FIRST_EVIDENCE.md` (item 1, EQOA-A4-002) is the AFS record of the same item. Residuals it keeps (red-first restart criterion, OPEN-ATT-1) are not what the A4-002 blocker states.
- Record: EQOA-A4-002 is settled as delivered (class: delivered, not a decision). Whether the row's replay set reproduces the guard at M3'''' is not shown here: no node of that file is in the P5 run list this record cites.

### 1.2 HIST03-F-015 (IMPLEMENTATION_GAP, HIGH) / OD-HIST03-B / EDER-D-0070

- The finding: `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` was RED in isolation at `ba07ebaa3` (6 of 7 failed: `ValueError 'wire_skill_execution_pinning_store accepts kv_store or document_store, not both'`), error text from `intergrax/skills/execution_pinning_persistence.py:492` (`HISTORICAL_REMAINING_EXACT_BLOCKERS.md` rows OD-HIST03-B and HIST03-F-015).
- Change that addresses it: T-IGX-032-A, "fix(skills): prefer KV when both pinning backends supplied" (`b6a056e7da`, red-first `ac8f966629`); test `tests/unit/skills/test_skill_execution_pinning_wiring_store_precedence.py` (resolver store precedence when KV and document backends coexist). EDER-D-0070 route note: "Wiring fixed; 13 passed at 75128ba94 (EC_Q1 receipt:17)".
- Evidence at M3'''': the P5 run (prod_q, `P5.xml`: 496 tests, 0 failures, 2 skipped POSIX-only P0 integrity nodes) contains 7 testcases of `tests.qualification.prod_q.test_prod_q_r1_r7_q_p2_c_http_execution_admission`, none failed or skipped, and the `test_p2_n02_reuse_d4_negative_matrix[...]` replay nodes.
- Record: at the M3'''' tree the finding does not reproduce (7/7 pass). The decision item OD-HIST03-B ("owner assignment, product change") is, by its own register text, a decision about who owns a product change; the product change landed (T-IGX-032-A). EDER-D-0070 keeps `package_status OPEN_NEEDS_OPERATOR` in `continuation/EDER_DECISION_MAP.json` and next action "closing review by a non-implementer on the cited evidence; independent audit G6". This record does not close EDER-D-0070.
- Row state: FRZ-PRD-07 `OPEN - D` until the independent audit accepts 1.1 and 1.2; the closing review of EDER-D-0070 is `OPEN - O` (who closes the register item). Update after this record was written: OD-AF-41 ruling 3 (Operator, 2026-12-21) sets the closing condition (the P2-C HTTP admission test passes at M3 with a committed log or JUnit, plus an independent audit); it does not close the row or the register item.

## 2. FRZ-REG-04 - evidence column

Gap: checklist l.273 (`PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, FRZ-REG-04 evidence cell is "-"). The audit graded the row PASS; this is a documentation note only. The checklist belongs to package D1: cross-package edit, see the final report.
Evidence to write into that cell (P6 qual_x, `.tmp/proof/w7-05/m3pppp-evidence/P6.xml`: 91 tests, 0 failures, 0 skipped): `tests/qualification/qual_x/test_qual_x_reg04_allowlist_minimality.py` with `test_reg04_real_allowlists_are_minimal_and_justified`, `test_reg04_unjustified_entry_fails`, `test_reg04_never_hit_entry_fails`, `test_reg04_inventory_covers_f11_gate_families`, `test_reg04_gate_registered_in_f11_selection` (names as listed by audit a2e91ac5; not re-read here beyond the file path).
Row state: `OPEN - D` (the cell edit belongs to D1). The Population E rollup (REG-01..03) is code work of the M3^5 package and is not touched here.

## 3. FRZ-CMP-03 - D8-R003 and D5-R002 (R2: E + D)

R2 (`OD-AF-28`): CMP-03 needs E + D. The E part: compat_x 434 passed at the M3'''' tree (`P3a_compat`), A1-011 is out of scope under R2. The D part is this section.

### 3.1 PDC-D8-R003: matrix versus audit report

| Source | Text |
| --- | --- |
| `platform_domain_completeness/PDC_DOMAIN_REQUIREMENTS_MATRIX.md:175` | "Versioning (business artifacts certified; run artifacts unversioned)", status PARTIAL, IMPLEMENTATION_COMPLETION, FRZ-CMP-03, blocker YES |
| `platform_domain_completeness/PDC_P7_D8_AUDIT_REPORT.md:39` | "Versioning; run artifacts append-only", PASS: "Both stores append (`put` versions, `get_version`, `list_versions`); SQLite primary key plus `BEGIN IMMEDIATE`. Delete removes all versions by design (see F-D8-05)." Tally at l.58 counts R003 among the 8 PASS rows |
| `PDC_GAP_REGISTER.md:143` | the gap that the matrix row carried: "run artifact version append-only" under `tests/qualification/pdc_x/d8` |

Reconciliation: the matrix description ("run artifacts unversioned") and status PARTIAL are the pre-B-D8 baseline; the P7 audit report is the later, row-level audit of the implemented state and grades R003 PASS with a named mechanism. The two sources do not describe the same time point. The matrix file is a baseline snapshot and is not regenerated here (it is read by `scripts/qualification/pdc_x_requirements.py`); this record is the reconciliation, and the matrix status is left as it is. `OPEN - D`: the independent audit decides whether the audit-report grade replaces the matrix status for the row.

### 3.2 PDC-D5-R002: dataset versioning with content digest

- Matrix `PDC_DOMAIN_REQUIREMENTS_MATRIX.md:106`: PARTIAL, IMPLEMENTATION_COMPLETION, `GoldenDatasetAsset` has a free-string version, FRZ-CMP-03 and FRZ-REG-06, blocker YES.
- Debt: `PDC_DEBT_REGISTER.md:84` (F-D5-09, LOW: "Dataset asset digest optional and unenforced", `intergrax/runtime/architecture/evaluation_assets.py`, "DEBT: `GoldenDatasetAsset` is not on a production path; keeps row PDC-D5-R002 PARTIAL") and `:220` ("PDC-D5-R002 | debt; row stays `PARTIAL` | F-D5-09").
- Disposition recorded: D5-R002 is an evaluation-dataset-version debt (`GoldenDatasetAsset`, not on a production path). It is not a schema-versioning property of the compatibility surface that FRZ-CMP-03 states. Whether D5-R002 is inside or outside FRZ-CMP-03 is not ruled in any decision found: the audit (a613e052, closing action 3) says that if it is inside, an Operator line is needed ("D5-R002 dataset-version debt is outside FRZ-CMP-03 (schema-versioning property)"). `OPEN - O`: that line is not in OD-AF-28 or OD-AF-38 rulings 1-8; this record does not substitute for it. Update after this record was written: OD-AF-41 ruling 2 (Operator, 2026-12-21) rules that the PDC-D5-R002 dataset-version debt is out of scope of FRZ-CMP-03 and FRZ-REG-06; the `OPEN - O` above is settled by that ruling, the row status is unchanged.

## 4. PDC-D6-R019 - doc pointer (FRZ-TEN-12 documentation part)

Gap (audit a613e052): "PDC-D6-R019 shows ABSENT at `pdc_x_requirements.py:1700` even though the xd cross-tenant tests exist and pass."
Facts: the row (`PDC_DOMAIN_REQUIREMENTS_MATRIX.md:141`, "Cross-tenant negative tests across D1-D8", ABSENT, ADVERSARIAL_COVERAGE_REQUIRED, "PDC-P6 (XD-02/06/10)", FRZ-TEN-12 and FRZ-SEC-01, blocker YES) names the test location as `{Q}/xd_02, xd_06, xd_10`. The test files that exist are under `tests/qualification/pdc_x/xd/`, with the cross-tenant tests of D6 and D8 beside them. In the P4 run at the M3'''' tree (`P4.xml`; P4 as a whole has 19 failures, all D3 provider-SDK ENV per `CLASSIFICATION.md`) these nodes all passed, 0 failed, 0 skipped:

| File | Passed |
| --- | --- |
| `tests/qualification/pdc_x/xd/test_xd_01_agent_model.py` | 5 |
| `.../xd/test_xd_02_agent_context.py` | 6 |
| `.../xd/test_xd_03_agent_governance.py` | 9 |
| `.../xd/test_xd_04_agent_host.py` | 3 |
| `.../xd/test_xd_05_host_background.py` | 4 |
| `.../xd/test_xd_06_background_security.py` | 5 |
| `.../xd/test_xd_07_model_context.py` | 4 |
| `.../xd/test_xd_08_evaluation.py` | 10 |
| `.../xd/test_xd_09_artifacts_context.py` | 9 |
| `.../xd/test_xd_10_artifacts_security.py` | 8 |
| `.../xd/test_xd_11_observability.py` | 14 |
| `.../xd/test_xd_12_evol_ent_audit.py` | 3 |
| `tests/qualification/pdc_x/d6/test_xd06_credential_revocation.py` | 5 |
| `tests/qualification/pdc_x/d6/test_xd06_delegation_widening.py` | 8 |
| `tests/qualification/pdc_x/d6/test_xd06_provider_boundary.py` | 6 |
| `tests/qualification/pdc_x/d8/test_xd10_tenant_and_ttl.py` | 6 |

Pointer for PDC-D6-R019 (the three XD ids the row names, XD-02, XD-06 and XD-10, are `xd/test_xd_02_agent_context.py`, `xd/test_xd_06_background_security.py`, `xd/test_xd_10_artifacts_security.py`; XD-06 also has the three `d6/test_xd06_*` files and XD-10 the `d8/test_xd10_tenant_and_ttl.py` file). The row's status text in the matrix and in `scripts/qualification/pdc_x_requirements.py:1700` is not edited here: the second is code read by the PDC-X gate (not an assigned file), the first is its generated twin. `OPEN - T/D`: the status change of PDC-D6-R019 from ABSENT is part of the M3^5 tenant package and the matrix regeneration; it is not claimed here. The tenant delta pin (FRZ-TEN-12, `TENANT_X_DELTA_PIN_SHA`) is code and also not touched here.

## 5. FRZ-DOC-02 and FRZ-SEC-07 - D6-R021 / D4-R019 reconciliation, SECURITY_ARCHITECTURE.md

R13 (`OD-AF-28`): approve closing the not-established items as named bounded limitations, and designate the new owner document `SECURITY_ARCHITECTURE.md` plus the existing satellite as the pair.

- Created by this package: `docs/project/architecture/SECURITY_ARCHITECTURE.md` (owner document) paired with `docs/project/maintainers/architecture/satellites/SECURITY_ARCHITECTURE_D1_D8.md` (satellite). The "Not established" items of checklist l.231 are recorded there as named bounded limitations (section "Bounded limitations").
- `docs/project/technical/DOCUMENTATION_MAP.md` l.22 previously said "no separate security architecture pair"; it now names the pair.

### 5.1 PDC-D6-R021 (matrix l.143: "Consolidated security architecture and threat model (no doc pair; broken IDENTITY_TRUST.md link)", PARTIAL, DOCUMENTATION_RECONCILIATION, FRZ-SEC-07 and FRZ-DOC-02)

Two parts in the row text. Part "no doc pair": addressed by the pair named above (document created; link from `GOVERNED_EXECUTION.md:969` already points to the satellite). Part "broken `IDENTITY_TRUST.md` link": not addressed. The satellite itself notes (section 1) that several hub documents under `docs/project/architecture/` link to `IDENTITY_TRUST.md`, a bare `IDENTITY_TRUST.md` under `docs/project/architecture/`, which does not exist there (the audit `docs/audit_results/2026-08-18/IDENTITY_TRUST.md` exists; the plan links were repointed in AFS-W7-05); its coverage is `EXECUTION_IDENTITY_AUTHORITY_MODEL`. Those hub links are not edited by this package. `OPEN - D`: fixing or retiring the `IDENTITY_TRUST.md` links is a separate docs edit outside the files assigned to D2; matrix status PARTIAL is not edited.

### 5.2 PDC-D4-R019 (matrix l.104: "Sandbox/shadow app isolation is not a universal production guarantee; plan marks APP-CON-8 Done", PARTIAL, DOCUMENTATION_RECONCILIATION, FRZ-SEC-07 and FRZ-DOC-02)

- `PDC_P7_D4_AUDIT_REPORT.md:65`: R019 PASS: "The bound is stated in the architecture (`TIER3_APPLICATION_ENVIRONMENT.md:271,561`) and in the main plan row (`plans/...:71-74`). Three satellite rows still say Done without the bound." Finding F-D4-09 (LOW aspect).
- Present tree: the satellite plan rows now carry the bound: `plans/satellites/TIER3_APPLICATION_ENVIRONMENT_embedded_detail.md` l.11, l.12 and l.60 read "**Done** *(lifecycle wiring only; not a universal production isolation guarantee, see the architecture)*"; the architecture row (`TIER3_APPLICATION_ENVIRONMENT.md:564`) reads "Partial - real manager; retention/cleanup host-dependent (APP-CON-8 gate)".
- Reconciliation: the three satellite rows that the audit found without the bound now carry it, so the bounded claim is stated consistently in architecture, main plan row and satellite. The matrix status PARTIAL is the earlier baseline and is not edited; `OPEN - D`: the independent audit confirms the three rows and grades.

Row state: FRZ-DOC-02 `OPEN - D` and FRZ-SEC-07 `OPEN - D` until the independent audit accepts the pair, the limitations and 5.1/5.2.

## 6. FRZ-TEN-11 - P21 MCP-SERVER-X against EX-D6-04

Gap (audit a613e052, class E): "PDC-D6-R017 (MCP exposure security) has not been run at M3''''. `tests/qualification/mcp_server_x` is not in any local run or CI job. `PDC_EXCEPTION_REGISTER.md:157` (EX-D6-04) still asks for a re-run with the `mcp` extra."
New evidence: run P21, `.tmp/proof/w7-05/m3pppp-evidence/P21_mcpx.log` and `P21_mcpx.xml`: `tests/qualification/mcp_server_x`, `uv run pytest` with the `mcp` extra, **183 passed** in 161.85 s, 0 failed, 0 skipped (the file list in the log includes `test_mcp_server_x_p5_qualification_batch.py`, `..._p6_qualification_batch.py`, `..._p6_reference_l3_qualification.py`, `..._p7_failure_injection_l3.py`, `..._p7_l3_invoke_security.py`, `..._p7_l3_protocol_subset.py`, `..._p7_l3_publication_discovery.py`). Tree: `2299d6c0` (see top).
Against EX-D6-04 (`PDC_EXCEPTION_REGISTER.md:157`, F-D6-19 INFO, PDC-D6-R017): the exception's reopen step is "Re-run the R017 evidence in an environment with the `mcp` extra now that MCP-SERVER-X is CLOSED; the P8 auditor decides". The re-run in an environment with the `mcp` extra exists now (183 passed). `OPEN - O`: "the P8 auditor decides" - whether the 183 passed nodes are the R017 evidence the exception names, and whether EX-D6-04 is lifted, is the auditor's decision and is not made here. The register `PDC_EXCEPTION_REGISTER.md` is not edited (it is read by `scripts/gates/check_pdc_partial_inventory.py`). In the matrix, PDC-D6-R017 stays PRESENT / BLOCKED_EXACT_REASON as the baseline text.
Row state: FRZ-TEN-11 `OPEN - E` closes when the auditor accepts P21 as the R017 evidence; no CI run of the same tests exists (the audit found none).
