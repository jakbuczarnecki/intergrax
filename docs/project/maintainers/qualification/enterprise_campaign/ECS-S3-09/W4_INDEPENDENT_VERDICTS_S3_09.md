# ECS-S3-09 independent verdicts on the 164 W4-routed dispositions

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (item ECS-S3-09; contract C-AUD).

Verifier: an `igx-implementer` sub-agent that implemented none of the W4 dispositions and changed no product code. Revision: `9ee4e6da555dd9e2a51e409fbdeb7537828d4723`. Each verdict was checked against current code and records at that revision; where only a test file or only part of the cited evidence was checked, the row says so and carries `CONFIRMED_SCOPED`.

Semantics: `CONFIRMED` = the disposition (including an exact blocker or a routed decision) is accurate now. `CONFIRMED_SCOPED` = accurate within the stated limit. `REJECTED` = the disposition is wrong now (delivery claimed but the condition persists, or the blocker is stale). A routed decision is not execution: confirming a routing does not mark the work delivered. No BLOCKS impact is changed here; a change to or from BLOCKS needs Operator decision D-2.

Not verified (left open and counted by the accounting): EQOA-A6-005, EQOA-A8-005, EQOA-A8-008.

Earlier history (preserved, not rewritten): V-AUD at `48385b368` (PR 1576) accepted 116 and rejected 48 of these 164; remediation PR 1577; re-verification passed 41 and failed 7 (A1-004, A7-016, A2-033, A2-036, A2-044, A2-046, A3-017); PR 1587 fixed A1-004 and A7-016; PR 1610 routed the consequences. The current verdicts below supersede the earlier ones for the accounting.

## V_AUD FAIL rows

- EQOA-A1-004 and EQOA-A7-016: CONFIRMED (fixed by PR 1587; successor wording note and SUPERSEDED marks present).
- EQOA-A2-033, A2-036, A2-044, A2-046 and EQOA-A3-017: REJECTED, the remediation did not hold (reasons in the table).

## Consequence routes (re-check)

The accounting holds 40 routed consequences, not 40 marked EXECUTED: 24 EXECUTED, 14 EXACT_BLOCKER, 2 ROUTED.

- EXECUTED, checked and accurate: A0-006 (ECAP script and test, test passed); A2-008, A2-020, A2-041, A2-042, A2-048, A2-050, A4-012, A4-013, A8-004, A8-021, A3-016 (roadmap section 2.6 text present); A2-022 (PROD-Q parent OPEN in the roadmap); A5-009 (both envelopes labelled pre-D7).
- EXECUTED, checked by tests only: A4-009, A4-024, A4-016, A8-003, A4-030, A4-032, A4-035, A4-036 (fail-closed and resolver tests passed; the EVIDENCE.md and ticket files cited by the routes were not opened). A4-017 and A4-019: selectors confirmed, but the review residuals are routed to ECS-S7-07, so only the selector part is executed.
- ROUTED: A2-034 (section 2.6 records C5/C8 and R-P7-04/06; R-P8-01 re-verification open at ECS-S7-07); A7-036 (owner row per chain not delivered, routed to ECS-S3-12 which is blocked).
- EXACT_BLOCKER (ECS-S7-07): A1-018, A2-037, A2-038, A2-040, A3-007, A3-008, A3-010, A3-022, A3-025, A6-002, A6-006, A7-019, A7-025, A8-013 are accurate as blockers, not as deliveries. A6-002 note: the permissive Approved regex still exists in sdd.py but no caller uses its result.

## Checks run

- `uv run pytest tests/unit/test_dependency_governance.py`: 6 passed.
- `tests/qualification/state_x/test_g02_citation_targets_exist.py`: 39 passed.
- Fail-closed, resolver, ECAP, role-separation and construction-ownership files in one run: 238 passed, exit 0.
- `test_wd_fast_promotion_disclosure`, `test_coverage_label`, `test_g01_ebh3_scan_roots`, `test_ebh_3_dependency_ownership_gate`: 44 passed.
- `tests/qualification/ent_audit_x/acceptance/test_e03_debt_gate_content.py`: 8 passed.
- `scripts/maintenance/check_agent_registry_bypass.py`: OK; `verify_iiac_manifest_corpus.py`: PASS; `scripts/enterprise_audit/build_impact_map.py --since-sha` exit 0 for four SHAs.

## Verdicts

| Finding | Verdict | Reason and evidence |
| --- | --- | --- |
| EQOA-A0-001 | CONFIRMED_SCOPED | Owner decision OD-REM-04 exists; execution is routed to ECS-S3-10..15. The EDER register exists (enterprise_debt_register/register.jsonl, 1073 rows) and qualification/README.md exists but is DRAFT not adopted; no import-linter config exists (tier gates are AST gates). Nothing is claimed as delivered, so the routing is accurate; delivery is not verified here. |
| EQOA-A0-002 | CONFIRMED_SCOPED | Owner decision OD-REM-04 exists; execution is routed to ECS-S3-10..15. The EDER register exists (enterprise_debt_register/register.jsonl, 1073 rows) and qualification/README.md exists but is DRAFT not adopted; no import-linter config exists (tier gates are AST gates). Nothing is claimed as delivered, so the routing is accurate; delivery is not verified here. |
| EQOA-A0-003 | CONFIRMED_SCOPED | Owner decision OD-REM-04 exists; execution is routed to ECS-S3-10..15. The EDER register exists (enterprise_debt_register/register.jsonl, 1073 rows) and qualification/README.md exists but is DRAFT not adopted; no import-linter config exists (tier gates are AST gates). Nothing is claimed as delivered, so the routing is accurate; delivery is not verified here. |
| EQOA-A0-004 | CONFIRMED_SCOPED | Owner decision OD-REM-04 exists; execution is routed to ECS-S3-10..15. The EDER register exists (enterprise_debt_register/register.jsonl, 1073 rows) and qualification/README.md exists but is DRAFT not adopted; no import-linter config exists (tier gates are AST gates). Nothing is claimed as delivered, so the routing is accurate; delivery is not verified here. |
| EQOA-A0-005 | CONFIRMED_SCOPED | Owner decision OD-REM-04 exists; execution is routed to ECS-S3-10..15. The EDER register exists (enterprise_debt_register/register.jsonl, 1073 rows) and qualification/README.md exists but is DRAFT not adopted; no import-linter config exists (tier gates are AST gates). Nothing is claimed as delivered, so the routing is accurate; delivery is not verified here. |
| EQOA-A0-006 | CONFIRMED | scripts/qualification/ecap_section_2c_gate.py exists and tests/unit/qualification/test_ecap_section_2c_gate.py passed in the verification run. |
| EQOA-A1-001 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-002 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-003 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-004 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-005 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-006 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-009 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-010 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-011 | CONFIRMED | Live Redis matrix is deferred in roadmap L520/L2148 with no acceptance record; blocker accurate. |
| EQOA-A1-013 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-014 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-018 | CONFIRMED | DP-42: DIST-SCALE-X stays BLOCKS, no waiver; exact blocker ECS-S7-07 recorded. |
| EQOA-A1-019 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-020 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-022 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-023 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A1-024 | CONFIRMED | Claim re-read against the roadmap, PROD-Q rows and the owner document at HEAD 9ee4e6da5; scoped closure stated, residual stays open. A1-004 additionally: owner script clean and successor wording note present in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A2-004 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-006 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-007 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-008 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-010 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-011 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-012 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-014 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-015 | CONFIRMED | Blocker accurate: L2018 cites only 324ad07d (DOCS TREE PIN), no audit record exists. |
| EQOA-A2-016 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-018 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-020 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-021 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-022 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-026 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-028 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-029 | CONFIRMED | EBH-6 register row E02-AUD-01 is still PENDING; blocker accurate. |
| EQOA-A2-032 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-033 | REJECTED | EBH-5/6/7 register rows are still not dispositioned while the row is labelled DELIVERED_EARLIER. |
| EQOA-A2-034 | CONFIRMED | C5/C8 and R-P7-04/06 recorded in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415); R-P8-01 re-verification routed to ECS-S7-07. |
| EQOA-A2-036 | REJECTED | B6 add6a6ce is relabelled but the Operator re-affirmation of ent-sign-w5-od-08 is not recorded. |
| EQOA-A2-037 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-038 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-039 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-040 | CONFIRMED | DP-44 plus G-SKILL scoped limitation in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415); exact blocker ECS-S7-07. |
| EQOA-A2-041 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-042 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-044 | REJECTED | W4/W5/W6 logs are not retained and not cited; the retain-or-cite condition is not met. |
| EQOA-A2-045 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-046 | REJECTED | HARNESS_W7 L144 still says the 7 failures of run #4 are unclassified and the DP-09 artefact is pending. |
| EQOA-A2-048 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A2-050 | CONFIRMED | Corrected text or note found in the cited owner document at HEAD (status-owner notes, DOCS TREE PIN labels, publication note, closeout lines; verify_iiac_manifest_corpus.py PASS for A2-006); roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415) for the closure-basis rows; exact blocker rows (A2-037/038) name ECS-S7-07 and PT-E05 test file exists. |
| EQOA-A3-001 | CONFIRMED | Checklist still holds PASS - SCOPED in the Status column; blocker accurate. |
| EQOA-A3-002 | CONFIRMED | Matrix is a snapshot at AUDIT_BASELINE_SHA a0624e28; regeneration at the freeze SHA is still open. |
| EQOA-A3-003 | CONFIRMED | PDC_INDEX states 172 rows. |
| EQOA-A3-005 | CONFIRMED | FRZ-EVOL-09 owner EBH-5 recorded, not the FRZ-PLG token. |
| EQOA-A3-006 | CONFIRMED | Checklist traceability annex L582 gives SHA and record for FRZ-EVOL-01..10 and HRN-03; mechanical count shows exactly those 10 PASS rows lacked a SHA. |
| EQOA-A3-007 | CONFIRMED | DP-64: nothing is LIVE before repository-owner actions; exact blocker ECS-S7-07. |
| EQOA-A3-008 | CONFIRMED | Per-row classification decided (OD-REM-06 C8); checklist rows still open; exact blocker ECS-S7-07. |
| EQOA-A3-009 | CONFIRMED | CTR-02/06 cite EBH-5/6 as owners. |
| EQOA-A3-010 | CONFIRMED | Per-row classification decided (OD-REM-06 C8); checklist rows still open; exact blocker ECS-S7-07. |
| EQOA-A3-014 | CONFIRMED | No settling record exists; blocker accurate. |
| EQOA-A3-015 | CONFIRMED | No GOV-X* rows in the checklist; TRC-12 marked HISTORICAL superseded. |
| EQOA-A3-016 | CONFIRMED | check_agent_registry_bypass.py printed OK (rc=0); ECS-S5-33 record shows 7 passed; historical bypass labelled in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A3-017 | REJECTED | HARNESS_FINAL records use section-13 selections without node IDs and row U transport parity is still an open residual. |
| EQOA-A3-018 | CONFIRMED | Checklist citation corrected; tests/qualification/state_x/test_g02_citation_targets_exist.py: 39 passed. |
| EQOA-A3-020 | CONFIRMED | EXE-03/04 and GOV-08 cite GX2 ids, EBH-4 and log entries. |
| EQOA-A3-022 | CONFIRMED | Per-row classification decided (OD-REM-06 C8); checklist rows still open; exact blocker ECS-S7-07. |
| EQOA-A3-023 | REJECTED | FRZ-REL-07 still omits TOOL-LIFE-X although TOOL-LIFE-X evidence covers REL-07; FRZ-REG-01..09 still name only QUAL-X as closer. |
| EQOA-A3-024 | CONFIRMED | Evidence cells of several OPEN rows are still '-' but per-row work items exist in arch_freeze_program/RW_PLAN.md and REG-10 is mirrored; disposition states exactly that. |
| EQOA-A3-025 | CONFIRMED | Per-row classification decided (OD-REM-06 C8); checklist rows still open; exact blocker ECS-S7-07. |
| EQOA-A3-026 | CONFIRMED | test_rw_gates_construction_ownership.py exists and passed; FRZ-BND-05 stays OPEN. |
| EQOA-A3-028 | CONFIRMED | Matrix JSON carries a point-in-time currency note; promotion stays with B7. |
| EQOA-A3-029 | CONFIRMED | Checklist traceability annex L582 gives SHA and record for FRZ-EVOL-01..10 and HRN-03; mechanical count shows exactly those 10 PASS rows lacked a SHA. |
| EQOA-A4-002 | CONFIRMED_SCOPED | Fail-closed behaviour re-run: the fc1/fc2/fc3, host LLM resolver and profile-projection test files passed (238 passed in one run, exit 0). The EVIDENCE.md and ticket files cited by the route were not opened, so the confirmation covers the tests only. |
| EQOA-A4-005 | REJECTED | Blocker is stale: tests/unit/test_dependency_governance.py gives 6 passed at HEAD 9ee4e6da5 and the dependency fix d7f35e9b5 is landed. |
| EQOA-A4-009 | CONFIRMED_SCOPED | Fail-closed behaviour re-run: the fc1/fc2/fc3, host LLM resolver and profile-projection test files passed (238 passed in one run, exit 0). The EVIDENCE.md and ticket files cited by the route were not opened, so the confirmation covers the tests only. |
| EQOA-A4-010 | CONFIRMED | GOVERNED_EXECUTION note states the scoped closures and what stays open. |
| EQOA-A4-011 | CONFIRMED | PLATFORM_FOUNDATION TL-FIX-A is still open; blocker accurate. |
| EQOA-A4-012 | CONFIRMED | Domain ownership recorded in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A4-013 | CONFIRMED | Domain ownership recorded in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A4-014 | CONFIRMED | Tier2Agent/RoutableTier2Agent documented in AGENT_CONTRACTS_AND_ASSEMBLY.md L211-212. |
| EQOA-A4-016 | CONFIRMED_SCOPED | Fail-closed behaviour re-run: the fc1/fc2/fc3, host LLM resolver and profile-projection test files passed (238 passed in one run, exit 0). The EVIDENCE.md and ticket files cited by the route were not opened, so the confirmation covers the tests only. |
| EQOA-A4-017 | CONFIRMED_SCOPED | Vision/selector fail-closed tests passed; the residuals of the T-IGX-043-C closure review (GR3/GR5 patch, scaffold notification_adapter=None, G6 audit, OpenCV OCR provenance) are not delivered but routed to ECS-S7-07, which is not an execution; the EXECUTED label covers only the selectors. |
| EQOA-A4-018 | CONFIRMED_SCOPED | Direct ollama imports remain only inside intergrax/llm_adapters/providers/; the Tier-0 multimedia and Tier-2 qualifier sites were not checked. |
| EQOA-A4-019 | CONFIRMED_SCOPED | Vision/selector fail-closed tests passed; the residuals of the T-IGX-043-C closure review (GR3/GR5 patch, scaffold notification_adapter=None, G6 audit, OpenCV OCR provenance) are not delivered but routed to ECS-S7-07, which is not an execution; the EXECUTED label covers only the selectors. |
| EQOA-A4-021 | CONFIRMED | MCP_SERVER.md header points to the roadmap row. |
| EQOA-A4-022 | CONFIRMED | TOOLS.md states 201 tools, 200 at TOOL-ENG closure. |
| EQOA-A4-023 | CONFIRMED_SCOPED | PLATFORM_PLUGINS.md and LLM_ADAPTERS cover model_call_attribution; the third package was not checked. |
| EQOA-A4-024 | CONFIRMED_SCOPED | Fail-closed behaviour re-run: the fc1/fc2/fc3, host LLM resolver and profile-projection test files passed (238 passed in one run, exit 0). The EVIDENCE.md and ticket files cited by the route were not opened, so the confirmation covers the tests only. |
| EQOA-A4-028 | CONFIRMED | DOCUMENTATION_MAP owner chain lines present (L18, L22, L35). |
| EQOA-A4-029 | CONFIRMED | MEMORY_ARCHITECTURE L6 scope label present. |
| EQOA-A4-030 | CONFIRMED_SCOPED | Fail-closed behaviour re-run: the fc1/fc2/fc3, host LLM resolver and profile-projection test files passed (238 passed in one run, exit 0). The EVIDENCE.md and ticket files cited by the route were not opened, so the confirmation covers the tests only. |
| EQOA-A4-032 | CONFIRMED_SCOPED | Fail-closed behaviour re-run: the fc1/fc2/fc3, host LLM resolver and profile-projection test files passed (238 passed in one run, exit 0). The EVIDENCE.md and ticket files cited by the route were not opened, so the confirmation covers the tests only. |
| EQOA-A4-033 | CONFIRMED | DOCUMENTATION_MAP owner chain lines present (L18, L22, L35). |
| EQOA-A4-035 | CONFIRMED_SCOPED | Fail-closed behaviour re-run: the fc1/fc2/fc3, host LLM resolver and profile-projection test files passed (238 passed in one run, exit 0). The EVIDENCE.md and ticket files cited by the route were not opened, so the confirmation covers the tests only. |
| EQOA-A4-036 | CONFIRMED_SCOPED | Fail-closed behaviour re-run: the fc1/fc2/fc3, host LLM resolver and profile-projection test files passed (238 passed in one run, exit 0). The EVIDENCE.md and ticket files cited by the route were not opened, so the confirmation covers the tests only. |
| EQOA-A4-038 | CONFIRMED | EVOL-X and ENT-AUDIT-X headers point to the roadmap row; PDC ownership matrix Locked; ADR-PDC-05 Accepted. |
| EQOA-A4-041 | CONFIRMED | agents/README lists the 5 agents; PLATFORM_FOUNDATION L112-113 point to QUAL-X and RI-01. |
| EQOA-A4-043 | CONFIRMED | PROOF_RECEIPTS citation policy L275 (DP-05) present. |
| EQOA-A4-046 | CONFIRMED | DOCUMENTATION_MAP owner chain lines present (L18, L22, L35). |
| EQOA-A5-001 | CONFIRMED | EBH-3 gate scan roots test (test_g01_ebh3_scan_roots.py) and test_ebh_3_dependency_ownership_gate.py passed (44 passed with the A6 files). |
| EQOA-A5-004 | CONFIRMED | EQO-W4 annotation present at W4_PARENT_RECERTIFICATION L221. |
| EQOA-A5-005 | CONFIRMED | Rows still lack b466e0a/b672811 citations; blocker accurate. |
| EQOA-A5-006 | CONFIRMED | Blocker accurate; for A5-008 scripts/check_no_upward_application_imports.py SCAN_ROOTS lists subdirectories, not all of intergrax/. |
| EQOA-A5-008 | CONFIRMED | Blocker accurate; for A5-008 scripts/check_no_upward_application_imports.py SCAN_ROOTS lists subdirectories, not all of intergrax/. |
| EQOA-A5-009 | CONFIRMED | Both DIST_SCALE_X capacity and failure envelopes carry the pre-D7 label (DP-62, EQOA-A5-009) at L3. |
| EQOA-A5-014 | CONFIRMED | EQO-A note at L60 of the PRE-ENT final matrix records that e46ddcef replaced the cell; settlement text kept (append-only). |
| EQOA-A6-001 | CONFIRMED | Blocker accurate; no settling record found. |
| EQOA-A6-002 | CONFIRMED_SCOPED | The permissive Approved regex still exists (sdd.py L45) but its result is discarded by both callers of load_ticket_and_plan, so nothing is gated; verify_iiac_delegation_refs.py still parses Approved lines (S7-07 scope). |
| EQOA-A6-003 | CONFIRMED | build_impact_map.py --since-sha exit 0 for 5ccb72fc, 318a4d83, e2d7a40b, f27bfaf2. |
| EQOA-A6-006 | CONFIRMED_SCOPED | PT-E03 debt gate content test passed (8 passed); live enforcement stays the exact blocker ECS-S7-07. |
| EQOA-A6-008 | CONFIRMED | test_coverage_label.py passed (44 passed together with the sibling files). |
| EQOA-A7-001 | CONFIRMED | Currency note or governance metadata annex present in the cited registers (EQO-W4, EDER ids) at HEAD. |
| EQOA-A7-002 | CONFIRMED | Gap register and DIAGNOSTIC_GAP_LEDGER carry currency notes; P1-ARCH-01 Closed (T-IGX-182-A) in the debt register L7. |
| EQOA-A7-004 | CONFIRMED_SCOPED | Currency note and the P1-ARCH-01 row settlement exist in ARCHITECTURE_DEBT_REGISTER.md; the evidence pointers of other closed rows were not re-derived. |
| EQOA-A7-006 | CONFIRMED | EBH-6 registers carry a currency note pointing to the current EBH-6 records. |
| EQOA-A7-008 | CONFIRMED | EBH_7_GAP_REGISTER L16 GAP-LAYER-L9 is OWNED - EBH-6 reuse; blocker accurate. |
| EQOA-A7-010 | CONFIRMED | GAP-PROD-Q-LIVE and GAP-WL7-4H still lack target records. |
| EQOA-A7-011 | CONFIRMED | Currency note or governance metadata annex present in the cited registers (EQO-W4, EDER ids) at HEAD. |
| EQOA-A7-012 | CONFIRMED | PDC_GAP_REGISTER is a generated byte-locked P2 snapshot; PDC_INDEX L33/L66 labels it superseded for verdict authority. |
| EQOA-A7-014 | CONFIRMED | OD-PDC-X-CLOSE settles only 18 exceptions and 13 debt rows, not the per-row re-verdict of 43; partial, blocker accurate. |
| EQOA-A7-015 | CONFIRMED | DP-49 answers only part of the finding; blocker accurate. |
| EQOA-A7-016 | CONFIRMED | D6-R014/D8-R019 are marked SUPERSEDED in the PDC matrix (V_AUD FAIL row now fixed). |
| EQOA-A7-017 | CONFIRMED | Blocker accurate; no settling record found. |
| EQOA-A7-018 | CONFIRMED | Blocker accurate; no settling record found. |
| EQOA-A7-019 | CONFIRMED | Per-row architecture/live classification (C8) decided; checklist rows still open; exact blocker ECS-S7-07. |
| EQOA-A7-020 | CONFIRMED | TRACE-X rows stay READY FOR AUDIT, SIGN-6 unpublished. |
| EQOA-A7-022 | CONFIRMED | MCP_SERVER_X_GAP_REGISTER.md now has the closing-task/SHA/state table (L92) with all 18 REQ-MCP rows (V-AUD REJECT fixed). |
| EQOA-A7-023 | CONFIRMED | Blocker accurate; no settling record found. |
| EQOA-A7-024 | CONFIRMED_SCOPED | HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md carries EQO-A notes; row contents were not re-derived. |
| EQOA-A7-025 | CONFIRMED_SCOPED | Only an extract of the delegation record is committed (CERT_DELEGATED_DECISIONS.json); master record and Operator re-affirmation are not published; exact blocker accurate. |
| EQOA-A7-026 | CONFIRMED_SCOPED | Pointer table still says approval lines live in tickets; ticket T-IGX-022-A carries an Approved line (only that ticket checked). |
| EQOA-A7-027 | CONFIRMED | EBH_5 register currency note says OD-EBH5-03/05/06 keep their status. |
| EQOA-A7-032 | CONFIRMED | Currency note or governance metadata annex present in the cited registers (EQO-W4, EDER ids) at HEAD. |
| EQOA-A7-033 | CONFIRMED | Register shows owner_status CONFIRMED but ECS-S3-12 records no row-level owner record; D-2 120-owner confirmation pending. |
| EQOA-A7-034 | CONFIRMED | 37 register rows still have severity UNRATED. |
| EQOA-A7-035 | CONFIRMED | Freeze SHA not reached. |
| EQOA-A7-036 | CONFIRMED_SCOPED | DP-49 decision exists; one owner row per carry-forward chain is not delivered and is routed to ECS-S3-12 (blocked); routing accurate. |
| EQOA-A8-001 | CONFIRMED | CRITIC_VERIFICATION.md is a legacy stub that preserves inbound links. |
| EQOA-A8-002 | CONFIRMED | MEMORY, OBSERVABILITY, RAG, UNIFIED_EXECUTION_RUNTIME hubs carry EQO-A scope-label notes. |
| EQOA-A8-003 | CONFIRMED_SCOPED | Profile-projection tests passed; ECS-S5-04 EVIDENCE.md not opened. |
| EQOA-A8-004 | CONFIRMED | Domain ownership recorded in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A8-007 | CONFIRMED | PLATFORM_FOUNDATION.md L119 now has section 'Failure, recovery and lifecycle ownership' (V-AUD REJECT fixed). |
| EQOA-A8-009 | CONFIRMED | AUTONOMOUS_WORK.md maturity note L45 and current-maturity row L59 present. |
| EQOA-A8-010 | CONFIRMED_SCOPED | ENTERPRISE_RELIABILITY_LAYER_IMPLEMENTATION_PLAN.md exists and the hub states target architecture (L14); pair-gate residual not re-checked. |
| EQOA-A8-011 | CONFIRMED_SCOPED | COMPAT_X is registered in capabilities/README.md L101; plan pair not checked. |
| EQOA-A8-012 | REJECTED | Blocker is stale: PROOF_RECEIPTS.md now has a 'Scope and operating facts' section (tenant scoping, retention owner decision, failure/recovery). |
| EQOA-A8-013 | CONFIRMED | Section 2.6 records ownership only for the domains it names; maturity claims of unmapped packages still lack roadmap/FRZ link; blocker accurate. |
| EQOA-A8-014 | CONFIRMED | DP-56/57 are generic; blocker accurate. |
| EQOA-A8-015 | CONFIRMED_SCOPED | COLLABORATIVE_WORK.md has Failure and Evidence/Observability owner sections; other cited hubs not checked. |
| EQOA-A8-016 | CONFIRMED | PLATFORM_PLUGINS.md EQO-A note states FRZ-PLG-01..08 are OPEN. |
| EQOA-A8-017 | CONFIRMED | ARTIFACT_LIFECYCLE.md carries the reopen-condition table (L60-62). |
| EQOA-A8-018 | CONFIRMED | SCENARIO_FACTORY plan hub now says ADR-SFX-001..006 published as Proposed (PR 486) (V-AUD REJECT fixed). |
| EQOA-A8-019 | CONFIRMED | check_docs_domain_pairs.py has _check_unindexed_features and calls it (L78, L219). |
| EQOA-A8-021 | CONFIRMED | Domain ownership recorded in roadmap section 2.6 (PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md L388-415). |
| EQOA-A8-022 | CONFIRMED | MCP_SERVER_X_ARCH_FREEZE_HANDOFF.md carries R-P7-01..06 and R-P8-01. |
| EQOA-A8-023 | CONFIRMED_SCOPED | EVOL_X_CHANGE_SAFETY.md has the cross-cutting rule cells; LANGCHAIN_INDEPENDENCE not re-derived. |
