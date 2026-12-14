# AFS-W2-03-P30 agent follow-up record

Item AFS-W2-03-P30 (follow-up to PR A, merged as 2007). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. Base: `origin/development` at 562056a8d. Authority: the Operator's order of 2026-12-14 (every register change an agent may make; individual conditions, mandatory evidence and independent audits kept; no risk and no real defect accepted automatically).

This record reads no audit. Nothing here is "independently verified". It changes one register field class only: evidence lines appended to `current_head_evidence` of 20 rows (`EDER_REGISTER_EDITS_AFS_W2_03_P30_FOLLOWUP.jsonl`, built by `build_eder_agent_edits_p30_followup.py`, applied by `apply_eder_agent_edits_p30.py --edits`). No state, rating, criterion, owner or audit need changes.

## 1. Rows left to PR 2020

PR 2020 (`af-w2-03-p30-operator-register`) edits 218 rows, its record files and four test files. None of those rows is touched here. Named in the order, skipped for this reason: D-0403, D-0408 (triage fields and the P39 runs), D-0206, D-0236, D-0459 (unrated), D-0077, D-0081, D-0240, D-0234, D-0524, D-0528, D-0532 (text rows of PR 2014), F-0120, F-0143, F-0187, F-0189, F-0193, F-0194 (primary rows of the OPD-04 findings A4-011, A4-034, A7-008, A7-010, A7-014, A7-015). The P39 runs for D-0403 (chaos script of the P0 errata exits 0 at e9145de37 with 5 checks, Q01/Q03 gates 64 passed, nothing claimed on F-01) and D-0408 (33 passed) are recorded by item P39, not re-run here.

The one overlap with PR 2020 that was ordered: the D-0549 line of `tests/unit/qualification/test_eder_p30_agent_edits.py` (review note 3). It is a one-token change in the `MUST_NOT_BE_NO` tuple; PR 2020 changes other lines of the same file.

## 2. Review notes on PR A

1. The sentence "no state changes" in the PR A record was wrong: the triage tool derived the state after the edits and three rows moved from INGESTED to TRIAGED (INGESTED 502 to 499, TRIAGED 337 to 340, measured against the register before PR A). Corrected in `EDER_OPERATOR_DECISION_RECORD_AFS_W2_03_P30.md`.
2. `EDER_P30_GATE_RUNS.txt` holds INGESTED 499 and TRIAGED 340. The register on `development` (562056a8d) still measures 499 and 340 with `ec_register_triage.py --check`, so the file is annotated with that measurement and the move of three rows; the counts 498 and 341 named in the order were not found on `development`.
3. D-0549 added to `MUST_NOT_BE_NO` (it is in `AUDIT_YES`, class Y1, and the register holds `yes`).

## 3. Rows with complete evidence (order step 2): none moved

The records the order names (the AFS-W2-03 P36 and P37 records and the P31 reader record in this directory) do not exist in the repository: not in `eder_triage/`, not in any local or remote branch (`git log --all`), not in a merged PR. Without a preserved independent audit artefact no row with `needs_independent_audit: yes` may close, and no row may be closed on a record that is not there. No R2 close and no triage field is applied. The rows named as staying open (D-0011, D-0524, D-0528, D-0532, D-0217, F-0136, D-0083, D-0082, F-0048, D-0364, D-0371, F-0116, D-0646, F-0111, F-0140, F-0141, F-0149) are unchanged except for evidence lines on D-0011 and F-0048. A follow-up becomes possible once the three records are committed.

## 4. Evidence lines

| rows | evidence |
|---|---|
| D-0012, D-0011, F-0086, F-0109, F-0139, F-0057, F-0010, F-0030, F-0044, F-0085 | PR 2014, merge ed8793345 (text corrections; the PR table gives the condition met per row) |
| F-0015, F-0234, F-0048, F-0089, F-0095, F-0130 | PR 2019, merge f04eadebe |
| F-0098 | PR 2017, merge 00b43ddbc1390416b78ff7422687e2c31ae8fa77; stays open, audit need yes |
| D-0070, D-0740, D-0742 | runs in section 5 |

No line claims a reader who is not the author; none closes a row. F-0032 and F-0047 were listed by PR 2019 as not edited and get no line.

## 5. Runs (`EDER_P30_FOLLOWUP_GATE_RUNS.txt`)

- D-0070: `test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` 7 passed at ab491682cee44ac2c15e5ef136e23673e496020f. The row stays open: its condition also needs the Operator ruling OD-HIST03-B in a tracked record and an independent audit (HIGH).
- D-0740, D-0742: a run of the whole `tests/qualification/state_x` directory is refused outside Operator mode, so 8 files were run (the files changed after bd54941d9 plus the two parents of changed supports): 249 passed, 1 skipped (baseline worktree 4ed4c01d3 absent). D-0740 needs the stage tests run and the log linked from the roadmap row; D-0742 needs a delta audit or re-acceptance or a restricted roadmap claim. Both stay open.

## 6. New rows: not added

Both facts were checked in the code at ab491682c.

- `intergrax/runtime/adaptive/agent_design_search/sqlite_aggregate_accounting.py` lines 29-55: the tables `adas_budget_scopes` and `adas_budget_executions` are created by `CREATE TABLE IF NOT EXISTS` with no schema version, no `user_version` and no version table in the file.
- `intergrax/applications/cli/doctor_diff_app.py:25` and `doctor_health_app.py:25` call `importlib.import_module("shipped_product_manifest_catalog")`; that module is `applications/shipped_product_manifest_catalog.py` (Tier 3), imported by name from files inside `intergrax/` (Tier 0). This is the second dynamic-import path behind D-0084 (whose file `product_manifest_registry.py` no longer contains an `import_module`).

Adding a row changes the pinned 1073-row count asserted by `test_ecs_s3_14_exceptions.py`, `test_ecs_s3_15_disposition.py`, `test_ec_register_triage.py` and `reconcile_eder.py`, whose snapshots and tables are a campaign deliverable; that edit set was not made in a PR that runs next to PR 2020. Proposed rows (owner ARCH-FREEZE proposed, severity left to the rating step, impact CONDITIONS proposed, next_track CODE_FIX): N-0005 "ADAS budget tables carry no schema version" and N-0006 "second dynamic import of a Tier-3 module in the doctor CLI (D-0084 sibling)".

## 7. The 12 unrated rows: assessed, not applied

`test_ecs_s3_09_w4_accounting.py` asserts that exactly 12 rows are unrated and not proposed HIGH (the rows named in the blocker text of A7-034), and PR 2020 edits that test. Rating any of the 12 here would break that assertion on the merged result, and the test and the W4 record text are in PR 2020's write set. The assessments, from each row's own evidence read at its cited SHA (258bbf6ab) with the rubric `SEVERITY_RATING_RUBRIC.md`:

| row | assessment |
|---|---|
| D-0079 | LOW: Q-09 is an optional queued decision about a QUAL-X chaos-script defect (qualification tooling, production_impact LOCAL); no supported behaviour at risk. |
| D-0178 | LOW: the roadmap (line 499 at the cited SHA) states that live-scoped FRZ-PRD rows stay OPEN until the PROD-Q live slice, "not a waiver"; the freeze is architecture-scoped, no live path is claimed. |
| D-0428 | MEDIUM: SKILL-X is accepted for install/bind/enable only; disable, remove and upgrade are unsupported and untested (scope note F-04, roadmap line 487): a lifecycle control without proof, disclosed in the acceptance. |
| N-0002 | INFO: closed; independent verification at a84fa5e36 records the closure condition met. |
| D-0177, D-0179, D-0204 | stay UNRATED: the cited roadmap lines at the cited SHA do not carry the claim (FIND-VBN-PARTIAL, E2B/Modal/Daytona, DS-6 are not on lines 499, 386, 489). |
| D-0393 | stays UNRATED: the cited line (2125) is dated 2026-10-18 ("not implemented/qualified") and `test_prod_q_r1_r7_q_impl_01_stable_create_invocation_identity.py` exists at this head; the present state is not established. If the direction is still unimplemented, a duplicate side effect on retry would suggest HIGH, an Operator rating. |
| D-0518 | stays UNRATED: the only evidence is `ws:A2/cert_rows.jsonl`, not tracked, cannot be opened. |
| D-0206, D-0236, D-0459 | in PR 2020. |

HIGH or BLOCKER proposals for the Operator: none applied; D-0393 conditional on re-verification (above).

## 8. OPD-04 closing criteria (findings A4-011, A4-034, A7-008, A7-010, A7-014, A7-015, A7-018, A7-023)

Register rows: A4-011 F-0120, A4-034 F-0143, A7-008 F-0187, A7-010 F-0189, A7-014 F-0193, A7-015 F-0194, A7-018 F-0197, A7-023 F-0202. Every one has a non-empty closure condition, so none is filled (criteria are written where empty, never rewritten). F-0120, F-0143, F-0187, F-0189, F-0193, F-0194 are in PR 2020; F-0197 and F-0202 are free and listed only. The corrected criteria (to be recorded by ARCH-FREEZE):

- A4-011: the owner document states what EBH-3/4 certified, citing the EBH-3/4 records at exact SHAs (or TL-FIX-A closed by an executable classifier), names one layer-boundary owner, cross-links the other two layer-rule documents, in one change.
- A4-034: both retry budgets are recorded as "not qualified"; any product reference to either reopens the row.
- A7-008: evidence at a named SHA for each of GAP-TEN-SEM-854, GAP-FRZ-IMPACT, GAP-LAYER-L9 and GAP-LOCAL-UNTRACKED.
- A7-014: a re-verdict per row by a reader who did not write the PDC-X evidence.
- A7-018: each Q item reassigned or shown done with its commit.
- A7-023: an owner and a resolvable record id for each ownerless entry; no ticket id.

## 9. Identity cross-reference

This table is agent-written. It decides nothing and accepts nothing. It only connects the two identifiers of the same register row: the reg_id, under which the Operator record `EDER_OPERATOR_REGISTER_RECORD_AFS_W2_03_P30_B.md` (pinned at cdf5fe6bd696d34452092cb92b2d2a52a1b7b137) names the row, and the origin id (and entry id) that the register row carries in its `origin` and that the ECS-S3-14 checker searches for in the files cited in `source_evidence`. The decision is the Operator record, not this table. Each origin id below was copied from the `origin` of the row with that reg_id; each linked passage is the one bullet of the Operator record that names that reg_id and accepts that row (EXCEPTION_ACCEPTED; for the first four rows in the OPD-03 and the two process_enforced / limitation groups as printed there).

| reg_id | origin id | entry id | passage of the Operator record |
|---|---|---|---|
| EDER-F-0019 | EQOA-A1-011 | none | line 29 (section "EXCEPTION_ACCEPTED limitations (OPD-03)") |
| EDER-F-0020 | EQOA-A1-012 | none | line 30 (same section); the Operator decision itself is OPD-03 in `enterprise_campaign/OPERATOR_DECISIONS_2026-12-14.md`, which names A1-012 (lines 26 and 74) |
| EDER-F-0196 | EQOA-A7-017 | none | line 24 (section "EXCEPTION_ACCEPTED (Q1, Q2, Q6, card C3)") |
| EDER-F-0204 | EQOA-A7-025 | none | line 25 (same section) |
| EDER-D-0535 | G4-0395 | A2-LIM-0396 | line 22 (same section) |
| EDER-D-0562 | G4-0446 | A2-LIM-0447 | line 23 (same section) |
