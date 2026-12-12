# DW2 A3-019 - the 47 PASS rows: proof, evidence SHA, scope drift, partial rerun

Item ECS-S5-27-DW2, finding A3-019 (WB12, area record ECS-S5-26). Revision: `6e0837090cf3301c1fb28e72c70fd3f24b846022` (origin/development).
Data: `DW2_A3-019_PASS_ROWS.jsonl` (one object per row). No result below was assumed; the rerun is the log named at the end.

## 1. Method
- Rows: `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, rows `FRZ-(EXE|GOV|CTL|REC|HRN)-nn` with CURRENT_STATUS `PASS` (same selection as the ECS-S5-26 probe): 47 rows (EXE 7, GOV 10, REC 10, CTL 12, HRN 8).
- Proof: the matrix TEST_ID is the same generic text `ENT-A / stage pytest` for all 47 rows, so the matrix names no test node per row. The only per-row proof source is the evidence cell of the same row in `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (stage names, certification documents, two cited test paths: `tests/qualification/governance/gov_x2/catalog.py` and `tests/qualification/state_x/_state_x_final_parent_qualification_tests.py`).
- Evidence SHA: matrix column ACCEPTED_EVIDENCE_SHA (`-` = unbound). Scope drift: `git rev-list <sha>..HEAD -- intergrax agents applications` (commits) and `git diff --name-only <sha> HEAD -- intergrax agents applications` (files). This is the whole product tree, not the row's CODE_PATH, so it is an upper bound; no per-row narrowing was made.

## 2. Result
- SHA recorded: 28 rows bound, 19 rows unbound (EXE-03..06, REC-01..04, 06, 07, 09, 10, HRN-02..08). All 28 bound SHAs resolve in git (7 distinct: e2d7a40b, 27af801b, a5974451, 3e1c82f2, bcd81570, 318a4d83, 6c084678).
- Scope since the SHA: every bound row has 969 to 1039 product commits and 1659 to 1970 changed product files since its SHA. No bound row is current.
- Proof per row: stage-level only (see table, column Stages). 17 rows cite GOV-X2, 10 cite STATE-X, 3 cite CTRL-X by name, 12 CTL rows are bound to the CTRL-X SHA `318a4d83`, 8 HRN rows cite HARNESS-FINAL or none. No row has a node-level proof in the matrix.

| FRZ row | Evidence SHA | Product commits / files since | Stages named in checklist | Suite rerun below |
|---|---|---|---|---|
| FRZ-EXE-01 | e2d7a40b291c | 993 / 1703 | GOV-X1, GOV-X2, GX2-01, GX2-03, GX2-18 | gov_x2 |
| FRZ-EXE-02 | 27af801bec91 | 1039 / 1970 | GOV-X1, GOV-X2, GX2-03, HARNESS-W5, HARNESS-W6 | gov_x2 |
| FRZ-EXE-03 | unbound | - / - | CTRL-X, EBH-4, GOV-X2, GX2-18, HARNESS-FINAL | gov_x2, ctrl_x |
| FRZ-EXE-04 | unbound | - / - | CTRL-X, EBH-4, GOV-X2, GX2-01, GX2-03 | gov_x2, ctrl_x |
| FRZ-EXE-05 | unbound | - / - | GOV-X2, GX2-07 | gov_x2 |
| FRZ-EXE-06 | unbound | - / - | GOV-X2, GX2-08, GX2-19 | gov_x2 |
| FRZ-EXE-07 | 27af801bec91 | 1039 / 1970 | GOV-X1, GOV-X2, GX2-18, HARNESS-W5, HARNESS-W6 | gov_x2 |
| FRZ-GOV-01 | a59744517b92 | 1030 / 1961 | GOV-X1, GOV-X2, GX2-01, HARNESS-W5, HARNESS-W6 | gov_x2 |
| FRZ-GOV-02 | a59744517b92 | 1030 / 1961 | GOV-X1, GOV-X2, GX2-02, GX2-03, GX2-06 | gov_x2 |
| FRZ-GOV-03 | 27af801bec91 | 1039 / 1970 | GOV-X1, GOV-X2, GX2-07 | gov_x2 |
| FRZ-GOV-04 | a59744517b92 | 1030 / 1961 | GOV-X1, GOV-X2, GX2-07, GX2-08, HARNESS-W6 | gov_x2 |
| FRZ-GOV-05 | 27af801bec91 | 1039 / 1970 | GOV-X1, GOV-X2, GX2-09, GX2-10 | gov_x2 |
| FRZ-GOV-06 | 27af801bec91 | 1039 / 1970 | GOV-X1, GOV-X2, GX2-04, GX2-11, GX2-12 | gov_x2 |
| FRZ-GOV-07 | a59744517b92 | 1030 / 1961 | GOV-X1, GOV-X2, GX2-03, GX2-09, GX2-20 | gov_x2 |
| FRZ-GOV-08 | 27af801bec91 | 1039 / 1970 | CTRL-X, EBH-4, GOV-X1, GOV-X2, GX2-10 | gov_x2, ctrl_x |
| FRZ-GOV-09 | a59744517b92 | 1030 / 1961 | AW-7C-P1-ARCH, GOV-X1, GOV-X2, GX2-07, GX2-17 | gov_x2 |
| FRZ-GOV-10 | a59744517b92 | 1030 / 1961 | GOV-X1, GOV-X2, GR-12-FINAL, GX2-16, INT-CONFIG-REAL-X-CERT | gov_x2 |
| FRZ-REC-01 | unbound | - / - | STATE-X | state_x_final_parent |
| FRZ-REC-02 | unbound | - / - | SKILL-X, STATE-X | state_x_final_parent |
| FRZ-REC-03 | unbound | - / - | STATE-X | state_x_final_parent |
| FRZ-REC-04 | unbound | - / - | SKILL-X, STATE-X | state_x_final_parent |
| FRZ-REC-05 | 3e1c82f224a9 | 969 / 1659 | STATE-X, STATE-X-R6 | state_x_final_parent |
| FRZ-REC-06 | unbound | - / - | STATE-X, TRACE-X-P5-R2-P2 | state_x_final_parent |
| FRZ-REC-07 | unbound | - / - | STATE-X | state_x_final_parent |
| FRZ-REC-08 | bcd8157065cc | 969 / 1659 | STATE-X, STATE-X-R5, STATE-X-R5-Q1 | state_x_final_parent |
| FRZ-REC-09 | unbound | - / - | STATE-X | state_x_final_parent |
| FRZ-REC-10 | unbound | - / - | STATE-X | state_x_final_parent |
| FRZ-CTL-01 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-02 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-03 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-04 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-05 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-06 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-07 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-08 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-09 | 318a4d835534 | 985 / 1683 | SKILL-X | ctrl_x |
| FRZ-CTL-10 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-11 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-CTL-12 | 318a4d835534 | 985 / 1683 |  | ctrl_x |
| FRZ-HRN-01 | 6c084678fdd6 | 996 / 1709 | HARNESS-FINAL | none |
| FRZ-HRN-02 | unbound | - / - |  | none |
| FRZ-HRN-03 | unbound | - / - | HARNESS-W6 | none |
| FRZ-HRN-04 | unbound | - / - | HARNESS-FINAL | none |
| FRZ-HRN-05 | unbound | - / - | HARNESS-FINAL | none |
| FRZ-HRN-06 | unbound | - / - | HARNESS-FINAL | none |
| FRZ-HRN-07 | unbound | - / - | HARNESS-FINAL | none |
| FRZ-HRN-08 | unbound | - / - | HARNESS-FINAL | none |

## 3. Rerun (one run, 5 files)
Command (as run, one shell, output to a log):
`uv run pytest tests/qualification/governance/gov_x2/test_gov_x2_qualification_batch.py tests/qualification/governance/gov_x2/test_gov_x2_proof_replay_gates.py tests/qualification/control_planes/ctrl_x/test_ctrl_x_qualification_batch.py tests/qualification/control_planes/ctrl_x/test_ctrl_x_proof_replay_gates.py tests/qualification/state_x/_state_x_final_parent_qualification_tests.py -q`
Result at `6e0837090`: exit 0, 58 passed in 117.98 s. Log: `.tmp/session/ecs-s5-27-dw2/pytest.log` (untracked). One attempt with an extra `-p no:cacheprovider` option exited 4 (config error, no tests ran) and was discarded; the run above is the only one that executed tests.
Claim: `igx_goal test-claim` answered `run` for the 5 files. `test-record` was not written: it needs a JUnit file and the run was made without `--junitxml`, and a second run is outside the one-run limit.
What the pass shows: the GOV-X2, CTRL-X and STATE-X final-parent stage suites are green at this revision (the suites that the 17 rows naming GOV-X2, the 15 rows naming or bound to CTRL-X and the 10 rows naming STATE-X point at; some rows are in more than one group). It does not show that each row's own requirement holds: the suites are stage batches, not row tests.

## 4. Left for ECS-S6-01
- Rows with no rerun: HRN-01..08 (HARNESS-FINAL, evidence SHA 6c084678 or unbound). Proving suites sit under `tests/qualification/harness_01`, `harness_02`, `host_01`, `bg_01`, `sched_01`, `session_01`, `inspect_01`; which of them proves which HRN row is not recorded in matrix or checklist, so a row-to-file map has to be fixed first.
- Rows rerun only through a stage batch (all 39 others): a row-level proof needs a TEST_ID per row in the matrix (ARCH-FREEZE owner).
- Exact command for the unrun part (Operator-mode budget, one run): `uv run pytest tests/qualification/harness_01 tests/qualification/harness_02 tests/qualification/host_01 tests/qualification/bg_01 tests/qualification/sched_01 tests/qualification/session_01 tests/qualification/inspect_01 -q > .tmp/session/ecs-s6-01/harness.log 2>&1` (directory-level, not run here: more than 15 files).
- Decision: requalification at a current pinned SHA and the row-level TEST_ID belong to the ARCH-FREEZE evidence reconciliation owner; no row status was changed here.
