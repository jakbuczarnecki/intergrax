# AFS-W7-03 ECAP section 2.C independent verdict at M3'

- Auditor: independent read-only igx-reviewer (Read/Grep/Glob only; not a producer of the evidence), 2026-12-19. Saved verbatim in substance by the orchestrator (the auditor has no write tool).
- Subject: M3' = 4ca3faaa6c935424ecfb4ac027ae6222317cb412 (OD-AF-14A). Evidence: GHA run 50449062897 (enterprise-audit-nightly.yml, mode FREEZE, branch qual/w7-02-m3prime = 4ca3faaa, success); ecap_2c_classification.json (empty, 0 findings); ecap_2c_gate_run.txt (exit 0); ecap_2c_verdict.json.

## Checks
1. Report contract holds: audit_mode FREEZE, certifying_run true, run_status completed, checks_skipped 0, coverage FULL, current_sha 4ca3faaa.
2. C1-C4 ran, not vacuous: outcomes 91 entries, all executed, none skipped, exit 0, no findings; real pytest output (e.g. 86 passed for VBN-REACHABILITY); VBN domains 31/31 accounted (24 QUALIFIED, 7 N/A with evidence).
3. Gate: report findings empty, register empty with audit_sha = report = expected SHA; evaluate() gives BLOCKER 0, unclassified 0, expired debt 0, PASS, exit 0 (matches gate run and verdict JSON).
4. Nothing blocks recording. Record the report's stated limitation (FRZ-PRD live qualification, Path B, OPEN) and the six family-attribution-only checks.

## Findings
| severity | file:line | finding |
|---|---|---|
| LOW | frz_coverage.v1.json:837-945 | 6 of 91 checks (AUD, CTL, DEBT, FRZ, HRN, TRC) only attribute rows to a family; they do not test the families' criteria (proved by other stages). |
| LOW | enterprise_audit_outcomes.json:179-200, 388-419, 421-452, 233-265, 585-606 | The three checks of each of DUP, OWN, PLG, EXE, SEC give identical output; the number of independent tests is below 91. No count changes. |
| LOW | enterprise_audit_outcomes.json:146-155 | ENT-A-DOC-02 exits 0 in 65 ms with no output; only the exit code is evidence. |
| INFO | enterprise_audit_report.json:3 | baseline_sha 38db0154 does not affect the verdict (runner ancestry and manifest-digest guards, runner.py:137-153, 240-254; zero findings). |
| INFO | ecap_section_2c_gate.py:113 | run_status == completed is always written by the runner (runner.py:323); completeness is shown by 91 planned = 91 executed, 0 skipped, coverage FULL. |
| INFO | artifact files | No file records the run id; SHA binding is internal (report current_sha, manifest qualification/execution SHAs, vbn qualification_sha = 4ca3faaa). |

ECAP 2.C VERDICT: PASS 4ca3faaa6c935424ecfb4ac027ae6222317cb412 FREEZE certifying run 91/91 executed, 0 skipped, 0 findings; gate exit 0 with BLOCKER=0, unclassified=0, expired debt=0
