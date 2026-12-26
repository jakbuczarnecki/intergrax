# ECS-S3-09 independent verdict 10: rows changed by the Operator decisions of 2026-12-26

Reviewer: AI session with read-only file access, author of none of the checked records. Not an external audit.
The report was returned as a message and is transcribed here by the campaign session, shortened without changing a
verdict or a severity.
This is an advisory review, not a G6 pass.

- Checked revision: `6e18255da6` (`ec-integration`), change `93fa6c9ad6..6e18255da6`.
- No test was run by the reviewer. The equality of product code at `25319eab8a` and `a506e17367` is a git claim the
  reviewer could not reproduce.

## 1. Verdicts per point

| Point | Verdict | Basis |
|---|---|---|
| A-1: earlier row states are kept truthfully | CONFIRMED_SCOPED | The A2-015 and A2-029 `superseded` blocks hold the true text from before OPD-06. 38 sha256 pins cover rewrites, additions and losses. A person who edits a block and its pin together still passes, except on these two rows, which have literal checks. One frozen base row is wrong (finding 2). |
| A-2: OPD-124 assessment | CONFIRMED | It names its earlier errors and the three changed files. The stored run (revision `25319eab8a`, three MCP modules, 65 passed, exit code 0) is exactly what is claimed. The untraced path to `TenantSecurityMiddleware` is stated and kept out of the conclusion. |
| Other rows and counts | CONFIRMED | A2-036, A7-017 and A7-020 are untouched. Exact blockers 24 to 21, dispositions 150 to 153, total 174. The changes were checked, not a full recount. |
| Weakened checks, unearned qualification | None found | The tests require a null current verdict and keep the old verdict as history. |

## 2. Verdicts per row

| Row | Verdict |
|---|---|
| EQOA-A1-011 | CONFIRMED |
| EQOA-A2-044 | CONFIRMED |
| EQOA-A2-046 | CONFIRMED |
| EQOA-A2-015 | CONFIRMED |
| EQOA-A2-029 | CONFIRMED |
| EQOA-A2-033 | NOT_CONFIRMED (finding 1) |
| EQOA-A3-001 | CONFIRMED |
| EQOA-A7-027 | CONFIRMED_SCOPED (finding 3) |

## 3. Findings

| Id | Severity | Finding | Smallest repair |
|---|---|---|---|
| 1 | MEDIUM | A2-033 says that a decision on OD-EBH7-SCOPE-RESIDUAL is missing. It is decided: EDER-D-0166 is EXCEPTION_ACCEPTED (`OPERATOR_DELEGATED_RULINGS_2026-12-15.md:248-252`) and EDER-D-0570 is withdrawn under OD-AF-40. Only `EBH_7_OPERATOR_DECISION_REGISTER.md:14` still reads OPEN. | Name the missing step as recording the decision in the EBH-7 register, with the owner of that register, and add that F02-14 was withdrawn. The row stays a blocker. Counter-evidence to keep: EDER-D-0166 itself says that its acceptance is not evidence that its closure condition is met. |
| 2 | LOW | The frozen base row of A3-001 holds the text after OPD-123, not the earlier state. | Store the text from before OPD-123, correct `recorded_at`, and test that no frozen base row holds text of a later decision. |
| 3 | LOW | A7-027 asks for an exit condition of F02-14, while `EBH_5_OPERATOR_DECISION_REGISTER.md:17` says the promise was withdrawn as fixed and is not tracked debt (OD-AF-26 R5, OD-AF-35 O8). OPD-126 says tracked debt. | Route: the Operator states whether OPD-126 replaces the withdrawal. If the withdrawal stands, no exit condition is needed. |
| 4 | LOW | The table in `OPD_124_IMPACT_ASSESSMENT.md` lists only the run at `8c9cbd383e`, which has no stored log, and uses ranges ending in a moving HEAD. | Point to the stored run and use exact revisions. |

## 4. Not checked

- No test, no pin hash, no git claim (`recorded_at` revisions, origin of the pins, A3-001 text at `8c9cbd383e`).
- `W4_ACCOUNTING_RECORD.md` was not read in detail; it may repeat the A2-033 statement.
- Frozen rows other than the eight were not compared to history; A8-014 was not viewed.
- Other EBH-5, EBH-6 and EBH-7 dispositions named by A2-033 and the acceptance texts at their source.
