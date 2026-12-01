# <TASK_ID> — Execution Report

Template version: 1.1. Use the four headings exactly, in English. Aim for 15–25 lines; add detail only if required by the task or canonical evidence rules. Do not duplicate diffs or logs.

## 1. Identity & Result
- Task / actual session ID, model and runtime / specification commit:
- Starting SHA / status (COMPLETE, PARTIAL, BLOCKED, FAILED):
- Actual functional outcome (new behavior versus existing behavior verified):

## 2. Verification
- Requirement results (each ID: PASS, FAIL, BLOCKED, NOT_RUN; witness and tested SHA):
- Required tests/gates (actual commands or evidence links, exit codes, counts, failures; mark reused or not run):
- Independent review (actual role/session, candidate SHA, verdict and evidence; or NOT_REACHED):

## 3. Publication
- Product commit/tree, target, PR if applicable, verified remote SHA and publication status:
- Report target: development / <exact REPORT.md path>

## 4. Remaining Work & Metrics
- Blocker/owner/resume condition or NONE; formal closure status:
- Observed elapsed time, operator interventions, tokens/cost if known (otherwise UNKNOWN):

COMPLETE requires all applicable task obligations and gates. It does not imply formal roadmap certification. Never invent evidence or report your own acceptance as independent. Publish using README.md, then return TASK_ID | STATUS | REPORT PUBLISHED | REPORT_COMMIT | IMMUTABLE_URL. If unavailable, return REPORT NOT PUBLISHED with the local path and exact blocker. Do not amend the report to include its own commit SHA.
