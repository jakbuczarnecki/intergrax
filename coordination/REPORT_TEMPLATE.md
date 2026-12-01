# <TASK_ID> — Execution Report

Template version: 1.4.2. Use the four headings exactly, in English. Keep the report concise, but never omit a required witness or verifier finding to fit a line limit. Do not duplicate diffs or logs.

## 1. Identity & Result
- Task / required session name / actual session ID (or UNKNOWN with reason) / actual model and runtime / full specification commit:
- Starting full SHA / tree:
- Status: <exactly COMPLETE, PARTIAL, BLOCKED or FAILED; COMPLETE is conditional on verified report publication>
- Actual functional outcome (new behavior versus existing behavior verified):

## 2. Verification
- Each requirement and mandatory checkpoint (R/CP ID: PASS, FAIL, BLOCKED, NOT_RUN; exact witness and tested full SHA/tree):
- Required tests/gates (actual commands or evidence links, exit codes, counts, failures; mark reused or not run; distinguish pending CI):
- Mandatory separate verification agent: <actual role, model/runtime, distinct session/request ID or verifiable invocation identity, exact reviewed SPEC commit and full candidate SHA/tree, actual overall verdict; NOT_REACHED/BLOCKED with reason if unavailable, never N/A>.
- Verifier-returned evidence receipt (preserve actual content and verdict; one row per mandatory R/CP, not Executor-generated PASS claims):

| R/CP ID | Verifier result | Actual independent command/observation, exit/result and evidence locator | Finding |
| --- | --- | --- | --- |
| <ID> | <PASS/FAIL/BLOCKED/NOT_RUN> | <specific witness on reviewed candidate; actual result> | <NONE or actual finding> |

- Verifier receipt provenance: <actual runtime output locator/receipt identity, remote evidence links where available; explicitly mark local-only evidence. Record any superseded verdicts and corrective candidate changes without erasing failures.>
- For COMPLETE on a v1.4.2 SPEC, embed the following compact JSON block once. Replace all examples with actual values. Include every declared evidence ID and gate and the actual full SHA of each published product commit (empty list for REPORT_ONLY); the verifier object is the original CLI envelope (session_id, request_id, result) or equivalent fresh-session runtime output, with result a JSON object or a verbatim JSON string. The verifier itself returns the inner object. A local-only locator is not remotely verified evidence; include the actual observed output, expected behavior and independent receipt, not a summary. For a non-COMPLETE report the structured block is optional; preserve all actual failures and the resume predicate.

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "<40 hex>",
  "candidate": "<40 hex>",
  "tree": "<40 hex>",
  "executor_session": "<actual identity>",
  "product_commits": [],
  "witnesses": {
    "R01": {"status": "PASS", "command": "<actual command>", "exit_code": 0, "observed": "<actual behavior and output>", "evidence": "<locator>"}
  },
  "gates": {
    "ticket-governance": {"status": "PASS", "evidence": "<actual result and locator>"}
  },
  "verifier": {
    "session_id": "<actual distinct identity>",
    "request_id": "<actual invocation>",
    "result": {
      "spec_commit": "<40 hex>",
      "candidate": "<40 hex>",
      "tree": "<40 hex>",
      "verdict": "PASS",
      "witnesses": {
        "R01": {"status": "PASS", "command": "<independent command>", "exit_code": 0, "observed": "<actual independent behavior and output>", "evidence": "<locator>"}
      }
    }
  }
}
```

- Additional formal independent review/certification (REQUIRED or N/A with canonical basis; separate actual role/session, reviewed SHA/tree, verdict and evidence; or NOT_REACHED):
- Definition of Done: <each applicable condition PASS/FAIL/BLOCKED/NOT_RUN with evidence or N/A reason; report publication is confirmed in final receipt>

## 3. Publication
- Full product commit/tree, target, PR if applicable, verified remote SHA and publication status:
- Report target: development / <exact REPORT.md path>

## 4. Remaining Work & Metrics
- Blocker/owner/resume condition or NONE; unresolved acceptance and formal closure status; completed vs remaining authorized work; preserve unmet prerequisites without recommending an unauthorized publication route:
- Observed elapsed time, operator interventions, tokens/cost if known (otherwise UNKNOWN):

COMPLETE requires all applicable Definition of Done conditions, including a real separate verification agent's PASS and actual evidence receipt covering every mandatory R/CP on the exact final product candidate. Missing, stale, unverifiable or non-PASS verifier evidence forbids COMPLETE. PARTIAL means some outcome delivered but acceptance incomplete; BLOCKED means an unmet prerequisite prevents remaining work; FAILED means required execution/verification failed. Formal certification is separate. Never invent evidence, mark pending mandatory checks PASS or claim your own acceptance as independent. Publish using README.md, then return TASK_ID | STATUS | REPORT PUBLISHED | REPORT_COMMIT | IMMUTABLE_URL. If unavailable, return REPORT NOT PUBLISHED with the local path and exact blocker; never issue a COMPLETE receipt. Do not amend the report to include its own commit SHA. The receipt or bare REPORT.md path triggers the assigned coordinator to review and continue in the same turn when authorized; the Executor must not choose a new roadmap task.
