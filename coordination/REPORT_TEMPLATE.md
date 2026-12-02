# <TASK_ID> — Execution Report

Template version: 1.5.

English only. Concise; no diffs or logs. Executor COMPLETE is not task ACCEPTED; acceptance is recorded by the Coordinator after CI on the exact candidate SHA.

## 1. Identity & Result
- Task / session / runtime: <TASK_ID>; <session ID or UNKNOWN with reason>; <model and runtime>
- Specification commit: <SPEC_COMMIT>
- Candidate / tree: <CANDIDATE>; <TREE>
- Status: <COMPLETE|PARTIAL|BLOCKED|FAILED>
- Outcome: <new behavior versus existing behavior verified>

## 2. Verification
Witness rules for the receipt below (checked by `scripts/governance/file_exchange_contract.py`):
- One witness per mandatory R/CP ID; COMPLETE requires every witness PASS and every `pre` gate PASS (a `post` gate may be PASS or PENDING).
- PASS and FAIL need an integer `exit_code`; a PASS also needs concrete `command`, `observed`, `evidence`, and its exit must equal the SPEC `Expected exit`.
- Exit 125 is a rejected checkout, never a PASS witness.
- NOT_RUN, PENDING and BLOCKED carry no exit code.
- A non-COMPLETE report keeps truthful FAIL/BLOCKED/NOT_RUN data; never mark a future event PASS.

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "<40 hex>",
  "candidate": "<40 hex>",
  "tree": "<40 hex>",
  "executor_session": "<identity>",
  "product_commits": [],
  "witnesses": {
    "R01": {"status": "PASS", "command": "<command>", "exit_code": 0, "observed": "<behavior and output>", "evidence": "<locator>"},
    "R02": {"status": "PASS", "command": "<command>", "exit_code": 1, "observed": "<refusal observed>", "evidence": "<locator>"},
    "CP01": {"status": "PASS", "command": "<command>", "exit_code": 0, "observed": "<condition observed>", "evidence": "<locator>"}
  },
  "gates": {
    "ticket-governance": {"status": "PASS", "evidence": "<result and locator>"},
    "report-publication-governance": {"status": "PENDING"}
  }
}
```

- Independent review (only when the SPEC requires one): <role, session, reviewed SHA/tree, verdict, evidence; an optional `verifier` object may be added to the receipt>
- Definition of Done: <each condition PASS/FAIL/BLOCKED/NOT_RUN with evidence>

## 3. Publication (post-publication facts)
- Product commits / candidate / target / verified remote SHA: <values>
- CI on the candidate SHA: <run, job, attempt and result, or PENDING>
- Report target: development / <REPORT.md path>
- `post` gates still PENDING at report time: <names or NONE>

## 4. ROADMAP PROGRESS & Remaining Work
- Task: <ID; executor status; acceptance PENDING until the Coordinator records it>
- Package/capability: <name; accepted/total tasks before -> after>
- Roadmap: <name; accepted/total before -> after; closure state>
- Blocker/owner/resume condition: <values or NONE>
- Elapsed time, operator interventions, cost: <values or UNKNOWN>

Return `TASK_ID | STATUS | REPORT PUBLISHED | REPORT_COMMIT | IMMUTABLE_URL`, or `REPORT NOT PUBLISHED` with the local path and exact blocker. Do not embed the report's own commit SHA.
