# <TASK_ID> — Execution Report

Template version: 1.0

Use English throughout. Replace placeholders with actual observations; write NOT_RUN, UNKNOWN, NOT_APPLICABLE or NOT_PUBLISHED with a reason where appropriate. Do not fabricate values or claim that a local result is remote.

## 01. Identity

- Task ID and roadmap: <values from SPEC.md>
- Specification path and exact commit/blob: <immutable identity>
- Protocol revision: <commit>
- Session name and actual session ID: <values>
- Actual model, runtime and environment: <values>
- Product starting SHA: <full SHA>
- Started/finished UTC: <ISO 8601>
- Execution status: <COMPLETE | PARTIAL | BLOCKED | FAILED>

COMPLETE means the assigned contract, including its applicable gates and required publication, was fulfilled. PARTIAL means some requirements were delivered but the contract is incomplete. BLOCKED means an unmet prerequisite prevents remaining work. FAILED means execution or a required verification did not succeed. None of these labels constitutes formal roadmap certification.

## 02. Result

<In plain English, state what the product can actually do now, and what it cannot yet do. Distinguish new behavior from existing behavior verified in this iteration.>

## 03. Requirements

| Requirement ID | Implementation | Evidence | Execution result | Acceptance witness and tested SHA |
| --- | --- | --- | --- | --- |
| <TASK_ID>-R01 | <IMPLEMENTED/NOT_STARTED/DEFECT> | <VALID/MISSING/INVALIDATED> | <PASS/FAIL/BLOCKED/NOT_RUN> | <locator and identity> |

Include every mandatory requirement from the specification. Executor results are not independent acceptance. State evidence reuse and its basis; distinguish prior evidence from tests actually executed in this session.

## 04. Changes

| Path | Actual change | Requirement |
| --- | --- | --- |
| <path> | <functional delta> | <requirement ID> |

<Identify product, test and documentation changes. If no changes were needed, say why. Record any worktree/local candidate preserved but not published. Never include unrelated modifications.>

## 05. Verification

| Command/check | Exit code | Passed/failed/skipped | Tested SHA/tree | Evidence locator |
| --- | --- | --- | --- | --- |
| <actual command> | <actual value or NOT_RUN> | <counts or reason> | <identity> | <location> |

List mandatory quality and CI gates separately, with actual status, timestamps and workflow links where available. Record exact failure signatures. For reused evidence, provide its original identity, relevant change-impact basis and disposition. Do not present an unresolved baseline failure as a waiver.

## 06. Independent review

- Applicable protocol and required roles: <reference>
- Actual independent reviewer/certifier identities and session IDs: <values or NOT_RUN>
- Request IDs and evidence: <values or N/A>
- Reviewed candidate SHA/tree: <identity>
- Scoped findings and verdict: <actual outcome and locator>
- Formal certification: <actual independent result or NOT_REACHED>
- Formal package closure: <established by authorized record, or OPEN>

Distinguish a technical review from organizational certification and formal closure. Do not sign for another role or claim acceptance that has not occurred.

## 07. Publication

- Product candidate SHA/tree: <identity>
- Product publication mode and branch: <actual mode>
- Product commit(s) and canonical ticket Ref: <SHAs and path>
- PR URL and head (if applicable): <values>
- Verified remote product SHA and observation time: <values>
- Product publication status: <PUBLISHED | PUBLISHED_DRAFT | NOT_PUBLISHED | BLOCKED | NOT_APPLICABLE>
- Exact failed publication command/error (if any): <value>
- Report target branch and path: <coordination/roadmaps and exact REPORT.md path>
- Report publication route: <authorized route>

A report cannot truthfully contain its own final commit SHA before that commit exists. After publishing it, verify the remote content and return the actual report commit SHA and immutable URL in the short terminal receipt. Do not amend the report merely to embed its own SHA.

## 08. Residuals

| Unfulfilled requirement or gate | Evidence of blocker | Owner | Required resume condition | Decision needed |
| --- | --- | --- | --- | --- |
| <ID> | <specific cause> | <role/roadmap> | <observable condition> | <exact decision or NONE> |

Record remaining risks, untouched work, and the single most important next step. Do not propose another general audit without a changed question or new evidence.

## 09. Metrics

- Elapsed wall time: <observed duration>
- Operator interventions: <count and reasons>
- Tests actually executed: <count>
- Corrective attempts: <count>
- Tokens/cost: <observed values with source, or UNKNOWN>
- Functional requirements satisfied/total: <count>
- Formal roadmap progress before/after: <canonical verified count or UNKNOWN; do not infer from task status>

After the authorized report commit and publication, return only:
<TASK_ID> | <EXECUTION_STATUS> | REPORT PUBLISHED | <REPORT_COMMIT> | <IMMUTABLE_URL>

If report publication is unavailable, return:
<TASK_ID> | <EXECUTION_STATUS> | REPORT NOT PUBLISHED | <LOCAL_PATH> | <EXACT_BLOCKER>
