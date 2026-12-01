# <TASK_ID> — <Functional outcome>

Template version: 1.2. Use the five headings exactly, in English. Replace placeholders; use N/A with a reason where applicable. Cite canonical requirements instead of copying plans.

## 1. Identity & References
- Task / roadmap / session name: <values>
- Protocol revision: <version and pinned source, or co-published commit>
- Product baseline: <full SHA>; predecessor: <ID or N/A>
- Ticket, approved plan digest, decisions and publication authority: <exact references>
- Mandatory reading before edits: <exact repository-relative paths and immutable links/anchors to canonical roadmap, architecture, approved plan/ticket, applicable decisions, existing code and tests; state relevance of each>
- Skills and roles: <exact existing SKILL.md paths, purpose, stage and authorized role; required separate reviewer/certifier and its protocol/runtime dispatch when applicable>
- Assigned coordination paths: <exact SPEC.md, coordination/README.md, coordination/REPORT_TEMPLATE.md, matching REPORT.md; use only assigned paths, no unscoped coordination search>
- Authorized executor role/environment: <capability and policy constraints, not a fixed model>

## 2. Objective
<Concrete final behavior, actual gap, user/platform benefit and canonical roadmap requirement. Distinguish new delivery from verification of existing behavior.>

## 3. Implementation
- Architecture contract: <selected components, interfaces, invariants and decisions to preserve>
- Exact authorized write set and workspace: <paths, branch, dependencies and restrictions>
- Execution checkpoints: <CP01... with required outcome, prerequisites/order, and observable condition for proceeding; one coherent checkpoint is enough for simple work>
<Prescribe implementation steps when required by architecture, safety, ordering or reproducibility. Leave routine implementation details to the Executor. No architecture redesign or implied scope expansion.>

## 4. Acceptance
### Success criteria and evidence
| ID | Observable success/failure behavior | Exact witness and expected result |
| --- | --- | --- |
| R01 | <positive requirement> | <test command/node or observation, expected assertion> |
| R02 | <negative or regression requirement, if applicable> | <test command/node or observation, expected refusal/no side effect> |

- Required tests/gates: <exact commands and expected exit/results, fixtures and environment limits; applicable adjacent regressions>
- Independent verification: <explicitly REQUIRED or NOT_APPLICABLE with canonical basis; role, exact candidate, existing skill/protocol, required verdict and evidence locator; identify formal certification separately>
- Evidence contract: bind each R/CP result to the tested full SHA/tree, command or existing evidence locator, actual output/counts and disposition. Reproduce the defect before the fix when applicable; revalidate affected evidence after edits. A test existing in the repository or a self-reported assertion is not a passing witness. Do not waive mandatory reruns.

### Definition of Done
Declare COMPLETE only when all applicable conditions hold:
- All required checkpoints and R criteria have passing, candidate-bound evidence.
- All mandatory tests and quality gates have actually passed; no unresolved blocking defects or out-of-scope changes.
- Every required independent review/certification for this task has its actual required verdict. Do not substitute self-review or a scoped receipt for formal certification.
- Eligible product changes are published through the authorized route and the remote candidate is verified (or explicitly N/A for a no-change/read-only task).
- The matching report is published and verified; confirm its remote commit in the final receipt.
<Add task-specific conditions. Explicitly identify mandatory CI checks and whether formal roadmap closure is in scope. Pending/missing/failed mandatory evidence prevents COMPLETE.>

## 5. Constraints & Delivery
<Exclusions, security invariants, resource bound, permitted publication route, and stop conditions. Use README.md for standard continuation and safe report publication. Correct in-scope failures and reverify until evidence satisfies DoD or a genuine blocker/limit is reached; after two ineffective attempts at the same cause, identify owner and resume condition. Continue independent authorized work.>
Report path: <same directory>/REPORT.md. Use REPORT_TEMPLATE.md for every outcome. Never publish failed/unapproved product commits with the report. Return only verified report receipt or publication blocker. Do not begin an unassigned task.
