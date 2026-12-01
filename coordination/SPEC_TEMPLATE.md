# <TASK_ID> — <Functional outcome>

Template version: 1.4.1. Keep the Execution Directive and five numbered headings exactly, in English. Replace placeholders; use N/A with a reason where applicable. Cite canonical requirements instead of copying plans.

## Execution Directive
This is an executable assignment under INTEGRAX SDD File Exchange, not a proposal for analysis or drafting. When the Operator supplies this SPEC.md path as the task handoff, fetch/read this exact published file from trusted origin/development, resolve and record its full immutable publication commit (SPEC_COMMIT), not a later development tip, and read the pinned protocol and mandatory sources. Verify actual role eligibility, authority, baseline, workspace, scope and publication prerequisites before edits. Rename the session if supported. Start and carry out the authorized task immediately, including required implementation, tests, a distinct fresh-session read-only verifier, any additional mandatory independent controls, guarded publication and the matching REPORT.md. Do not request routine start, continue, test, commit or publication confirmation for already-authorized work. A specification grants no new permission. Preserve evidence and stop or report partial/blocked/failed only at the protocol's genuine authority, safety, dependency or resource boundary. Return the verified report receipt or exact publication blocker; do not start an unassigned task.

## 1. Identity & References
- Task / roadmap / session name: <values>
- Protocol revision: <version and pinned source, or co-published commit>
- Product baseline: <full SHA>; predecessor: <ID or N/A>
- Ticket, approved plan digest, decisions and publication authority: <exact references for functional scope/digest/write set, role eligibility and separately authorized publication route; explicit PUBLICATION_MODE or report-only/no-change route; applicable gates; no authority inferred from the SPEC>
- Mandatory reading before edits: <exact repository-relative paths and immutable links/anchors to canonical roadmap, architecture, approved plan/ticket, applicable decisions, existing code and tests; state relevance of each>
- Skills and roles: <exact existing SKILL.md paths, purpose, stage and authorized role; mandatory separate verification agent and authorized runtime dispatch; additional formal reviewer/certifier when applicable>
- Assigned coordination paths: <exact SPEC.md, coordination/README.md, coordination/REPORT_TEMPLATE.md, matching REPORT.md; use only assigned paths, no unscoped coordination search>
- Authorized executor role/environment: <eligible top-level role under current runtime policy, capabilities and real domain-specific restrictions; not a fixed model or vendor>
- Publication mode: <DIRECT_DEVELOPMENT, REPORT_ONLY or AUTHORIZED_INTEGRATION; exact authority above remains binding>

## 2. Objective
<Concrete final behavior, actual gap, user/platform benefit and canonical roadmap requirement. Distinguish new delivery from verification of existing behavior.>

## 3. Implementation
- Architecture contract: <selected components, interfaces, invariants and decisions to preserve>
- Exact authorized write set and workspace: <paths, branch, dependencies and restrictions>
- Product write paths: <exact repository-relative file paths separated by semicolons; NONE for report-only; exclude the matching REPORT.md and temporary evidence>
- Execution checkpoints: <CP01... with required outcome, prerequisites/order, and observable condition for proceeding; one coherent checkpoint is enough for simple work>
<Prescribe implementation steps when required by architecture, safety, ordering or reproducibility. Leave routine implementation details to the Executor. No architecture redesign or implied scope expansion.>

## 4. Acceptance
### Success criteria and evidence
| ID | Observable success/failure behavior | Exact witness and expected result |
| --- | --- | --- |
| R01 | <positive requirement> | <test command/node or observation, expected assertion> |
| R02 | <negative or regression requirement, if applicable> | <test command/node or observation, expected refusal/no side effect> |

- Required tests/gates: <exact commands and expected exit/results, fixtures and environment limits; applicable adjacent regressions>
- Separate verification agent: REQUIRED for every task; no N/A. <eligible read-only role, fresh-session dispatch mechanism and exact canonical skill/protocol paths; specify independent test commands/nodes, expected assertions and evidence for each mandatory R/CP; identify additional gates to inspect and permitted environment. Use the README mandatory verification handoff and require the actual verifier receipt in REPORT.md. Require scoped PASS on the exact final product candidate.>
- Additional formal independent review/certification: <REQUIRED or NOT_APPLICABLE with canonical basis; separate role, protocol, candidate, required verdict and evidence locator. This does not replace the mandatory task verifier.>
- Evidence contract: bind each R/CP result to the tested full SHA/tree, command or existing evidence locator, actual output/counts and disposition. Reproduce the defect before the fix when applicable; revalidate affected evidence after edits. A test existing in the repository or a self-reported assertion is not a passing witness. Do not waive mandatory reruns.

### Definition of Done
Declare COMPLETE only when all applicable conditions hold:
- All required checkpoints and R criteria have passing, candidate-bound evidence.
- All mandatory tests and quality gates have actually passed; no unresolved blocking defects or out-of-scope changes.
- A real separate verification agent has independently checked every mandatory R/CP against the exact final product candidate and returned PASS with the actual requirement-level witnesses and invocation identity recorded in REPORT.md. This condition cannot be waived or marked N/A.
- Every additional required formal independent review/certification has its actual required verdict. Do not substitute self-review or a scoped receipt for formal certification.
- Eligible product changes are published through the authorized route and the remote candidate is verified (or explicitly N/A for a no-change/read-only task).
- The matching report is published and verified; confirm its remote commit in the final receipt.
<Add task-specific conditions. Explicitly identify mandatory CI checks and whether formal roadmap closure is in scope. Pending/missing/failed mandatory evidence prevents COMPLETE.>

## 5. Constraints & Delivery
<Exclusions, security invariants, resource bound, permitted publication route, and stop conditions. Use README.md for standard continuation and safe report publication. Correct in-scope failures found by tests or the separate verifier, then reverify the final candidate and obtain a fresh verifier receipt until evidence satisfies DoD or a genuine blocker/limit is reached; after two ineffective attempts at the same cause, identify owner and resume condition. Continue independent authorized work.>
Report path: <same directory>/REPORT.md. Use REPORT_TEMPLATE.md for every outcome. Never publish failed/unapproved product commits with the report. Return only verified report receipt or publication blocker. Do not begin an unassigned task.
