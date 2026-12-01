# <TASK_ID> — <Functional outcome>

Template version: 1.0

Replace every placeholder before publishing an executable specification. Use English throughout. Keep requirements concrete and observable. Use N/A with a reason where a field genuinely does not apply; missing authority is never N/A.

## 01. Identity

- Task ID: <roadmap-prefix>-<four-digit-sequence>
- Roadmap: <Arch-Freeze | Enterprise Campaign | Integrax Intelligence | Adaptive Harness Evolution>
- Session name: INTEGRAX | <ROADMAP> | <TASK_ID> | <OUTCOME>
- Specification revision: 1
- Protocol revision: <immutable communication commit>
- Predecessor: <task ID and immutable links, or N/A>
- Architect/Coordinator identity: <actual agent/model/environment>
- Execution role and permitted environment: <role and applicable restrictions>
- Delivery profile: <authorized profile>

## 02. Objective

<Describe the user-facing or platform behavior that will exist after delivery, why it matters, and the roadmap requirement it advances.>

## 03. Functional scope

| Requirement ID | Required behavior | Canonical requirement/source |
| --- | --- | --- |
| <TASK_ID>-R01 | <Observable positive behavior> | <Pinned reference> |
| <TASK_ID>-R02 | <Observable negative/fail-closed behavior> | <Pinned reference> |

<Include all mandatory requirements of this package. Separate optional work explicitly.>

## 04. Current state

- Product baseline: <full SHA>
- Verified current implementation: <code and evidence references>
- Actual missing behavior: <specific gap>
- Prior accepted evidence: <identity and limits>
- Dependencies and readiness: <owner, satisfied prerequisite or precise stop condition>
- Cross-roadmap coordination: <other active scopes, conflicts and reserved components>

## 05. References

| Source | Repository path | Immutable commit/blob or URL | Purpose |
| --- | --- | --- | --- |
| Roadmap | <path> | <pinned link> | <why needed> |
| Architecture | <path> | <pinned link> | <normative requirements> |
| Ticket | <path> | <pinned link> | <execution authority> |
| Approved plan | <path> | <pinned link> | <solution and scope> |
| Applicable rules/skills | <paths> | <pinned links> | <role, implementation, tests, review, publication> |

<Include all required documents, code entry points, applicable decisions and prior evidence. Existing canonical sources remain authoritative.>

## 06. Authorization

- Applicable ticket and exact approved plan digest: <ticket/path/digest>
- Binding decisions and delegation: <IDs, scope, immutable references>
- Product target and permitted publication mode: <existing authorized route>
- Required independent roles: <applicable protocol and authority>
- Approval prerequisites: <satisfied or BLOCKED with reason>
- Report publication authority: <authorized communication route and scope>

This specification does not grant new authority. Confirm current policy and prerequisites before edits. If an applicable restriction changed, stop the affected work and identify the conflict.

## 07. Architecture

<Provide the Architect's selected solution, components, contracts, interfaces, data flow, failure handling and invariants. Explain decisions sufficiently to avoid redesign by the Executor. Refer to existing mechanisms. Identify architecture decisions that must not be delegated.>

## 08. Execution

- Product read scope: <paths>
- Exact product write set: <enumerated authorized paths or explicitly authorized canonical scope>
- Communication write set: <exact new REPORT.md path>
- Worktree/branch: <authorized isolated context; preserve unrelated changes>
- Resource/time budget: <bound and stop behavior>

Ordered steps:
1. <Verify baseline, authority and relevant prior evidence.>
2. <Implement the actual behavior; reuse existing working code.>
3. <Run the mandatory checks and repair in-scope failures.>
4. <Obtain the required independent receipt/certification where authorized.>
5. <Publish eligible product changes and report the verified result.>

## 09. Constraints

<Explicit exclusions, invariants, forbidden shortcuts, scope boundaries, security requirements and dependencies owned elsewhere.>

Do not weaken tests, fabricate evidence, create unauthorized architecture, change governance or bypass publication guards. No self-certification. Do not repeat an unchanged failed operation merely to generate activity.

## 10. Acceptance criteria

| Requirement ID | Acceptance oracle | Required witness | Expected result |
| --- | --- | --- | --- |
| <TASK_ID>-R01 | <Concrete observation> | <Test or independent evidence> | <Observable success> |
| <TASK_ID>-R02 | <Concrete negative observation> | <Test or independent evidence> | <Required refusal> |

Completion requires every mandatory criterion and every applicable gate to be satisfied. State separately any higher-level formal closure not covered by this task.

## 11. Verification

- Exact required commands, test modules/nodes and environments: <list>
- Required quality/security/regression gates: <list>
- Evidence reuse rules and relevant identities: <explicit applicability>
- Independent review/certification: <role, pinned candidate, control and actual verdict requirement>
- Known external failures: <evidence, owner and resume predicate; not a waiver>

Record test commands, exit codes, counts, failures and tested identities. Revalidate uncertain evidence. Never claim PASS for missing, skipped or failed mandatory checks.

## 12. Publication

- Product publication: <existing authorized route, target, ticket Ref and required conditions>
- Specification path: <coordination/<roadmap>/<task-folder>/SPEC.md>
- Report path: <same folder>/REPORT.md
- Coordination documents branch: development
- Report format: coordination/REPORT_TEMPLATE.md at <protocol revision>
- Final receipt: task ID, report status, immutable report URL and verified remote commit.

Read the specification at its published immutable commit. Keep specification and report commits separate from product changes on development. Do not switch branches or overwrite local work to read a specification. Publish a report even when product delivery is partial or blocked, provided the report-only route is authorized. If report publication fails, preserve the local report and state that failure honestly. A product push is never implied by the report route.

## 13. Continuation

Resolve routine implementation, test and publication problems within the approved scope without requesting repeated operator consent. Commission required independent sessions using an available and authorized runtime mechanism. Preserve their actual identities and results.

Continue independent authorized steps when one step is blocked. After two ineffective attempts at the same underlying cause, stop retrying it and identify the owner, evidence and resume condition. Stop for genuine scope, authority, architecture, security, tool or resource limitations; do not silently expand the contract.

Return a terminal report for COMPLETE, PARTIAL, BLOCKED or FAILED. Do not start an unassigned next task or rewrite this specification.
