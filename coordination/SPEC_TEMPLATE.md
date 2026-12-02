# <TASK_ID> — <Functional outcome>

Template version: 1.5.

Keep the Execution Directive and the five numbered headings exactly, in English, in this order. Replace every `<placeholder>`. Cite canonical sources instead of copying plans. `scripts/governance/file_exchange_contract.py` is the authority for every rule below.

## Execution Directive
This is an executable assignment under INTEGRAX SDD File Exchange, not a proposal. Read this exact file at its publication commit (SPEC_COMMIT) on trusted origin/development, read the mandatory sources, verify authority, baseline, workspace and scope, then implement every in-scope requirement and prove each R/CP with an exact witness on the exact candidate. A specification grants no new permission. Do not ask routine start, continue, test or commit questions for authorized work. Publish only through the authorized route, then the matching REPORT.md. Report COMPLETE only when every Definition of Done item is evidenced; otherwise report PARTIAL, BLOCKED or FAILED truthfully. Do not start an unassigned task.

## 1. Identity & References
- Task / roadmap: <TASK_ID>; <roadmap>
- Protocol revision: <pinned source or co-published commit>
- Product baseline: <BASELINE_SHA> / <TREE_SHA>
- Predecessor: <ID or N/A>
- Publication mode: <REPORT_ONLY|DIRECT_DEVELOPMENT|AUTHORIZED_INTEGRATION>
- Acceptance record: <register file and row; the Coordinator updates it after acceptance>
- Authority: <ticket, approved plan digest and decisions; role and publication route; no authority is inferred from this SPEC>
- Mandatory reading: <repository-relative paths or anchors, each with its relevance>
- Readiness: <owned workspace, environment profile, publication prerequisite>

Acceptance record by domain: AF -> `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md` FRZ row; EC -> `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` or `EQO_MASTER_CLOSURE_MATRIX.md` row; II -> `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` II-W* row; AHE -> `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` row. Name an existing row; never invent an ID.

## 2. Objective
<Final behavior, actual gap, benefit and roadmap requirement. Say whether this is new delivery or verification of existing behavior.>

## 3. Implementation
- Architecture contract: <components, interfaces and invariants to preserve>
- Product write paths: <path>; <new-path>
- New files: <new-path>
- Checkpoints: <CP01 with required outcome and condition for proceeding; steps only where order or safety requires>

Paths are semicolon-separated repository-relative paths: write paths are NONE for report-only, never the matching REPORT.md; `New files` is a subset of the write paths, NONE if empty.

## 4. Acceptance
| ID | Observable behavior | Witness |
| --- | --- | --- |
| R01 | <positive requirement> | Source: <canonical ref>; <command>; Expected exit: 0 |
| R02 | <negative or regression requirement> | Source: <canonical ref>; <command>; Expected exit: 1 |
| CP01 | <checkpoint condition> | Source: <canonical ref>; Oracle: <observable condition> |

- Mandatory evidence IDs: R01; R02; CP01
- Mandatory gates: ticket-governance:pre; report-publication-governance:post

Every row needs one `Source:` and either one `Expected exit: N` (N is not 125) or an `Oracle:`. Row IDs must equal the mandatory IDs. Gates are `name:pre` (must PASS before COMPLETE) or `name:post` (PASS or PENDING in a COMPLETE report, settled at acceptance).

Definition of Done: every R/CP has a PASS witness on the exact candidate; every `pre` gate PASS; candidate and report published and verified through the authorized route; CI on the exact candidate SHA is recorded at acceptance. <Add task-specific conditions and any required independent review.>

## 5. Constraints & Delivery
<Exclusions, security invariants, resource bound and stop conditions. After two ineffective attempts at one cause, name the owner and resume condition.>
Report path: <same directory>/REPORT.md, written from REPORT_TEMPLATE.md for every outcome. Never publish failed or unapproved product commits with the report.
