# AHE-0006 — W2-B01 scoped configuration deltas and bounded distinct candidates

Template version: 1.5.

## Execution Directive
This is an executable assignment under INTEGRAX SDD File Exchange, not a proposal. Read this exact file at its publication commit (SPEC_COMMIT) on trusted origin/development, read the mandatory sources, verify authority, baseline, workspace and scope, then implement every in-scope requirement and prove each R/CP with an exact witness on the exact candidate. A specification grants no new permission. Do not ask routine start, continue, test or commit questions for authorized work. Publish only through the authorized route, then the matching REPORT.md. Report COMPLETE only when every Definition of Done item is evidenced; otherwise report PARTIAL, BLOCKED or FAILED truthfully. Do not start an unassigned task.

## 1. Identity & References
- Task / roadmap: AHE-0006; Adaptive Harness Evolution W2-B01 (AHE-W2-01, AHE-W2-02)
- Protocol revision: 1.5; coordination/README.md, coordination/REPORT_TEMPLATE.md and scripts/governance/file_exchange_contract.py at 938d71c6699650856ff75f0e1e940e2ec4b38a63
- Product baseline: 938d71c6699650856ff75f0e1e940e2ec4b38a63 / defd027e08552ca5d0d45946053bae40d53ef031
- Predecessor: AHE-0005, coordination/adaptive-harness-evolution/0005-admission-rejection-terminal-evidence/SPEC.md; its report on the baseline is PARTIAL. Its certification, R-10 closure and failed or open gates stay with their owners and are not closed or taken over by this task
- Publication mode: AUTHORIZED_INTEGRATION
- Acceptance record: docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md rows AHE-W2-01 and AHE-W2-02; acceptance records this task's delta only and closes neither row's wave nor W1 or W2
- Authority: governance/tickets/T-IGX-132-A.md with governance/tickets/plans/PLAN_T-IGX-132-A.md digest 7d62ab73907da612d9f7648dfa6014088993abd9cad27073e578d955b0c4e44a; governance/tickets/T-IGX-105-A.md with governance/tickets/plans/PLAN_T-IGX-105-A.md digest a8c8de6cf9470a2534cfcb8065f27d513335f07e67900de53e9641412fac3b30; both Operator approval records travel in the candidate
- Mandatory reading: AGENTS.md; agent-env/rules/intergrax-core.md; governance/agent-control-plane/role_registry.yaml; governance/tickets/plans/PLAN_T-IGX-132-A.md; governance/tickets/plans/PLAN_T-IGX-105-A.md sections 5, 8.1, 9, 11 and 12; governance/tickets/T-IGX-093-D.md (Test contract and OD-AHE-08 inventory)
- Skills and roles: agent-env/skills/igx-devos-role-implementer/SKILL.md; agent-env/skills/igx-devos-role-reviewer/SKILL.md; distinct fresh-session verifier
- Authorized executor role: eligible top-level executor or implementer under current role policy, one writer
- Readiness: owned clean worktree; uv sync with the locked dev environment plus only exact required extras; active canonical hooks; fresh-session verifier with real shell, read and test capability

## 2. Objective
Deliver the W2 configuration-only, LAB-only candidate surface: explicitly scoped deltas on merge_strategy and max_parallel_nodes {1, 2, 4}, a static gate that rejects foreign, mis-scoped, excluded and out-of-range changes, and bounded distinct rule-based candidates, with W1 behavior unchanged. Sequencing disclosure: a local, unpublished implementation chain was authored before this SPEC was published while the previous AHE task was still active; it was rebased onto the baseline and every witness must be taken again on the rebased candidate. Earlier results are not evidence.

## 3. Implementation
- Architecture contract: separate W2 delta, draft, limits and objective models; only the AgentCandidateRecord.configuration_delta annotation widens to a union; W1 models and the W1 configuration digest are unchanged; the static gate is the value control; no resolver, bridge, controller, policy, archive or evaluator change
- Product write paths: intergrax/runtime/adaptive/agent_design_search/contracts.py; intergrax/runtime/adaptive/agent_design_search/static_gate.py; intergrax/runtime/adaptive/agent_design_search/strategies.py; intergrax/runtime/adaptive/agent_design_search/__init__.py; tests/unit/runtime/adaptive/agent_design_search/test_contracts.py; tests/unit/runtime/adaptive/agent_design_search/test_static_gate.py; tests/unit/runtime/adaptive/agent_design_search/test_strategies.py; governance/tickets/T-IGX-132-A.md; governance/tickets/plans/PLAN_T-IGX-132-A.md; governance/tickets/T-IGX-105-A.md
- New files: governance/tickets/T-IGX-132-A.md; governance/tickets/plans/PLAN_T-IGX-132-A.md
- Checkpoints: CP01 readiness; CP02 RED test commit on unchanged product source; CP03 implementation and full gate set on the same candidate; CP04 frozen candidate and independent replay before the pull request leaves draft

## 4. Acceptance
| ID | Observable behavior | Witness |
| --- | --- | --- |
| R01 | Every W2 delta declares its change scope; mis-declared scope, other task class, foreign tenant, workspace or binding, and excluded surfaces are rejected with rule ids | Source: PLAN_T-IGX-105-A section 8.1; uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_static_gate.py tests/unit/runtime/adaptive/agent_design_search/test_contracts.py::test_w2_delta_requires_declared_change_scope; Expected exit: 0 |
| R02 | max_parallel_nodes outside {1, 2, 4}, boolean or unset replacements, unbounded or over-cap limits and boolean/integer archive aliases are rejected | Source: PLAN_T-IGX-132-A; uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_static_gate.py tests/unit/runtime/adaptive/agent_design_search/test_contracts.py::test_w2_unbounded_or_over_cap_limits_rejected; Expected exit: 0 |
| R03 | One proposal call returns distinct candidates up to the cap, never a duplicate or baseline-equivalent configuration, and each candidate is gated with rejections archived | Source: PLAN_T-IGX-132-A; uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_strategies.py tests/unit/runtime/adaptive/agent_design_search/test_static_gate.py::test_w2_each_candidate_gated_and_rejection_archived; Expected exit: 0 |
| R04 | W1 records and behavior are unchanged | Source: PLAN_T-IGX-132-A KEEP nodes; uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/ tests/integration/runtime/adaptive/agent_design_search/; Expected exit: 0 |
| CP01 | Readiness and environment conformance recorded for the rebased candidate | Source: this SPEC; Oracle: baseline commit and tree, plan digests, owned clean worktree |
| CP02 | The first test commit changes tests and governance records only and its W2 nodes fail because the W2 interface is missing | Source: this SPEC; Oracle: test commit and tree, command, counts and exit 1 |
| CP03 | All nodes and pre gates run on one frozen candidate | Source: PLAN_T-IGX-105-A section 9; Oracle: invocations, counts and exit codes |
| CP04 | Fresh-session replay of every R and CP on the same candidate with PASS; changed paths within the write set plus this SPEC | Source: coordination/README.md 1.5 flow; Oracle: changed-path listing and verifier receipt |

- Mandatory evidence IDs: R01; R02; R03; R04; CP01; CP02; CP03; CP04
- Mandatory gates: focused-adas:pre; adjacent-adaptive:pre; experiment-pdc:pre; execution-budget:pre; ruff:pre; pyright:pre; compileall:pre; plan-digest:pre; ticket-governance:pre; independent-pass:pre; regression-ci:post; enterprise-audit:post; independent-certification:post

Gate commands are those of PLAN_T-IGX-105-A section 9, run serially under scripts/cursor/igx_test_lock.py, with the experiment-pdc and 61-module execution-budget commands of the T-IGX-093-D Test contract without narrowing. Ticket-governance failures on legacy tickets T-IGX-019 to T-IGX-043 present on the baseline belong to another owner: record them, do not fix or waive them.

Definition of Done:
- Every R/CP has a PASS witness on the exact candidate; an existing test or a self-reported claim is not a witness.
- A fresh-session verifier, distinct from the Executor, replayed every R/CP on the same candidate SHA and tree with PASS; its receipt is in REPORT.md. This cannot be waived.
- Every pre gate is PASS; there are no out-of-scope changes or unresolved blocking defects; tenant isolation and changed-file inventory verdicts are recorded.
- Candidate and report are published and verified through the authorized route; CI on the exact candidate SHA is recorded at acceptance.
- Formal G6/IIAC/FRZ review or closure in scope: REQUIRED as applicable under the approved W2 plan, by distinct authorized roles; no self-certification.

## 5. Constraints & Delivery
No change to contracts owners, applications, CI, hooks, dependency manifests, registers, W2-B02 or W2-B03 scope; no production activation, promotion or provider spend. No AI-tool attribution; each commit carries exactly one Ref trailer. No force push, skip variables or alternate credentials. Per Operator direction this SPEC travels in one pull request with its product commits unless the File Exchange checks reject that; the pull request is opened as draft, marked ready only after the independent replay PASS, and merged only by a human. Follow-up for W2-B02: the candidate cap is per proposal call and must be bounded cumulatively there.
Report path: coordination/adaptive-harness-evolution/0006-w2-b01-scoped-deltas-bounded-candidates/REPORT.md, written from REPORT_TEMPLATE.md for every outcome. Never publish failed or unapproved product commits with the report.
