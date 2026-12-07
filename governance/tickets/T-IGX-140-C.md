# T-IGX-140-C | II-W1-03 runtime connectivity audit

Mandate: governance/mandates/M-005.yaml
Implementer session: local_0708ea8e-38f1-40a6-b710-4c22011bacb4

## Scope

INTELLIGENCE-X master plan package II-W1-03 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:558`). Trace a representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification, from admission to outcome. Requirements II-03, II-OPR-01.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_CONNECTIVITY_MAP.md`
- `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py`
- `governance/tickets/T-IGX-140-C.md`
- `governance/tickets/plans/PLAN_T-IGX-140-C.md`

## Priority

Execution order in the W1 package (orchestrator decision 2026-12-05; master plan dependencies bind): E (II-W1-05) -> C (II-W1-03) -> B and D (II-W1-02, II-W1-04, minimal) -> F (II-W1-06) -> G (II-W1-07).
Runnable deliverable: runnable goal-to-verdict connectivity probe `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py` with real output.

## Plan digest

Plan digest: 60ec95ad2958b3af91d125bd135168d0a0ae5e49936efaeac816a3485f880a1a
Plan: governance/tickets/plans/PLAN_T-IGX-140-C.md

## Approval history

Historical record, superseded by mandate M-005: "Approved - operator @ 2026-12-05T06:06:40Z (Operator chat reply "Zatwierdzam B..G" of 2026-12-05 in the orchestrator session, verified in its transcript by the W1 session and recorded at this time; Plan digest 60ec95ad2958b3af91d125bd135168d0a0ae5e49936efaeac816a3485f880a1a; scope: plan approval only; does not open GATE-II-ENTRY)"

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and plan
approval is recorded above. Dependencies: II-W1-01 accepted (MP:570). Authorized viable environment for admitted runtime probes (MP:156). II-W1-05 (T-IGX-140-E) accepted: it lands `testing_support` first (package sequencing, stricter than MP:570).

## Test contract

See the plan sections "Reproduction commands", "Test contract", "Validator commands" and "Regression scope". Results are recorded as observed. A failure is not fixed.

## Acceptance authority and open Operator decisions

- Package acceptance: the Operator, after independent audit (DEC-22, `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:333`).
- Provider budget authority: DEC-29 (`agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:340`).
- Sources of other decisions: `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC table).
- Decided (orchestrator, 2026-12-05): caps as proposed: at most 20 live calls, 100000 total tokens and USD 5; live runs still need the separate Operator step.
- Decided (orchestrator, 2026-12-05): a missing goal-to-verdict path (F-C-1) is reported as a measured finding feeding a W2 ticket; no product wiring.

## Out of scope

Product code, existing tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Write set

Taken from PLAN_T-IGX-140-C "Write set".

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_CONNECTIVITY_MAP.md`
- `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py`
- `governance/tickets/T-IGX-140-C.md`
- `governance/tickets/plans/PLAN_T-IGX-140-C.md`

## Review

Pending.

## Lifecycle state

plan_approved

Not executable: W1 execution needs `GATE-II-ENTRY`, which is not open. Mandate M-005 opens no gate.
