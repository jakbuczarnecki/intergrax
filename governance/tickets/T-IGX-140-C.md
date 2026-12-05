# T-IGX-140-C | II-W1-03 runtime connectivity audit

## Scope

INTELLIGENCE-X master plan package II-W1-03 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:558`). Trace a representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification, from admission to outcome. Requirements II-03, II-OPR-01.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_CONNECTIVITY_MAP.md`
- `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py`
- `governance/tickets/T-IGX-140-C.md`
- `governance/tickets/plans/PLAN_T-IGX-140-C.md`

## Priority

Priority once ENTRY-W1 opens (Operator directive 2026-12-05, functionality first): 1) II-W1-05 (T-IGX-140-E), 2) II-W1-06 (T-IGX-140-F), 3) II-W1-03 (T-IGX-140-C), 4) II-W1-07 (T-IGX-140-G), 5) II-W1-02 and II-W1-04 (T-IGX-140-B, -D), minimal. Master plan dependencies still bind: II-W1-06 needs II-W1-03 and II-W1-05 (MP:696); II-W1-07 needs II-W1-02, 03, 04 and 06 (MP:738).
Runnable deliverable: runnable goal-to-verdict connectivity probe `tests/qualification/intelligence_x/connectivity/test_goal_to_verdict_probe.py` with real output.

## Plan digest

Plan digest: 08480b16ab6d85ee34df7f28e20be9c1eb747f964dcdd4a177ebb52e05e6a314
Plan: governance/tickets/plans/PLAN_T-IGX-140-C.md

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and no plan
approval is recorded. Dependencies: II-W1-01 accepted (MP:570). Authorized viable environment for admitted runtime probes (MP:156).

## Test contract

See the plan sections "Reproduction commands", "Test contract", "Validator commands" and "Regression scope". Results are recorded as observed. A failure is not fixed.

## Acceptance authority and open Operator decisions

- Package acceptance: the Operator, after independent audit (DEC-22, `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:333`).
- Provider budget authority: DEC-29 (`agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:340`).
- Sources of other decisions: `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC table).
- OPEN: Provider-call cap: at most 20 live calls, 100000 total tokens and USD 5.
- OPEN: No existing test proves a positive path from goal admission through planner and validator to a verification verdict (plan finding F-C-1): accept it as a required finding, or require a positive result from the probe in this write-set before acceptance.
- OPEN: authorize new test-tooling code against "No unapproved code changes" (MP:576).
- OPEN: Priority places this package after II-W1-06, which depends on it (MP:696): run the probes before any baseline measurement.
- OPEN: plan approval itself (not recorded).

## Out of scope

Product code, existing tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Lifecycle state

plan_pending
