# T-IGX-140-G | II-W1-07 classify gaps and execution packages

## Scope

INTELLIGENCE-X master plan package II-W1-07 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:726`). Dispose all 69 master plan packages using source evidence (MP:730); bind execution scopes, prerequisites, tests, thresholds, rollback and authority; lock the benchmark and environment trial protocol (MP:742). Traceability II-OPR-01, II-OPR-03, II-OPR-04, II-OPR-07.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DISPOSITIONS.csv`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_REFINEMENT_RECORDS.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_PROTOCOL_LOCK.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DEPENDENCY_EDGES.csv`
- `testing_support/intelligence_x/gap/` (`graph_check.py`, `__main__.py`)
- `tests/qualification/intelligence_x/gap/`
- `governance/tickets/T-IGX-140-G.md`
- `governance/tickets/plans/PLAN_T-IGX-140-G.md`

## Priority

Priority once ENTRY-W1 opens (Operator directive 2026-12-05, functionality first): 1) II-W1-05 (T-IGX-140-E), 2) II-W1-06 (T-IGX-140-F), 3) II-W1-03 (T-IGX-140-C), 4) II-W1-07 (T-IGX-140-G), 5) II-W1-02 and II-W1-04 (T-IGX-140-B, -D), minimal. Master plan dependencies still bind: II-W1-06 needs II-W1-03 and II-W1-05 (MP:696); II-W1-07 needs II-W1-02, 03, 04 and 06 (MP:738).
Runnable deliverable: runnable dependency-graph and disposition checker in `testing_support/intelligence_x/gap/`, plus executable W2 ticket inputs.

## Plan digest

Plan digest: eee3dc60a6e7b59061804134e29f0f5e4f7fed1fdc038076ac0d8e699bcb3295
Plan: governance/tickets/plans/PLAN_T-IGX-140-G.md

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and no plan
approval is recorded. Dependencies: II-W1-02, II-W1-03, II-W1-04 and II-W1-06 accepted (MP:738). II-W1-05 is consumed through II-W1-06.

## Test contract

See the plan sections "Reproduction commands", "Test contract", "Validator commands" and "Regression scope". Results are recorded as observed. A failure is not fixed.

## Acceptance authority and open Operator decisions

- Package acceptance: the Operator, after independent audit (DEC-22, `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:333`).
- Sources of other decisions: `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC table).
- OPEN: Confirm the reading that "all 69 packages" (MP:730) means 69 disposition rows.
- OPEN: Assign the refined consumer contract and workload envelope (MP:38) to II-W1-07.
- OPEN: Authority approving refinement records and sequence amendments (DEC-13).
- OPEN: Defaults for DEC-04, DEC-05, DEC-06, DEC-13, DEC-15, DEC-18.
- OPEN: Environment trial thresholds and sample rules.
- OPEN: authorize new test-tooling code against "No unapproved code changes" (MP:744).
- OPEN: Priority places this package before II-W1-02 and II-W1-04, which it depends on (MP:738): finish both first, or authorize a sequence amendment.
- OPEN: plan approval itself (not recorded).

## Out of scope

Product code, existing tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Lifecycle state

plan_pending
