# T-IGX-140-E | II-W1-05 reference workload suite

## Scope

INTELLIGENCE-X master plan package II-W1-05 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:642`). Design and seal families REF-II-01..06 (MP:3375, MP:3226-3231) with independent oracles, failure taxonomy, datasets, repeated-trial method and workload profiles, and the four populations and custody contract of MP section 9 (MP:3364). Traceability II-OPR-03, II-OPR-04, II-AC-11, II-OPR-07.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_PROTOCOL.md`
- `testing_support/intelligence_x/__init__.py`
- `testing_support/intelligence_x/workloads/` (task sets as data and code, `oracle.py`, `contamination.py`, `profiles.py`, `manifest.json`, `__main__.py`)
- `tests/qualification/intelligence_x/workloads/`
- `governance/tickets/T-IGX-140-E.md`
- `governance/tickets/plans/PLAN_T-IGX-140-E.md`

## Priority

Priority once ENTRY-W1 opens (Operator directive 2026-12-05, functionality first): 1) II-W1-05 (T-IGX-140-E), 2) II-W1-06 (T-IGX-140-F), 3) II-W1-03 (T-IGX-140-C), 4) II-W1-07 (T-IGX-140-G), 5) II-W1-02 and II-W1-04 (T-IGX-140-B, -D), minimal. Master plan dependencies still bind: II-W1-06 needs II-W1-03 and II-W1-05 (MP:696); II-W1-07 needs II-W1-02, 03, 04 and 06 (MP:738).
Runnable deliverable: runnable reference task sets, oracle, contamination check and load profiles in `testing_support/intelligence_x/workloads/`.

## Plan digest

Plan digest: b1a49feb0128f293362edd4e7b6ab472a948d396e557c53584672d0d678dfaab
Plan: governance/tickets/plans/PLAN_T-IGX-140-E.md

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and no plan
approval is recorded. Dependencies: II-W1-01 accepted (MP:654). Named human custody party recorded in the ticket before plan approval (DEC-10, DEC-18).

## Test contract

See the plan sections "Reproduction commands", "Test contract", "Validator commands" and "Regression scope". Results are recorded as observed. A failure is not fixed.

## Acceptance authority and open Operator decisions

- Package acceptance: the Operator, after independent audit (DEC-22, `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:333`).
- Sources of other decisions: `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC table).
- OPEN: Custody party (named human).
- OPEN: Storage location of sealed wave and final content.
- OPEN: Blind baseline and reveal authority.
- OPEN: Signing mechanism of the protocol revision.
- OPEN: Numeric parameters of the six load profiles, sample rules and SLO/thresholds.
- OPEN: authorize new test-tooling code against "No unapproved code changes" (MP:660).
- OPEN: plan approval itself (not recorded).

## Out of scope

Product code, existing tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Lifecycle state

plan_pending
