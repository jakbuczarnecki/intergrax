# T-IGX-140-F | II-W1-06 measure existing harness

## Scope

INTELLIGENCE-X master plan package II-W1-06 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:684`). Execute the baseline through the existing admitted runtime on the approved reference workloads and report outcome, cost, latency, interventions and uncertainty. Traceability II-OPR-03, II-OPR-04, II-AC-11.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_BASELINE_REPORT.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_TRIAL_INDEX.csv`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_CUSTODY_LOG.md` (owner of the custody log: the custody party named under II-W1-05)
- `testing_support/intelligence_x/baseline/` (`runner.py`, `report.py`, `__main__.py`)
- `tests/qualification/intelligence_x/baseline/`
- `governance/tickets/T-IGX-140-F.md`
- `governance/tickets/plans/PLAN_T-IGX-140-F.md`

## Priority

Priority once ENTRY-W1 opens (Operator directive 2026-12-05, functionality first): 1) II-W1-05 (T-IGX-140-E), 2) II-W1-06 (T-IGX-140-F), 3) II-W1-03 (T-IGX-140-C), 4) II-W1-07 (T-IGX-140-G), 5) II-W1-02 and II-W1-04 (T-IGX-140-B, -D), minimal. Master plan dependencies still bind: II-W1-06 needs II-W1-03 and II-W1-05 (MP:696); II-W1-07 needs II-W1-02, 03, 04 and 06 (MP:738).
Runnable deliverable: runnable baseline runner in `testing_support/intelligence_x/baseline/` producing receipts and per-family statistics from real runs.

## Plan digest

Plan digest: acab9dc397d70c1b1c4b6b4a2890847c440d75ace3373d7fbe56e0081165698f
Plan: governance/tickets/plans/PLAN_T-IGX-140-F.md

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and no plan
approval is recorded. Dependencies: II-W1-03 and II-W1-05 accepted (MP:696). Viable authorized environment (MP:156). Custody log opened. Matched blind final-population baseline only if required, run by independent custody (MP:700).

## Test contract

See the plan sections "Reproduction commands", "Test contract", "Validator commands" and "Regression scope". Results are recorded as observed. A failure is not fixed.

## Acceptance authority and open Operator decisions

- Package acceptance: the Operator, after independent audit (DEC-22, `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:333`).
- Provider budget authority: DEC-29 (`agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:340`).
- Sources of other decisions: `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC table).
- OPEN: Provider-call cap: at most 600 live calls, 3000000 total tokens and USD 50.
- OPEN: Whether a matched blind final-population baseline is required.
- OPEN: Second approval for live trials (plan approval authorizes none).
- OPEN: Named custody party owning the custody log (from II-W1-05).
- OPEN: authorize new test-tooling code against "No unapproved code changes" (MP:702).
- OPEN: Priority places this package before II-W1-03, but MP:696 requires II-W1-03: build and test the runner after II-W1-05, run real measurements only after II-W1-03, or authorize a sequence amendment.
- OPEN: plan approval itself (not recorded).

## Out of scope

Product code, existing tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Lifecycle state

plan_pending
