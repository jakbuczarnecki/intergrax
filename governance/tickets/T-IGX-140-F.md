# T-IGX-140-F | II-W1-06 measure existing harness

Mandate: governance/mandates/M-005.yaml
Implementer session: local_0708ea8e-38f1-40a6-b710-4c22011bacb4

## Scope

INTELLIGENCE-X master plan package II-W1-06 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:684`). Execute the baseline through the existing admitted runtime on the approved reference workloads and report outcome, cost, latency, interventions and uncertainty. Traceability II-OPR-03, II-OPR-04, II-AC-11.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_BASELINE_REPORT.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_TRIAL_INDEX.csv`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_CUSTODY_LOG.md` (owner of the custody log: the orchestrator session)
- `testing_support/intelligence_x/baseline/` (`runner.py`, `report.py`, `__main__.py`)
- `tests/qualification/intelligence_x/baseline/`
- `governance/tickets/T-IGX-140-F.md`
- `governance/tickets/plans/PLAN_T-IGX-140-F.md`

## Priority

Execution order in the W1 package (orchestrator decision 2026-12-05; master plan dependencies bind): E (II-W1-05) -> C (II-W1-03) -> B and D (II-W1-02, II-W1-04, minimal) -> F (II-W1-06) -> G (II-W1-07).
Runnable deliverable: runnable baseline runner in `testing_support/intelligence_x/baseline/` producing receipts and per-family statistics from real runs.

## Plan digest

Plan digest: 1429f824c0e1fb7874601780a05619bba6945cf9af01359a42ca8b004a008e8a
Plan: governance/tickets/plans/PLAN_T-IGX-140-F.md

## Approval history

Historical record, superseded by mandate M-005: "Approved - operator @ 2026-12-05T06:06:40Z (Operator chat reply "Zatwierdzam B..G" of 2026-12-05 in the orchestrator session, verified in its transcript by the W1 session and recorded at this time; Plan digest 1429f824c0e1fb7874601780a05619bba6945cf9af01359a42ca8b004a008e8a; scope: plan approval only; does not open GATE-II-ENTRY; live trials still need the separate Operator approval step)"

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and plan
approval is recorded above. Dependencies: II-W1-03 and II-W1-05 accepted (MP:696). Viable authorized environment (MP:156). Custody log opened. Matched blind final-population baseline only if required, run by independent custody (MP:700). II-W1-05 (T-IGX-140-E) lands `testing_support` first; II-W1-03 (T-IGX-140-C) follows it.

## Test contract

See the plan sections "Reproduction commands", "Test contract", "Validator commands" and "Regression scope". Results are recorded as observed. A failure is not fixed.

## Acceptance authority and open Operator decisions

- Package acceptance: the Operator, after independent audit (DEC-22, `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:333`).
- Provider budget authority: DEC-29 (`agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:340`).
- Sources of other decisions: `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC table).
- Decided (orchestrator, 2026-12-05): caps as proposed: at most 600 live calls, 3000000 total tokens and USD 50; live runs still need the separate Operator step.
- OPEN: Whether a matched blind final-population baseline is required.
- OPEN: Second approval for live trials (plan approval authorizes none).

## Out of scope

Product code, existing tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Write set

Taken from PLAN_T-IGX-140-F "Write set".

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_BASELINE_REPORT.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_TRIAL_INDEX.csv`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_CUSTODY_LOG.md`
- `testing_support/intelligence_x/baseline/`
- `tests/qualification/intelligence_x/baseline/`
- `governance/tickets/T-IGX-140-F.md`
- `governance/tickets/plans/PLAN_T-IGX-140-F.md`

## Review

Pending.

## Lifecycle state

plan_approved

Not executable: W1 execution needs `GATE-II-ENTRY`, which is not open. Mandate M-005 opens no gate.
