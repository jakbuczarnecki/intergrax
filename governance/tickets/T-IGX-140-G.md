# T-IGX-140-G | II-W1-07 classify gaps and execution packages

Mandate: governance/mandates/M-005.yaml
Implementer session: local_0708ea8e-38f1-40a6-b710-4c22011bacb4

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

Execution order in the W1 package (orchestrator decision 2026-12-05; master plan dependencies bind): E (II-W1-05) -> C (II-W1-03) -> B and D (II-W1-02, II-W1-04, minimal) -> F (II-W1-06) -> G (II-W1-07).
Runnable deliverable: runnable dependency-graph and disposition checker in `testing_support/intelligence_x/gap/`, plus executable W2 ticket inputs.

## Plan digest

Plan digest: 9f9b911c12ffb2404126bfc1676a145a301b7d4846bb7b4f89e32432f5f96790
Plan: governance/tickets/plans/PLAN_T-IGX-140-G.md

## Approval history

Historical record, superseded by mandate M-005: "Approved - operator @ 2026-12-05T06:06:40Z (Operator chat reply "Zatwierdzam B..G" of 2026-12-05 in the orchestrator session, verified in its transcript by the W1 session and recorded at this time; Plan digest 9f9b911c12ffb2404126bfc1676a145a301b7d4846bb7b4f89e32432f5f96790; scope: plan approval only; does not open GATE-II-ENTRY)"

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and plan
approval is recorded above. Dependencies: II-W1-02, II-W1-03, II-W1-04 and II-W1-06 accepted (MP:738). II-W1-05 is consumed through II-W1-06. II-W1-05 (T-IGX-140-E) accepted: it lands `testing_support` first.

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

## Out of scope

Product code, existing tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Write set

Taken from PLAN_T-IGX-140-G "Write set".

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DISPOSITIONS.csv`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_REFINEMENT_RECORDS.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_PROTOCOL_LOCK.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DEPENDENCY_EDGES.csv`
- `testing_support/intelligence_x/gap/`
- `tests/qualification/intelligence_x/gap/`
- `governance/tickets/T-IGX-140-G.md`
- `governance/tickets/plans/PLAN_T-IGX-140-G.md`

## Review

Pending.

## Lifecycle state

plan_approved

Not executable: W1 execution needs `GATE-II-ENTRY`, which is not open. Mandate M-005 opens no gate.
