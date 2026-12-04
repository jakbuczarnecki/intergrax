# T-IGX-140-G | II-W1-07 classify gaps and execution packages

## Scope

INTELLIGENCE-X master plan package II-W1-07 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:726`). Dispose all 69 master plan packages using source evidence (MP:730); bind execution scopes, prerequisites, tests, thresholds, rollback and authority; lock the benchmark and environment trial protocol (MP:742). Traceability II-OPR-01, II-OPR-03, II-OPR-04, II-OPR-07.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DISPOSITIONS.csv` (69 rows)
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_REFINEMENT_RECORDS.md` (W2..W9)
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DEPENDENCY_GRAPH.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_THRESHOLD_LEDGER.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_GAP_RESOLUTION_PLAN.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_CONSUMER_CONTRACT.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_WORKLOAD_ENVELOPE.md`
- `governance/tickets/T-IGX-140-G.md`
- `governance/tickets/plans/PLAN_T-IGX-140-G.md`

## Plan digest

Plan digest: 34e22c9372713c0ed96f787d3da08db9a2588d8c05621d72ba6eab0488fc9da3
Plan: governance/tickets/plans/PLAN_T-IGX-140-G.md

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and no plan
approval is recorded. Dependencies: II-W1-02, II-W1-03, II-W1-04 and II-W1-06 accepted (MP:738). II-W1-05 is consumed through II-W1-06.

## Test contract

See the plan sections "Reproduction commands" and "Test contract". The first command must print `69 69`. A graph check (all references resolve, no cycle) is a stdlib script kept under `.tmp/proof/T-IGX-140-G/<run>/` that reads the dependency graph and disposition CSV; its digest and output are recorded and the disposition CSV must hold exactly the 69 ids. No pytest.

## Out of scope

Product code, tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Lifecycle state

plan_pending
