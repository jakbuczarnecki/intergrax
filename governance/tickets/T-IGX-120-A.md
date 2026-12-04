# T-IGX-120-A | II-W1-01 mechanism and contract inventory (read-only baseline candidate)

## Scope

INTELLIGENCE-X master plan package II-W1-01. Produce a source-backed inventory of mechanisms, contracts, host
composition, tests and existing tickets at `development` @ 3f24b7bdbba173e84004735a81b23fd6ae892cbd.

Standing: READ-ONLY BASELINE CANDIDATE, a pre GATE-II-ENTRY contribution. Not accepted evidence, not qualification, not
package acceptance. ENTRY-W1 is not open.

Write set: `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md`,
`docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.csv`, this ticket and its plan.

## Plan digest

Plan digest: d40108b43e4f7ff2351d4522a60c577bdc9d3128d296c8e8d672739568c71ab4
Plan: governance/tickets/plans/PLAN_T-IGX-120-A.md

## Test contract

- One pytest process over the test modules named in the `tests_run` column of the inventory CSV; results are recorded
  per row as observed. Failures are recorded, not fixed.
- `scripts/governance/plan_digest.py`, `scripts/governance/verify_ticket_lifecycle.py --plan`,
  `scripts/docs/check_docs_domain_pairs.py`. `verify_plan_approval` is expected to fail: no approval line is recorded.

## Out of scope

Product code, tests, scripts, dependencies, environment, W1-02..W1-07 outputs, gate records and register rows.

## Lifecycle state

plan_pending
