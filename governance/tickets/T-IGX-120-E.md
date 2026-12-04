# T-IGX-120-E | II-W1-05 reference workload suite

## Scope

INTELLIGENCE-X master plan package II-W1-05 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:642`). Design and seal families REF-II-01..06 (MP:3375, MP:3226-3231) with independent oracles, failure taxonomy, datasets, repeated-trial method and workload profiles, and the four populations and custody contract of MP section 9 (MP:3364). Traceability II-OPR-03, II-OPR-04, II-AC-11, II-OPR-07.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_WORKLOAD_FAMILIES.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_FIXTURE_MANIFEST.json`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_CUSTODY_PROTOCOL.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_fixtures/` (development and tuning fixtures only)
- `governance/tickets/T-IGX-120-E.md`
- `governance/tickets/plans/PLAN_T-IGX-120-E.md`

## Plan digest

Plan digest: 5598a1169fb94dd0ba412e5faaa58b713c28faf1005af769536a17c4b9244075
Plan: governance/tickets/plans/PLAN_T-IGX-120-E.md

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and no plan
approval is recorded. Dependencies: II-W1-01 accepted (MP:654). Named human custody party recorded in the ticket before plan approval (DEC-10, DEC-18).

## Test contract

See the plan sections "Reproduction commands" and "Test contract". Digest reproduction (last command) must match the manifest for every allowed fixture. Overlap and material-equivalence check between populations and one injected contamination case must be shown to be detected, using a script kept under `.tmp/proof/T-IGX-120-E/<run>/` with its digest recorded. No pytest.

## Out of scope

Product code, tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Lifecycle state

plan_pending
