# T-IGX-120-C | II-W1-03 runtime connectivity audit

## Scope

INTELLIGENCE-X master plan package II-W1-03 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:558`). Trace a representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification, from admission to outcome. Requirements II-03, II-OPR-01.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_CONNECTIVITY_MAP.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_PROBE_INDEX.csv`
- `governance/tickets/T-IGX-120-C.md`
- `governance/tickets/plans/PLAN_T-IGX-120-C.md`

## Plan digest

Plan digest: 34d394b52b96ed2fcc9a7d035da0f0bc8ae71f1f6003af284b9a75c8f8c61531
Plan: governance/tickets/plans/PLAN_T-IGX-120-C.md

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and no plan
approval is recorded. Dependencies: II-W1-01 accepted (MP:570). Authorized viable environment for admitted runtime probes (MP:156).

## Test contract

See the plan sections "Reproduction commands" and "Test contract". The pytest command above, one process. The npsc5e module starts a nested `uv run pytest`; run it only if the nested process is admitted by the ticket environment, and remove any `.venv` it creates in the worktree. Goal-trace probes are existing admitted tests or entrypoints; exact node ids and raw output go to `.tmp/proof/T-IGX-120-C/<run>/` with digests in the index. A probe that needs new code is not written.

## Out of scope

Product code, tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Lifecycle state

plan_pending
