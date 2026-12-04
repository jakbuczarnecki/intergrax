# T-IGX-140-C | II-W1-03 runtime connectivity audit

## Scope

INTELLIGENCE-X master plan package II-W1-03 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:558`). Trace a representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification, from admission to outcome. Requirements II-03, II-OPR-01.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_CONNECTIVITY_MAP.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-03_PROBE_INDEX.csv`
- `governance/tickets/T-IGX-140-C.md`
- `governance/tickets/plans/PLAN_T-IGX-140-C.md`

## Plan digest

Plan digest: e3761b8644d07515000c67d17c2fe9bde237a046ef7e8d8a05d883991c00e9d6
Plan: governance/tickets/plans/PLAN_T-IGX-140-C.md

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and no plan
approval is recorded. Dependencies: II-W1-01 accepted (MP:570). Authorized viable environment for admitted runtime probes (MP:156).

## Test contract

See the plan sections "Reproduction commands" and "Test contract". The pytest command above, one process. The npsc5e module starts a nested `uv run pytest`; run it only if the nested process is admitted by the ticket environment, and remove any `.venv` it creates in the worktree. Goal-trace probes are existing admitted tests or entrypoints; exact node ids and raw output go to `.tmp/proof/T-IGX-140-C/<run>/` with digests in the index. A probe that needs new code is not written.

## Out of scope

Product code, tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Lifecycle state

plan_pending
