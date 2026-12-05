# PLAN T-IGX-058-E — DEVOS publication evolution (schema-2 integration continuation)

## Objective

Extend the existing Cursor candidate publisher (`scripts/cursor/igx_publish_candidate.py`) with explicit delivery modes `DIRECT_DEVELOPMENT` and `AUTHORIZED_INTEGRATION`, preserving schema-1 behavior and adding schema-2 continuation of an existing draft integration PR against canonical remote authorization.

## Write set

```text
governance/tickets/T-IGX-058-E.md
governance/tickets/plans/PLAN_T-IGX-058-E.md
scripts/cursor/igx_publish_candidate.py
scripts/hooks/cursor_development_push.py
agent-env/rules/igx-cursor-direct-execution.md
.cursor/rules/igx-cursor-direct-execution.mdc
tests/unit/governance/test_cursor_candidate_publication.py
tests/unit/governance/test_cursor_development_push.py
tests/unit/governance/test_cursor_integration_guard.py
docs/project/technical/devos/README.md
```

## Operator decision

`OD-DEVOS-PUBLICATION-01` — systemic correction of Cursor/DevOS publication for standard development push and explicitly authorized integration candidate publication.

## Tasks

1. Schema-2 authorization validation and canonical remote authority binding.
2. Integration identity, separate target/integration anchors, incremental commit-range and cumulative PR scope preservation.
3. Read-only preflight and idempotent non-force publication without new PR under schema-2.
4. Windows uv child-process PATH inheritance for governance gates.
5. Cursor direct-execution rule and DevOS README semantics.
6. Comprehensive governance regression qualification.

## Out of scope

Shell guard modifications, integrator, shared hooks, CI, branch protection, product runtime, AHE authorization record creation, PR #815 mutation.