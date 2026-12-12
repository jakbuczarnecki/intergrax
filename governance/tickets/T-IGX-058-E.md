# T-IGX-058-E — DEVOS publication evolution (schema-2 integration continuation)

## Scope

Systemic correction of Cursor/DevOS publication: preserve schema-1 candidate publication and direct development push; add schema-2 `AUTHORIZED_INTEGRATION` continuation of an existing draft PR under canonical remote authorization; improve Windows uv visibility for child governance processes; update execution rules and DevOS documentation.

Operator decision: **OD-DEVOS-PUBLICATION-01** (approved in operator chat 2026-11-29).

## Plan digest

Plan digest: dfac280f8ce6fe5a26d9ab7d2c233eeaeaa25f6f4f06d4350e8d0a2f0deaf074

Plan: `governance/tickets/plans/PLAN_T-IGX-058-E.md`

## Approved

Approved: operator @ 2026-11-29T08:24:00+01:00

Authorization: OD-DEVOS-PUBLICATION-01 — DEVOS-PUB-01 systemic publication correction (standard development push and authorized integration candidate continuation).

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

## Test contract

```text
uv run --no-sync pytest -q tests/unit/governance/test_cursor_candidate_publication.py tests/unit/governance/test_cursor_development_push.py tests/unit/governance/test_cursor_integration_guard.py tests/unit/governance/test_cursor_integrator.py tests/unit/governance/test_agent_env_sync.py tests/unit/governance/test_claude_surface_unchanged.py
uv run --no-sync ruff check scripts/cursor/igx_publish_candidate.py scripts/hooks/cursor_development_push.py tests/unit/governance/test_cursor_candidate_publication.py tests/unit/governance/test_cursor_development_push.py tests/unit/governance/test_cursor_integration_guard.py
uv run --no-sync python -m compileall -q scripts/cursor/igx_publish_candidate.py scripts/hooks/cursor_development_push.py
uv run --no-sync python scripts/governance/sync_agent_env.py --check
uv run --no-sync python -m scripts.governance.igx_gov ticket
```

## Out of scope

`scripts/hooks/igx_cursor_integration_guard.py`, `scripts/cursor/igx_integrator.py`, `.cursor/hooks.json`, shared Git hooks, CI workflows, branch protection, trusted policy pins, Claude Code configuration, role registry, IIAC/FRZ, product runtime, ADAS/AHE authorization records, PR #815 mutation.

## Lifecycle state

in_progress