# T-IGX-058-F — Cursor DevOS system repair (SYSTEM-REPAIR-01)

## Scope

Consolidated repair of Cursor DevOS configuration: unify execution vs publication semantics, default `DIRECT_DEVELOPMENT`, preserve `AUTHORIZED_INTEGRATION` and historical wave contracts, simplify operator reporting, align DevOS docs with `OD-DEVOS-DELIVERY-RESUME-01`, and qualify publication guards (code change only if a defect is confirmed).

Does not amend T-IGX-058-E plan/digest or lifecycle. Uses existing operator authorization where sufficient.

## Plan digest

Plan digest: 81d575c60145bee01e808b5f8b8aa6510e4a48c44eabdc6350bb8c4bf397fab1

Plan: `governance/tickets/plans/PLAN_T-IGX-058-F.md`

## Approved

Approved: operator @ 2026-12-01T11:03:58+01:00

Authorization: OD-DEVOS-SYSTEM-REPAIR-01 — consolidated Cursor DevOS configuration repair package.

## Operator decision — OD-DEVOS-SYSTEM-REPAIR-01 (verbatim)

> Akceptuję wykonanie jednego skonsolidowanego pakietu naprawczego konfiguracji Cursor DevOS.
>
> Decyzja dotyczy zakresu przedstawionego w audycie centralnym: konsolidacji reguł, jednoznacznej publikacji, naprawy potwierdzonych błędów technicznych i uproszczenia komunikacji.

## Write set

```text
governance/tickets/T-IGX-058-F.md
governance/tickets/plans/PLAN_T-IGX-058-F.md
agent-env/rules/igx-cursor-direct-execution.md
agent-env/rules/igx-cursor-progress-reporting.md
scripts/governance/sync_agent_env.py
.cursor/rules/igx-cursor-direct-execution.mdc
.cursor/rules/igx-cursor-progress-reporting.mdc
.cursor/rules/intergrax-core.mdc
.cursor/skills/*/SKILL.md
agent-env/skills/igx-devos-ticket-driven-work/SKILL.md
docs/project/technical/devos/README.md
```

## Test contract

```text
uv run --no-sync pytest -q tests/unit/governance/test_cursor_candidate_publication.py tests/unit/governance/test_cursor_development_push.py tests/unit/governance/test_cursor_integration_guard.py tests/unit/governance/test_cursor_integrator.py tests/unit/governance/test_agent_env_sync.py tests/unit/governance/test_claude_surface_unchanged.py
uv run --no-sync ruff check scripts/governance/sync_agent_env.py
uv run --no-sync python -m compileall -q scripts/governance/sync_agent_env.py scripts/hooks/cursor_development_push.py scripts/hooks/igx_cursor_integration_guard.py
uv run --no-sync python scripts/governance/sync_agent_env.py --check
uv run --no-sync python -m scripts.governance.igx_gov ticket
```

## Out of scope

Product paths, SDD engine implementation, K6/K7 activation, domain mandates, IIAC/FRZ/G6, Claude Code surfaces, Git hooks and CI workflow edits (unless pre-existing hook behavior already covered by tests), enrollment changes, T-IGX-058-E mutation, publication hook code without confirmed defect.

## Checkpoint

- Mandatory pytest (6 modules): 289 passed
- `sync_agent_env.py --check`: OK
- `igx_gov ticket`: PASS
- Publication: `git -C D:/Projekty/_wt/intergrax/ii-w0-c-dev-push push origin development` → `dc91fed21` on `origin/development`
- Hooks: no code change; guard correctly denies compound shell (`;` before push); standalone `git -C <checkout> push origin development` passes

## Lifecycle state

quality_gate