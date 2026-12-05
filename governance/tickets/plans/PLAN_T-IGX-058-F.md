# PLAN T-IGX-058-F — Cursor DevOS system repair (execution vs publication)

## Objective

Consolidate Cursor execution and publication instructions so Composer is always the sole executor for authorized ChatGPT instructions, default publication is `DIRECT_DEVELOPMENT`, and `AUTHORIZED_INTEGRATION` (including historical `CHATGPT_DIRECT_IMPLEMENTATION` contracts) remains explicit and unchanged in meaning.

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

## Operator decision

`OD-DEVOS-SYSTEM-REPAIR-01` — consolidated Cursor DevOS configuration repair per central audit (rules consolidation, unambiguous publication, confirmed technical fixes where proven, communication simplification).

## Tasks

1. Rewrite `igx-cursor-direct-execution` — separate execution from `PUBLICATION_MODE`; default `DIRECT_DEVELOPMENT`; preserve `AUTHORIZED_INTEGRATION` schema-1/2 and historical wave contracts.
2. Align Cursor-only `sync_agent_env.py` core substitutions and direct-skill notes with the same semantics (no change to `intergrax-core.md` or Claude surfaces).
3. Update operator progress reporting template (max 12 short lines).
4. Resume four roadmaps in DevOS skill and hub doc per `OD-DEVOS-DELIVERY-RESUME-01`; keep earlier decisions as history.
5. Reproduce publication guard behavior; patch hooks only if a confirmed defect is found in code or local logs.
6. Consolidated governance pytest, ruff, compileall, `sync_agent_env.py --check`, `igx_gov ticket`, guarded push.

## Out of scope

Product runtime, SDD engine contracts/implementation, K6/K7, domain role mandates, IIAC/FRZ/G6, Claude Code configuration, shared Git hooks, CI workflows, branch protection, integration authorization records, enrollment changes, `intergrax-core.md` text.