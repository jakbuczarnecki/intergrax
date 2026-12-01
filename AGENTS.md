# Intergrax - Agent Instructions (stub)

> **Doc map:** [`DOCUMENTATION_MAP.md`](docs/project/technical/DOCUMENTATION_MAP.md).

**Intergrax** is a four-tier **Agent OS / Harness AI** runtime (Python 3.12, `uv`):

```text
Tier-0 intergrax/  · Tier-1 intergrax/runtime/  · Tier-2 agents/  · Tier-3 applications/
```

**Hard boundaries (never violate):**

```text
intergrax/ MUST NOT import from agents/ or applications/
agents/ MUST NOT import from applications/
applications/ MAY import from agents/ and intergrax/
```

**Doc pairs:** `docs/project/architecture/<DOMAIN>.md` ↔ `docs/project/maintainers/plans/<DOMAIN>.md`; capability features under `docs/project/capabilities/` (hub [`README.md`](docs/project/capabilities/README.md)).

## Rule loading (Cursor · Claude Code)

**SSOT:** [agent-env](agent-env/README.md) (rules/skills/plans). `.cursor/`, `.claude/`: only generated adapters (`uv run python scripts/governance/sync_agent_env.py`). **Always-on:** [core](agent-env/rules/intergrax-core.md), [English commits](agent-env/rules/intergrax-english-only-commits.md).

**On demand only** - load only when explicitly referenced (Cursor `@file`, Claude Code `/<rule-id>`) or operator asks for that mode:

| Artifact | When |
|----------|------|
| [`intergrax-iteration.md`](agent-env/rules/intergrax-iteration.md) | New domain session, F3 workflow, iteration closeout |
| [`intergrax-hep-step.md`](agent-env/rules/intergrax-hep-step.md) | HEP / EVID implementation step |
| [`intergrax-ci-hotfix.md`](agent-env/rules/intergrax-ci-hotfix.md) | CI/test hotfix - new chat; no docs/arch |
| [`AGENT_INSTRUCTIONS.md`](docs/project/technical/guides/AGENT_INSTRUCTIONS.md) | Full routing, verification, ADR, Full O1 report |
| [`hep_step.txt`](docs/project/maintainers/bootstrap/hep_step.txt) | HEP step bootstrap (with operator step prompt) |

**Default:** on-demand rules only when cited; max 3 extra reads with reason; escalate out-of-scope edits (`intergrax-core.md`). Hooks/CI: [`ENTERPRISE_QUALITY_WORKFLOW.md`](docs/project/technical/guides/ENTERPRISE_QUALITY_WORKFLOW.md). Token setup: [`CURSOR_TOKEN_SETUP.md`](docs/project/technical/guides/CURSOR_TOKEN_SETUP.md).

## Delivery DevOS (ticket-first)

- **Tickets SSOT:** [`governance/tickets/`](governance/tickets/) — every product-path batch needs `T-IGX-<NN>-<L>.md`.
- **Commit trailer:** `Ref: governance/tickets/T-IGX-012-A.md` on commits touching `intergrax/`, `agents/`, `applications/`, `scripts/`.
- **Role:** default `orchestrator` ([registry](governance/agent-control-plane/role_registry.yaml)); bare SPEC path = execute via [File Exchange](coordination/README.md).
- **Quality before push:** `uv run python -m scripts.governance.igx_gov ticket` (wraps ticket Ref check + regression `fast`).
- **Hub:** [DevOS](docs/project/technical/devos/README.md). `DELIVERY_METHOD: IGX-SDD v0.2` opts into `agent-env/skills/igx-devos-ticket-driven-work/SKILL.md`.
