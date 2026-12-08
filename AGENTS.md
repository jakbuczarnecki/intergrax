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

**On demand only** (Cursor `@file`, Claude Code `/<rule-id>`, or Operator request): rules in [`agent-env/rules/`](agent-env/rules/) (`intergrax-iteration`, `intergrax-hep-step`, `intergrax-ci-hotfix`), full routing and O1 report [`AGENT_INSTRUCTIONS.md`](docs/project/technical/guides/AGENT_INSTRUCTIONS.md), HEP bootstrap [`hep_step.txt`](docs/project/maintainers/bootstrap/hep_step.txt). Max 3 extra reads with reason; escalate out-of-scope edits. Hooks/CI: [`ENTERPRISE_QUALITY_WORKFLOW.md`](docs/project/technical/guides/ENTERPRISE_QUALITY_WORKFLOW.md). Token setup: [`CURSOR_TOKEN_SETUP.md`](docs/project/technical/guides/CURSOR_TOKEN_SETUP.md).

## Delivery DevOS (product-first)

- **Mandates** ([`governance/mandates/`](governance/mandates/)) authorize; tickets only trace packages; roadmaps give goals, not orchestration ([layers](governance/POLICY-HIERARCHY.md)).
- **Ordinary changes** (product code, tests, docs) need no ticket and no review (core rules, Product first); ticket PRs carry `Ref: governance/tickets/T-IGX-012-A.md`.
- **Role:** default `orchestrator` ([registry](governance/agent-control-plane/role_registry.yaml)); bare SPEC path = execute via [File Exchange](coordination/README.md).
- **Quality before push:** `uv run python -m scripts.governance.igx_gov ticket` (governance checks + regression `fast`).
- **Hub:** [DevOS](docs/project/technical/devos/README.md). IGX-SDD only if the Operator sets `DELIVERY_METHOD: IGX-SDD v0.2` (`/igx-devos-package-delivery`).
