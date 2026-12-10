---
description: Intergrax Harness AI - iteration workflow, session protocol (F3)
loading: explicit
---

# Intergrax - Iteration Instruction

Implement **Intergrax Harness AI / Agent OS**. Root `AGENTS.md` = stub (~350 tok). Full reference: `@docs/project/technical/guides/AGENT_INSTRUCTIONS.md`. Symbol lookup: `@docs/project/technical/guides/SYMBOL_INDEX.md`.

**I1/O1:** always-on `intergrax-core.md` (section Token use) - input/output token budget.

## F3 - session

```text
ONE DOMAIN = ONE NEW CHAT
```

Audit / implement / closeout: one domain per chat. Scope: an explicit unit task is its own scope; a named campaign, roadmap, layer or module is scoped only by its delivery specification (core, Delivery specifications). Track work in the active plan and the PR description. HEP steps: `@docs/project/maintainers/bootstrap/hep_step.txt`. Platform audit: `@docs/audit_results/AUDIT_PROTOCOL.md` only when operator requests audit.

## Domain read scope (when I1 allows load)

- **Read (reference only, never a source of tasks):** arch hub read-scope block + plan hub read-scope + **one** satellite plan the task cites.
- **Audits:** follow `docs/audit_results/AUDIT_PROTOCOL.md`; load campaign result files only when operator cites them.
- **Max:** one file >5k tok per session unless RESUME cites more.

## Never violate

```text
Tier-0 intergrax/ · Tier-1 runtime/ · Tier-2 agents/ · Tier-3 applications/
intergrax/ ↛ agents/|applications/   agents/ ↛ applications/
```

Anything beyond that scope only with explicit operator approval.

Repository artifacts: English. Operator chat: session language. Commit and integrate inside the task scope without asking; after `igx_gov prepush` passes, push the branch (never force), open the PR and merge by `igx_gov merge` per class (`/igx-autonomy`) without asking.

Verification / ADR / routing: `@docs/project/technical/guides/AGENT_INSTRUCTIONS.md` when needed.
