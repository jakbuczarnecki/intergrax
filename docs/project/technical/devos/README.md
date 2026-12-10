# Delivery DevOS documentation hub

The Delivery DevOS is the system that builds Intergrax with AI coding agents. It is not the product runtime orchestration
(`intergrax/runtime/`, see [ORCHESTRATION.md](../../architecture/ORCHESTRATION.md)).

It has two layers, named in [`governance/POLICY-HIERARCHY.md`](../../../../governance/POLICY-HIERARCHY.md):

- **Layer A - agent operating layer:** rules, skills, subagents, hooks, `igx_gov`, the merge guard, review routes, CI and
  GitHub settings, and the tests that protect them. It decides how an agent works and why.
- **Layer B - delivery layer:** delivery specifications (`docs/project/maintainers/delivery-specifications/`, the only
  execution scope of a campaign, roadmap, layer or module), roadmaps, requirements, plans, File Exchange and acceptance. It
  decides what is delivered and what it is worth, never how agents work.
- **Authorization** sits between them: the Operator's order under one global policy says who may do what.
- Layer A enforces; layer B supplies substance. Layer B never widens, replaces or tightens a layer A rule.

Start with [ARCHITECTURE.md](./ARCHITECTURE.md).

| Document | Purpose |
|---|---|
| [ARCHITECTURE.md](./ARCHITECTURE.md) | Entry: the two layers, actors, diagrams, who decides what, design rationale |
| [AGENT-OPERATING-LAYER.md](./AGENT-OPERATING-LAYER.md) | Layer A in full |
| [DELIVERY-LAYER.md](./DELIVERY-LAYER.md) | Layer B in full |
| [AGENT-ARCHITECTURE.md](./AGENT-ARCHITECTURE.md) | Roles and control plane (summary) |
| [PARALLEL-EXECUTION.md](./PARALLEL-EXECUTION.md) | Worktrees and subagents (summary) |
| [CI-TIER-MAP.md](./CI-TIER-MAP.md) | Local profiles, CI jobs, required checks (summary) |
| [INDEPENDENT-REVIEW-HANDOFF.md](./INDEPENDENT-REVIEW-HANDOFF.md) | C4 code review routes; G6 / IIAC separation |
| [EVIDENCE-AND-CERTIFICATION.md](./EVIDENCE-AND-CERTIFICATION.md) | Delivery, verification, certification |
| [DEVELOPER-QUALITY-PROCESS.md](./DEVELOPER-QUALITY-PROCESS.md) | `igx_gov prepush`, hooks, bypass |
| [OPERATIONS-AND-RECOVERY.md](./OPERATIONS-AND-RECOVERY.md) | Locks, failed gates, merge refusals |
| [TOKEN_ECONOMY.md](./TOKEN_ECONOMY.md) | Claude Code token economy (runtime-specific) |
| [EXEC_ENV_WAVE_FLOW.md](../guides/EXEC_ENV_WAVE_FLOW.md) | Short order-to-merge package flow |
| [CURSOR_SOFTWARE_FACTORY.md](./CURSOR_SOFTWARE_FACTORY.md) | Optional Cursor factory tooling |
| [DCP closure backlog](../../../../governance/DCP-CLOSURE-BACKLOG.md) | Historical W1-W8 closure program |

Source locations:

- Policy: `governance/GOVERNANCE-MANIFEST.yaml`, `governance/policy-registry.yaml`, `governance/POLICY-HIERARCHY.md`.
- Archived tickets (non-binding): `governance/tickets/`.
- Control plane: `governance/agent-control-plane/`. Merge policy: `governance/merge_policy/protected_paths.yaml`.
- Canonical agent environment: `agent-env/` (adapters in `.claude/`, `.cursor/`, `.codex/` are generated).
- CLI: `uv run python -m scripts.governance.igx_gov` (`prepush`, `doctor`, `merge`, `review-record`, `review-run`, ...).

Cursor publication modes are described in [AGENT-OPERATING-LAYER.md](./AGENT-OPERATING-LAYER.md#63-cursor-and-codex). The
roadmap neutrality standard and IGX-SDD are in [DELIVERY-LAYER.md](./DELIVERY-LAYER.md#3-roadmaps) and
[section 8](./DELIVERY-LAYER.md#8-optional-igx-sdd-v02).
