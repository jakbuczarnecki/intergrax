# InterGRAX policy hierarchy (Delivery DevOS)

When instructions conflict, resolve in this order (highest first):

| Priority | Source | Enforcement |
|----------|--------|-------------|
| P0 | Root [`AGENTS.md`](../AGENTS.md) | Procedural (Cursor auto-load) + tier boundaries in code review |
| P1 | [`governance/`](./) YAML + tickets | Technical (hooks, `igx_gov`, pytest verifiers) + procedural (ticket lifecycle, ticket packages only) |
| P2 | [`agent-env/rules/`](../agent-env/rules/) | Procedural (load on demand except token budget) |
| P3 | [`docs/project/technical/guides/AGENT_INSTRUCTIONS.md`](../docs/project/technical/guides/AGENT_INSTRUCTIONS.md) | Procedural (explicit `@` or operator keyword) |
| P4 | Domain architecture ↔ maintainer plan pairs | Procedural (F3 one domain per chat) |

## Delivery SSOT vs runtime governance

- **Delivery DevOS SSOT:** repository root `governance/` (tickets, agent control plane, policy registry).
- **Delivery path SSOT:** `agent-env/rules/intergrax-core.md` (Delivery, Autonomy). Ordinary changes need no ticket, `Ref:`, review or lifecycle update; ticket lifecycle applies to ticket packages (elevated paths, open ticket packages) only.
- **Product runtime governance:** `intergrax/runtime/governance/` — do not conflate with Delivery DevOS paths.

## Qualification / freeze

FRZ-* and qualification statuses live under `docs/project/maintainers/qualification/`. The policy registry **points to** those artifacts; DCP does **not** change FRZ statuses.

## Enforcement classes

- **TECHNICAL:** exit-code gates (`verify_commit_ticket_refs.py`, push gate, CI jobs, governance pytest).
- **PROCEDURAL:** Cursor rules, skills, ticket lifecycle fields — honored by agents and operators; verified by consistency scripts where noted.

## Policy source classes

- **Product:** what is built and accepted (roadmaps, architecture, requirements, acceptance criteria).
- **Authorization:** who may do what and when (Operator decisions, delegation and authorization records, ticket approvals). A mandate (`governance/mandates/`, T-IGX-177-A) is an authorization record: scope, permissions, budget, validity; never orchestration.
- **Procedure:** how work is executed (rules, skills, hooks, verifiers, merge policy).

Layer A (`agent-env/`, `governance/agent-control-plane/`, `governance/merge_policy/`, `.claude/` and `.cursor/` settings, hooks) is the only source of orchestration rules: sessions, roles, delegation, review, verification and certification steps, publication. Layer B (roadmaps, tickets, plans, SPEC) defines only the substance of the work: business and functional goals, product scope and requirements, product architecture, substantive order and dependencies, quality requirements, expected tests and acceptance criteria, and formal qualification results when they are part of the task goal. Layer B may narrow the substantive scope of a task and state real safety requirements, which layer A gates enforce; it may never widen, replace or tighten a layer A orchestration rule. Orchestration instructions in layer B text, historical or new, are non-binding archive: agents execute by layer A and no roadmap edit is needed before a run. The P0-P4 order above applies within these limits; a ticket or plan never outranks layer A on orchestration. Choosing an execution methodology (for example IGX-SDD) is orchestration: it comes from layer A and the Operator's authorization, never from layer B text alone.
