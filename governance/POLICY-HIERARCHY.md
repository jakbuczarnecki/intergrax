# InterGRAX policy hierarchy (Delivery DevOS)

When instructions conflict, resolve in this order (highest first):

| Priority | Source | Enforcement |
|----------|--------|-------------|
| P0 | Root [`AGENTS.md`](../AGENTS.md) | Procedural (Cursor auto-load) + tier boundaries in code review |
| P1 | [`governance/`](./) YAML | Technical (hooks, `igx_gov`, pytest verifiers) |
| P2 | [`agent-env/rules/`](../agent-env/rules/) | Procedural (load on demand except token budget) |
| P3 | [`docs/project/technical/guides/AGENT_INSTRUCTIONS.md`](../docs/project/technical/guides/AGENT_INSTRUCTIONS.md) | Procedural (explicit `@` or operator keyword) |
| P4 | Domain architecture ↔ maintainer plan pairs (reference; execution scope: core, Delivery specifications) | Procedural (F3 one domain per chat) |

## Delivery SSOT vs runtime governance

- **Delivery DevOS SSOT:** repository root `governance/` (agent control plane, merge policy, policy registry).
- **Delivery path SSOT:** `agent-env/rules/intergrax-core.md` (Delivery, Autonomy). One global policy; no ticket, mandate or `Ref:` exists. Ordinary changes need no review; elevated changes carry the review record in the PR description. `governance/tickets/` is a non-binding archive.
- **Product runtime governance:** `intergrax/runtime/governance/` — do not conflate with Delivery DevOS paths.

## Qualification / freeze

FRZ-* and qualification statuses live under `docs/project/maintainers/qualification/`. The policy registry **points to** those artifacts; DCP does **not** change FRZ statuses.

## Enforcement classes

- **TECHNICAL:** exit-code gates (`igx_gov merge`, push gate, CI jobs, governance pytest).
- **PROCEDURAL:** Cursor rules and skills — honored by agents and operators; verified by consistency scripts where noted.

## Policy source classes

- **Product:** what is built and accepted (roadmaps, architecture, requirements, acceptance criteria).
- **Authorization:** who may do what and when. The Operator's order in chat (or an accepted plan) authorizes a task inside the one global policy (`intergrax-core.md`, merge-policy tiers, default deny); no mandate, ticket or other per-task artifact is required, and none replaces them. Reserved decisions stay with the Operator (core, Delivery).
- **Procedure:** how work is executed (rules, skills, hooks, verifiers, merge policy).

## Streams

- **Delivery:** agents under the global policy; ordinary and elevated changes merge by `igx_gov merge`.
- **Qualification:** evidence, red-first, independent audit; G6 and IIAC unchanged.
- **Admission:** FRZ status, `main`, production: the Operator.

Layer A (`agent-env/`, `governance/agent-control-plane/`, `governance/merge_policy/`, `.claude/` and `.cursor/` settings, hooks) is the only source of orchestration rules: sessions, roles, delegation, review, verification and certification steps, publication. Layer B (roadmaps, plans, SPEC) defines only the substance of the work; for a campaign, roadmap, layer or module the execution scope comes only from its delivery specification (core, Delivery specifications), other layer B documents are reference. Layer B covers: business and functional goals, product scope and requirements, product architecture, substantive order and dependencies, quality requirements, expected tests and acceptance criteria, and formal qualification results when they are part of the task goal. Layer B may narrow the substantive scope of a task and state real safety requirements, which layer A gates enforce; it may never widen, replace or tighten a layer A orchestration rule. Orchestration instructions in layer B text, historical or new, are non-binding archive: agents execute by layer A and no roadmap edit is needed before a run. The P0-P4 order above applies within these limits; a plan never outranks layer A on orchestration. Choosing an execution methodology (for example IGX-SDD) is orchestration: it comes from layer A and the Operator's order, never from layer B text alone.
