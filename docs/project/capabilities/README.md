<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Multi-layer Feature Documentation

**Status:** Canonical documentation structure
**Purpose:** Document cross-layer Intergrax capabilities that cut across multiple architecture domains while preserving the existing `docs/project/architecture/<DOMAIN>.md` ↔ `docs/project/maintainers/plans/<DOMAIN>.md` 1:1 layer rule.

---

## Why this structure exists

Intergrax has two kinds of technical work:

1. **Domain-layer work** - belongs to one architecture domain and its matching implementation plan.
2. **Multi-layer feature work** - delivers one product/runtime capability by coordinating changes across several domains.

Domain-layer work remains documented in the existing 1:1 structure:

```text
docs/project/architecture/<DOMAIN>.md
docs/project/maintainers/plans/<DOMAIN>.md
```

Multi-layer features use a parallel 1:1 structure under `docs/project/capabilities`:

```text
docs/project/capabilities/architecture/<FEATURE>.md
docs/project/capabilities/architecture/satellites/
docs/project/capabilities/plan/<FEATURE>.md
docs/project/capabilities/plan/satellites/
```

Feature **hubs** (`architecture/<FEATURE>.md`, `plan/<FEATURE>.md`) are Cursor entry points for analysis and implementation. **Satellites** hold bulky cross-domain sync registers and extended detail - same explicit-load rule as domain-layer `docs/project/architecture/satellites` and `docs/project/maintainers/plans/satellites` (listed in `.cursorignore`).

Do **not** create `docs/project/capabilities/satellites` at the features root. Satellites belong under each hub tier, not beside `architecture` and `plan`.

---

## Rules

1. Do not create `docs/project/maintainers/plans/<FEATURE>.md` for a multi-layer feature unless `<FEATURE>` is promoted into a full architecture domain with a matching `docs/project/architecture/<FEATURE>.md`.
2. Every file in `docs/project/capabilities/plan` must have a matching file in `docs/project/capabilities/architecture`.
3. Every file in `docs/project/capabilities/architecture` must have a matching file in `docs/project/capabilities/plan`.
4. Feature architecture documents describe cross-layer capability boundaries, ownership, integration points, invariants, and safety rules.
5. Feature plan documents coordinate phases across domains, but domain-specific implementation rows still belong in the owning `docs/project/maintainers/plans/<DOMAIN>.md` files when implementation begins.
6. Feature plans must identify the domain plan rows they depend on or intend to add.
7. Feature docs must not override domain-layer architecture. They coordinate it.
8. Feature satellites follow the same hub + satellite split as domain docs: `architecture/satellites` for architecture-side registers, `plan/satellites` for plan-side registers. Load at most one satellite per session unless RESUME cites more.

### Domain-vs-feature example: Autonomous Work / Virtual Workforce

`AUTONOMOUS_WORK` is a **DOMAIN**, not a feature, because it owns new reusable platform semantics: `WorkerDefinition`, `WorkerInstance`, durable Responsibility/Goal, worker lifecycle, work-intake/wake-up semantics and worker-level recovery composition. Its canonical pair is:

```text
docs/project/architecture/AUTONOMOUS_WORK.md
docs/project/maintainers/plans/AUTONOMOUS_WORK.md
```

`Virtual Worker` is the primary product-facing abstraction of that domain.

A future `VIRTUAL_WORKFORCE` feature pair may be created **only when** product/runtime composition needs a cross-layer coordinator spanning Autonomous Work, Collaborative Work, Governed Execution, CodeCraft, Observability, Hosting and other domain owners. That future feature must not become the owner of Worker contracts.

This is analogous to `MULTIPLAYER_AI`: Multiplayer is a cross-layer feature, while `COLLABORATIVE_WORK` is the anchor domain owning core collaborative semantics.

---

## Current multi-layer features

| Feature | Guide | Architecture | Plan | Status |
|---------|-------|--------------|------|--------|
| `TOKEN_OPTIMIZATION` | [`token_optimization/README.md`](token_optimization/README.md) | [`architecture/TOKEN_OPTIMIZATION.md`](architecture/TOKEN_OPTIMIZATION.md) | [`plan/TOKEN_OPTIMIZATION.md`](plan/TOKEN_OPTIMIZATION.md) | Implemented foundation; TOKEN-10 cache-aware runtime and proof planned |
| `LANGCHAIN_INDEPENDENCE` | - | [`architecture/LANGCHAIN_INDEPENDENCE.md`](architecture/LANGCHAIN_INDEPENDENCE.md) | [`plan/LANGCHAIN_INDEPENDENCE.md`](plan/LANGCHAIN_INDEPENDENCE.md) | Architecture and migration roadmap awaiting review; implementation not started |
| `MULTIPLAYER_AI` | - | [`architecture/MULTIPLAYER_AI.md`](architecture/MULTIPLAYER_AI.md) | [`plan/MULTIPLAYER_AI.md`](plan/MULTIPLAYER_AI.md) | Per the maturity section of the architecture file (`MULTIPLAYER_AI.md`, Summary): enterprise core through MP-7 "implemented/closed in its certified scopes"; MP-8, MP-9 planned. Feature-local, not IIAC certified; no independent-audit artefact located; not an ARCH-FREEZE closure |
| `INTEGRAX_INTELLIGENCE` | [`INTELLIGENCE-X-MASTER-PLAN.md`](../../../governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md) | [`architecture/INTEGRAX_INTELLIGENCE.md`](architecture/INTEGRAX_INTELLIGENCE.md) | [`plan/INTEGRAX_INTELLIGENCE.md`](plan/INTEGRAX_INTELLIGENCE.md) | **Ratified architecture (OD-INTELLIGENCE-01)** — `INTELLIGENCE-X`; canonical WBS in [`INTELLIGENCE-X-MASTER-PLAN.md`](../../../governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md); execution register owns closure status; runtime qualification not established |
| `SCENARIO_FACTORY` | [`SCENARIO_FACTORY_ROADMAP.md`](../maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md) | [`architecture/SCENARIO_FACTORY.md`](architecture/SCENARIO_FACTORY.md) | [`plan/SCENARIO_FACTORY.md`](plan/SCENARIO_FACTORY.md) | **Proposed** - SCENARIO-FACTORY-X (SFX) post-freeze product stage; pre-freeze docs/research/design SFX-P0..P4 open *(historical, superseded 2026-12-14: the SFX-P0..P4 pre-freeze docs work is closed as `SFX_PRE_FREEZE_DOCS_CLOSED`, source roadmap `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` line 268)*; SFX-P5+ gated by ARCH-FREEZE CLOSED and GATE-SFX-ENTRY; SSOT: SFX roadmap set (accepted; active once `development` contains the finalization change that adds the acceptance record) |
| `ARTIFACT_LIFECYCLE` | - | [`architecture/ARTIFACT_LIFECYCLE.md`](architecture/ARTIFACT_LIFECYCLE.md) | [`plan/ARTIFACT_LIFECYCLE.md`](plan/ARTIFACT_LIFECYCLE.md) | Implemented by PDC-X B-D8 (ADR-PDC-08; four artifact classes, domain-owned); registered here by B-P6-R; no certification claimed |
| `EVOL_X_CHANGE_SAFETY` | - | [`architecture/EVOL_X_CHANGE_SAFETY.md`](architecture/EVOL_X_CHANGE_SAFETY.md) | [`plan/EVOL_X_CHANGE_SAFETY.md`](plan/EVOL_X_CHANGE_SAFETY.md) | Stage status: see the roadmap row `EVOL-X` (the roadmap decides) |
| `MCP_SERVER` | - | [`architecture/MCP_SERVER.md`](architecture/MCP_SERVER.md) | [`plan/MCP_SERVER.md`](plan/MCP_SERVER.md) | Stage status: see the roadmap row `MCP-SERVER-X` (the roadmap decides) |

**Reserved future product/cross-layer concept:** `VIRTUAL_WORKFORCE` — no feature pair exists yet; canonical worker semantics belong to [`../architecture/AUTONOMOUS_WORK.md`](../architecture/AUTONOMOUS_WORK.md).

**Satellites (on demand):**

| Feature | Architecture satellite | Plan satellite |
|---------|------------------------|----------------|
| `TOKEN_OPTIMIZATION` | [`architecture/satellites/TOKEN_OPTIMIZATION_domain_architecture_cross_references.md`](architecture/satellites/TOKEN_OPTIMIZATION_domain_architecture_cross_references.md) | [`plan/satellites/TOKEN_OPTIMIZATION_domain_plan_cross_references.md`](plan/satellites/TOKEN_OPTIMIZATION_domain_plan_cross_references.md) |
| `LANGCHAIN_INDEPENDENCE` | [`architecture/satellites/LANGCHAIN_INDEPENDENCE_dependency_inventory.md`](architecture/satellites/LANGCHAIN_INDEPENDENCE_dependency_inventory.md) | [`plan/satellites/LANGCHAIN_INDEPENDENCE_domain_plan_cross_references.md`](plan/satellites/LANGCHAIN_INDEPENDENCE_domain_plan_cross_references.md) |

---

## Feature architecture files without a plan pair

Rule 3 above requires a matching plan file for every feature architecture file. At baseline three architecture files have none. They are recorded here, and not in the feature index above, because the pair checker treats every row of that index as a feature that must have both an architecture file and a plan file (EQO-A remediation note, as of 2026-11-16).

| Feature | Architecture | Plan | Tracker or disposition |
|---------|--------------|------|------------------------|
| `COMPAT_X_CONTRACT_SCHEMA_EVOLUTION` | [`architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md`](architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md) | none | Roadmap rows `COMPAT-X` (stage table and ledger) |
| `TOKEN_OPTIMIZATION_CACHE_PREFIX_STABILIZATION` | [`architecture/TOKEN_OPTIMIZATION_CACHE_PREFIX_STABILIZATION.md`](architecture/TOKEN_OPTIMIZATION_CACHE_PREFIX_STABILIZATION.md) | none (parent feature plan: [`plan/TOKEN_OPTIMIZATION.md`](plan/TOKEN_OPTIMIZATION.md), section TOKEN-10) | Addendum to [`architecture/TOKEN_OPTIMIZATION.md`](architecture/TOKEN_OPTIMIZATION.md) |
| `PROOF_DATA_PACKAGE_DISTRIBUTION` | [`architecture/PROOF_DATA_PACKAGE_DISTRIBUTION.md`](architecture/PROOF_DATA_PACKAGE_DISTRIBUTION.md) | none | Proof infrastructure, satellite of the stages `QUAL-X` and `EBH-6`; promote-or-demote register entry ADR-REG-004 decided as demotion by the Operator on 2026-11-16 (closing the entry is a separate action) |

## Authoring flow

```text
idea / audit instruction
  → classify: DOMAIN or FEATURE
  → DOMAIN: docs/project/architecture/<DOMAIN>.md ↔ docs/project/maintainers/plans/<DOMAIN>.md
  → FEATURE: docs/project/capabilities/architecture/<FEATURE>.md ↔ docs/project/capabilities/plan/<FEATURE>.md
  → update affected domain architecture files
  → add concrete rows to affected domain plans when implementation begins
  → implement only the ordered scope (unit task, or the delivery specification of a named campaign, roadmap, layer or module)
  → gate + journal
```

Use feature docs for coordination. Use domain docs for ownership and implementation truth.
