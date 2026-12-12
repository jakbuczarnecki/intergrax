# Documentation map

**Purpose:** Single navigation hub for Intergrax docs - *what to read, when, and what each artifact is for*.
This file does **not** duplicate canon content; it routes to the authoritative source per topic.

**Audiences:** new developers · Cursor operators · AI coding agents.

Public readers looking for product value, proof paths, evaluation, partnership or license routes should start with [PUBLIC_DOCUMENTATION_MAP.md](../community/PUBLIC_DOCUMENTATION_MAP.md).

---

## Quick routing

| You need… | Read |
|-----------|------|
| Project overview and quick start | [README.md](../../../README.md) |
| **Platform configuration** (env, LLM, embeddings) | [PLATFORM_CONFIGURATION.md](guides/PLATFORM_CONFIGURATION.md) |
| **Configuration / tenant isolation / state semantics** (canonical owners are the stage certification records; no separate architecture pair) | CONFIG-X [CONFIG_X_CONFIGURATION_PROVIDER_VENDOR_ACTIVATION_CERTIFICATION.md](../maintainers/qualification/CONFIG_X_CONFIGURATION_PROVIDER_VENDOR_ACTIVATION_CERTIFICATION.md) · TENANT-X [TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md](../maintainers/qualification/TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md) · STATE-X [STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md](../maintainers/qualification/STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md) · configuration usage guide above · stage status: roadmap rows `CONFIG-X`, `TENANT-X`, `STATE-X` |
| **Public documentation map** (reader routes, proof paths) | [PUBLIC_DOCUMENTATION_MAP.md](../community/PUBLIC_DOCUMENTATION_MAP.md) |
| **Public documentation architecture** (maintainer contract) | [public-adoption/PUBLIC_DOCUMENTATION_ARCHITECTURE.md](../maintainers/public-adoption/PUBLIC_DOCUMENTATION_ARCHITECTURE.md) |
| **Governed Execution** (policy enforcement capability) | [GOVERNED_EXECUTION.md](../architecture/GOVERNED_EXECUTION.md) |
| **Security owner chain** (runtime hardening decision, execution-engine threat model, D1-D8 responsibility matrix; no separate security architecture pair) | [ADR-PDC-06](../maintainers/architecture/ADR_PDC_06_RUNTIME_SECURITY_HARDENING.md) · [EXECUTION_ENGINE_SECURITY_BOUNDARY_AND_THREAT_MODEL.md](../maintainers/architecture/EXECUTION_ENGINE_SECURITY_BOUNDARY_AND_THREAT_MODEL.md) · [SECURITY_ARCHITECTURE_D1_D8.md](../maintainers/architecture/satellites/SECURITY_ARCHITECTURE_D1_D8.md) · decision [PDC-P3-D03](../maintainers/qualification/platform_domain_completeness/PDC_ARCHITECTURE_DECISIONS.md) · architecture owner [GOVERNED_EXECUTION.md](../architecture/GOVERNED_EXECUTION.md) |
| **Central Diagnostics** (canonical Problem spine, authority, qualification) | [DIAGNOSTICS.md](../architecture/DIAGNOSTICS.md) · engine [DIAGNOSTIC_E2E_MATRIX_HARDEN_4A.md](../maintainers/qualification/DIAGNOSTIC_E2E_MATRIX_HARDEN_4A.md) · platform [DIAGNOSTIC_PLATFORM_ADOPTION_MATRIX.md](../maintainers/qualification/DIAGNOSTIC_PLATFORM_ADOPTION_MATRIX.md) · [DIAGNOSTIC_MULTI_SCENARIO_E2E_MATRIX.md](../maintainers/qualification/DIAGNOSTIC_MULTI_SCENARIO_E2E_MATRIX.md) · **X1 gap baseline (evidence):** [OBS_DIAG_UNIVERSAL_ENTERPRISE_GAP_BASELINE_X1.md](../maintainers/audits/OBS_DIAG_UNIVERSAL_ENTERPRISE_GAP_BASELINE_X1.md) |
| **Observability** (HOS, RuntimeEvent, export) | [OBSERVABILITY.md](../architecture/OBSERVABILITY.md) · **X1 gap baseline (evidence):** [OBS_DIAG_UNIVERSAL_ENTERPRISE_GAP_BASELINE_X1.md](../maintainers/audits/OBS_DIAG_UNIVERSAL_ENTERPRISE_GAP_BASELINE_X1.md) |
| **Decision System** (canonical lifecycle, verification, deliberation) | [DECISION_SYSTEM.md](../architecture/DECISION_SYSTEM.md) · [DECISION_VERIFICATION.md](../architecture/DECISION_VERIFICATION.md) · [DECISION_DELIBERATION.md](../architecture/DECISION_DELIBERATION.md) · **L1–L18 reference:** [DECISION_SYSTEM_ARCHITECTURE.md](../architecture/DECISION_SYSTEM_ARCHITECTURE.md) · **Closure:** [DS-E2E-15J-DECISION-SYSTEM-FINAL-ARCHITECTURE-CLOSURE.md](../maintainers/qualification/DS-E2E-15J-DECISION-SYSTEM-FINAL-ARCHITECTURE-CLOSURE.md) · **Platform cert:** [INTEGRAX_FINAL_PLATFORM_CERTIFICATION.md](../maintainers/qualification/INTEGRAX_FINAL_PLATFORM_CERTIFICATION.md) · **Core freeze:** [INTEGRAX_CORE_PLATFORM_FREEZE.md](../maintainers/qualification/INTEGRAX_CORE_PLATFORM_FREEZE.md) |
| **Token Optimization main guide** | [capabilities/token_optimization/README.md](../capabilities/token_optimization/README.md) |
| **Autonomous Work / Virtual Worker** | [AUTONOMOUS_WORK.md](../architecture/AUTONOMOUS_WORK.md) · [maintainers/plans/AUTONOMOUS_WORK.md](../maintainers/plans/AUTONOMOUS_WORK.md) |
| **Capability Catalog & Discovery** (federated discovery of Agents, Skills, and Tools; dynamic capability discovery boundaries; governance handoff) | [CAPABILITY_CATALOG_AND_DISCOVERY.md](../architecture/CAPABILITY_CATALOG_AND_DISCOVERY.md) · [maintainers/plans/CAPABILITY_CATALOG_AND_DISCOVERY.md](../maintainers/plans/CAPABILITY_CATALOG_AND_DISCOVERY.md) |
| **This map** (roles and workflows) | `docs/project/technical/DOCUMENTATION_MAP.md` |
| **Extend Intergrax / build plugins** | [EXTENSION_AUTHOR_GUIDE.md](guides/EXTENSION_AUTHOR_GUIDE.md) → surface matrix → domain guide · design: [PLATFORM_PLUGINS.md](../architecture/PLATFORM_PLUGINS.md) |
| Architecture hub (primary 24 baseline + additional canonical domain pairs) | [intergrax_runtime_architecture.md](../architecture/intergrax_runtime_architecture.md) |
| **Integrax Intelligence** (cross-domain platform capability; architecture ratified OD-INTELLIGENCE-01) | [INTEGRAX_INTELLIGENCE.md](../capabilities/architecture/INTEGRAX_INTELLIGENCE.md) · [Execution register](../capabilities/plan/INTEGRAX_INTELLIGENCE.md) · [Master Roadmap (archive, reference)](../../../governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md) · program `INTELLIGENCE-X` (runtime qualification not established; W1 NOT_AUTHORIZED) |
| Multi-layer capability docs | [capabilities/README.md](../capabilities/README.md) - includes `TOKEN_OPTIMIZATION`, `LANGCHAIN_INDEPENDENCE` |
| Domain architecture canon | `docs/project/architecture/<DOMAIN>.md` |
| **Vendor / backend neutrality owner chain** | roadmap section 3.0.8 (Vendor / Backend Neutrality & Cross-Layer Replaceability) in [PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md](../maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md) · evidence [VENDOR_BACKEND_NEUTRALITY_AND_REPLACEABILITY_EVIDENCE.md](../maintainers/qualification/VENDOR_BACKEND_NEUTRALITY_AND_REPLACEABILITY_EVIDENCE.md) · ENT-AUDIT-X control `VBN-INVENTORY-DRIFT` in [ANNEX_C_CONTROL_MATRIX.md](../maintainers/qualification/ent_audit_x/ANNEX_C_CONTROL_MATRIX.md) (inventory-drift gate: `tests/qualification/ebh_5/test_ebh_5_g06_enterprise_integrity_gates.py`) |
| **Qualification directory index** (what is in `maintainers/qualification/`, the registers, the ECAP entrypoints) | [maintainers/qualification/README.md](../maintainers/qualification/README.md) · debt and exceptions register [enterprise_debt_register/README.md](../maintainers/qualification/enterprise_debt_register/README.md) |
| Implementation status / backlog | `docs/project/maintainers/plans/<DOMAIN>.md` |
| Strategy, invariants, authoring guides | [guides/README.md](guides/README.md) |
| **Documentation Design System** (domain / feature hub standard) | [DOCUMENTATION_DESIGN_SYSTEM.md](guides/DOCUMENTATION_DESIGN_SYSTEM.md) |
| Work with Cursor (AI agent) | [AGENTS.md](../../../AGENTS.md) + [AGENT_INSTRUCTIONS.md](guides/AGENT_INSTRUCTIONS.md) |
| **Delivery DevOS** (two layers: agent operating layer + delivery layer) | [devos/ARCHITECTURE.md](devos/ARCHITECTURE.md) · [AGENT-OPERATING-LAYER.md](devos/AGENT-OPERATING-LAYER.md) · [DELIVERY-LAYER.md](devos/DELIVERY-LAYER.md) · hub [devos/README.md](devos/README.md) · [ENTERPRISE_QUALITY_WORKFLOW.md](guides/ENTERPRISE_QUALITY_WORKFLOW.md) |
| Merge policy, package flow | [`governance/merge_policy/`](../../../governance/merge_policy/) · [EXEC_ENV_WAVE_FLOW.md](guides/EXEC_ENV_WAVE_FLOW.md) |
| File Exchange (SPEC / REPORT between sessions) | [`coordination/README.md`](../../../coordination/README.md) |
| Cursor token budget (F2 / F3) | [CURSOR_TOKEN_SETUP.md](guides/CURSOR_TOKEN_SETUP.md) |
| Platform audit procedure | [audit_results/README.md](../../audit_results/README.md) |
| **Platform proofs** (methodology, scenario/conformance library) | [platform_proofs/README.md](../../../platform_proofs/README.md) |
| Conduct a platform audit | [audit_results/AUDIT_PROTOCOL.md](../../audit_results/AUDIT_PROTOCOL.md) |
| Remediate accepted audit findings | [audit_results/AUDIT_REMEDIATION_PROTOCOL.md](../../audit_results/AUDIT_REMEDIATION_PROTOCOL.md) |
| Audit campaigns and historical results | [audit_results/](../../audit_results/) |
| Layer closeout (LCM 1–6) | [LAYER_COMPLETION_MODE.md](guides/LAYER_COMPLETION_MODE.md) |
| Architectural decisions | [adr/README.md](adr/README.md) |
| **Governed external execution** (ownership, lifecycle, invariants) | [platform/governed_external_execution.md](platform/governed_external_execution.md) |
| **Partner validation readiness** (GEC / ImpeachmentRight five-point matrix) | [integrations/impeachmentright_validation_readiness.md](../integrations/impeachmentright_validation_readiness.md) |
| Contributing / PR process | [CONTRIBUTING.md](../../../CONTRIBUTING.md) |

Canonical domain pair index: [architecture hub § Domain pair index (primary 24)](../architecture/intergrax_runtime_architecture.md#domain-pair-index-primary-24) plus [additional canonical DOMAIN pairs](../architecture/intergrax_runtime_architecture.md#architecture-artifact-classification-register).

### Execution / Decision / Nexus navigation classes

| Topic | Class | Route |
|-------|-------|-------|
| Execution Engine (sole legal execution authority) | **CANONICAL** (frozen core) | [UNIFIED_EXECUTION_ARCHITECTURE.md](../architecture/UNIFIED_EXECUTION_ARCHITECTURE.md) · [UNIFIED_EXECUTION_RUNTIME.md](../architecture/UNIFIED_EXECUTION_RUNTIME.md) |
| Decision System (semantic capability hosted by Execution) | **CANONICAL** | [DECISION_SYSTEM.md](../architecture/DECISION_SYSTEM.md) + verification/deliberation sub-hubs |
| Nexus orchestration flow | **SUPPORTING** (private implementation; not public execution API) | [NEXUS_EXECUTION_FLOW.md](../architecture/NEXUS_EXECUTION_FLOW.md) · [ORCHESTRATION.md](../architecture/ORCHESTRATION.md) |
| Critic verification snapshot | **HISTORICAL** | [CRITIC_VERIFICATION.md](../architecture/CRITIC_VERIFICATION.md) |
| Maintainer qualification / freeze registers | **QUALIFICATION** | [INTEGRAX_CORE_PLATFORM_FREEZE.md](../maintainers/qualification/INTEGRAX_CORE_PLATFORM_FREEZE.md) |
| Extended engineering depth | **SATELLITE** | `docs/project/architecture/satellites/*` (on demand) |

### Decision System - progressive technical routing

```text
Decision System
├ architecture hub ............... DECISION_SYSTEM.md
├ Verification / Deliberation .... paired sub-hubs (subordinate to Decision System)
├ extended depth ................. satellites/DECISION_*_extended_depth.md (one per hub, on demand)
└ implementation plan ............ maintainers/plans/DECISION_*.md
```

[`CRITIC_VERIFICATION.md`](../architecture/CRITIC_VERIFICATION.md) = **HISTORICAL** migration snapshot only — canonical decision semantics live under **Decision System** (Execution-hosted); not current decision authority.

---

## Document roles (what each artifact is)

| Artifact | Role | Not |
|----------|------|-----|
| [README.md](../../../README.md) | Human-facing project intro, maturity snapshot, extended doc index | Full Cursor workflow reference |
| [PUBLIC_DOCUMENTATION_MAP.md](../community/PUBLIC_DOCUMENTATION_MAP.md) | Public reader navigation - intent routes, proof paths, maturity boundary | Technical domain pairs, Cursor workflow |
| [public-adoption/PUBLIC_DOCUMENTATION_ARCHITECTURE.md](../maintainers/public-adoption/PUBLIC_DOCUMENTATION_ARCHITECTURE.md) | Maintainer-owned public information architecture | Implementation plans, detailed claims |
| [DOCUMENTATION_MAP.md](DOCUMENTATION_MAP.md) | Navigation only - Szukasz → Czytaj | Canon, plan rows, audit prompts |
| [intergrax_runtime_architecture.md](../architecture/intergrax_runtime_architecture.md) | Architecture hub indexing primary domain-pair baseline plus additional canonical domain pairs | Per-domain deep spec (use pair files) |
| `docs/project/architecture/<DOMAIN>.md` | **What** the harness should do (contracts, design) | Implementation tracker |
| `docs/project/maintainers/plans/<DOMAIN>.md` | **What is done / next** (phases, rows, gates) | Architecture spec |
| `docs/project/capabilities/architecture/<FEATURE>.md` | **Cross-layer feature architecture** - coordinates domain pairs | Domain canon replacement |
| `docs/project/capabilities/plan/<FEATURE>.md` | **Cross-layer feature plan** - phases across domains; domain rows stay in owning `docs/project/maintainers/plans/<DOMAIN>.md` | Standalone domain plan |
| `docs/project/capabilities/architecture/satellites/` · `docs/project/capabilities/plan/satellites/` | Feature satellite registers (`.cursorignore`; explicit `@` / `Read` only) | Feature root `satellites/` |
| [guides/](guides/README.md) | Cross-cutting strategy, invariants, authoring, audit methodology | Domain canon |
| [DOCUMENTATION_DESIGN_SYSTEM.md](guides/DOCUMENTATION_DESIGN_SYSTEM.md) | **Hub authoring standard** - front section, visuals, gates, maintenance for `architecture/<DOMAIN>.md` and feature hubs | Domain content, plan rows |
| [platform/governed_external_execution.md](platform/governed_external_execution.md) | Cross-cutting platform capability: governed external execution (ownership · lifecycle · invariants) | ADR text, GEC product trackers |
| [integrations/impeachmentright_validation_readiness.md](../integrations/impeachmentright_validation_readiness.md) | Partner-facing readiness / five-point compatibility matrix for governed external execution | Platform architecture canon, attestation/EBE design |
| [AGENTS.md](../../../AGENTS.md) | Agent auto-load **stub** (about 730 tokens, size-gated at 60 lines) | Full agent instructions |
| [AGENT_INSTRUCTIONS.md](guides/AGENT_INSTRUCTIONS.md) | Full AI agent reference (routing, verification, ADR, O1 output) | Human onboarding doc |
| [agent-env/](../../../agent-env/README.md) | Single source of truth for rules, skills, subagents and plans (Cursor, Claude Code and Codex adapters are generated) | Routing and O1 report format (those stay in AGENT_INSTRUCTIONS) |
| [bootstrap/*.txt](../maintainers/bootstrap/README.md) | Copy-paste **first message** for a new agent chat (HEP, CI preflight, micro implement) | Stored audit results |
| [platform_proofs/](../../../platform_proofs/) | **Proof Library** - protocol, authoring, scenario/conformance packages; execution via `scripts/proof/` | Product proofs, public dashboard, duplicate runners |
| [audit_results/](../../audit_results/) | **Canonical** platform audit methodology, campaigns, results, remediation status | Architecture canon or implementation plan |
| [audit_results/AUDIT_PROTOCOL.md](../../audit_results/AUDIT_PROTOCOL.md) | Model-executable adversarial audit instruction | Per-domain generated prompts |
| [audit_results/AUDIT_REMEDIATION_PROTOCOL.md](../../audit_results/AUDIT_REMEDIATION_PROTOCOL.md) | Remediation workflow from accepted findings | Duplicate audit narrative in plans |
| [LAYER_COMPLETION_MODE.md](guides/LAYER_COMPLETION_MODE.md) | **When/how** deep domain closeout (LCM steps) | Bootstrap paste file |

**One source of truth per topic.** Canonical platform and cross-cutting documentation lives under `docs/project/`. Application-owned technical canon lives under `applications/*/docs/` (architecture, implementation plan, build/deploy, ADRs, application evidence). Agent-owned technical canon lives under `agents/*/docs/` (architecture, implementation plan, ADRs). Code-local README files and workflow-adjacent artifacts may remain at the application or agent root when required by tooling; those are not competing documentation roots.

---

## By audience

### New developer (human)

1. [README.md](../../../README.md) - overview, install, verify
2. [intergrax_runtime_architecture.md](../architecture/intergrax_runtime_architecture.md) - pick a domain
3. Domain-layer pair: `docs/project/architecture/<DOMAIN>.md` + `docs/project/maintainers/plans/<DOMAIN>.md`
4. Cross-layer capabilities (when relevant): [capabilities/README.md](../capabilities/README.md) - `docs/project/capabilities/architecture/<FEATURE>.md` ↔ `docs/project/capabilities/plan/<FEATURE>.md`
5. [SYSTEM_INVARIANTS.md](guides/SYSTEM_INVARIANTS.md) before changing code
6. [CONTRIBUTING.md](../../../CONTRIBUTING.md) for PR workflow

Authoring: [AGENT_CREATION_GUIDE.md](guides/AGENT_CREATION_GUIDE.md) · Tier-3: [applications/USAGE.md](../../../applications/USAGE.md)

**Extend Intergrax (plugins):** [EXTENSION_AUTHOR_GUIDE.md](guides/EXTENSION_AUTHOR_GUIDE.md) - surface decision tree + 12-surface matrix → domain author guide or architecture pair. System design: [PLATFORM_PLUGINS.md](../architecture/PLATFORM_PLUGINS.md). Maintainer audit/roadmap: [PLATFORM_PLUGIN_DOCUMENTATION_AUDIT.md](../maintainers/plans/PLATFORM_PLUGIN_DOCUMENTATION_AUDIT.md) (not the first stop for plugin authors).

### Cursor operator (audit / remediate / implement)

| Goal | Start here |
|------|------------|
| Design / run platform proof | [platform_proofs/PLATFORM_PROOF_AUTHORING_GUIDE.md](../../../platform_proofs/PLATFORM_PROOF_AUTHORING_GUIDE.md) |
| Conduct platform audit | [audit_results/AUDIT_PROTOCOL.md](../../audit_results/AUDIT_PROTOCOL.md) |
| Remediate accepted findings | [audit_results/AUDIT_REMEDIATION_PROTOCOL.md](../../audit_results/AUDIT_REMEDIATION_PROTOCOL.md) |
| Implement plan / HEP step | [bootstrap/hep_step.txt](../maintainers/bootstrap/hep_step.txt) or [micro_implement.txt](../maintainers/bootstrap/micro_implement.txt) |
| Deep layer closeout (LCM) | [LAYER_COMPLETION_MODE.md](guides/LAYER_COMPLETION_MODE.md) |
| CI preflight before push | [bootstrap/07_ci_preflight.txt](../maintainers/bootstrap/07_ci_preflight.txt) |

**F3:** one domain = one new chat when auditing or implementing a single domain layer.

### AI coding agent (Cursor)

```text
AGENTS.md (stub)  →  AGENT_INSTRUCTIONS.md  →  agent-env/rules/intergrax-iteration.md
```

- Load domain canon on demand - not bulk guides (respect `.cursorignore`)
- Platform audit: follow [audit_results/AUDIT_PROTOCOL.md](../../audit_results/AUDIT_PROTOCOL.md) - load campaign paths only when operator cites them
- Default scope: gate maintenance in [plan/PLATFORM_FOUNDATION.md](../maintainers/plans/PLATFORM_FOUNDATION.md) hub read-scope

---

## What not to load by default

| Path / pattern | Why |
|----------------|-----|
| `.cursorignore` entries | Token budget; grep `SYS-INV-*` or `@` explicit |
| Full multi-thousand-line plan hubs | Use hub read-scope + one satellite |
| `docs/audit_results/` | Campaign artifacts - load only when auditing/remediating or operator cites path |
| Unrelated domain pairs | F3: one domain per session |
| [llms-full.txt](../../../llms-full.txt) | Bulk context; prefer hub + pair |

---

## Workflow overview

```text
                    DOCUMENTATION_MAP.md
                            │
         ┌──────────────────┼──────────────────┐
         ▼                  ▼                  ▼
    Human dev          Cursor op           AI agent
    README             audit_results/        AGENTS.md
    CONTRIBUTING       AUDIT_PROTOCOL        AGENT_INSTRUCTIONS
         │                  │                  │
         └──────────►  architecture ↔ plan  ◄─┘
                    (canonical domain pairs via hub)
                    capabilities/architecture ↔ capabilities/plan
                    (multi-layer feature pairs)
```

**Update rule:** When adding a new doc class, add one row to *Quick routing* and *Document roles* here - do not duplicate content in README beyond a short pointer.
