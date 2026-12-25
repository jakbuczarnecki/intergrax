# Intergrax - System Invariants

**Status:** Canonical index (2026-06-20)  
**Audience:** Architects, reviewers, implementation agents, external auditors  
**Audit ID:** P2-ARCH-01  
**Related:** [`intergrax_runtime_architecture.md`](../../architecture/intergrax_runtime_architecture.md) · [`architecture/INTERGRAX_ARCHITECTURE_PRINCIPLES.md`](../../architecture/INTERGRAX_ARCHITECTURE_PRINCIPLES.md) · [`MATURITY_TAXONOMY.md`](MATURITY_TAXONOMY.md) · [`AGENT_AUTHOR_MINIMAL_PATH.md`](AGENT_AUTHOR_MINIMAL_PATH.md) · [`TIER3_PRODUCT_HYPOTHESIS_CONTRACT.md`](TIER3_PRODUCT_HYPOTHESIS_CONTRACT.md) · [`INTERGRAX_DEVELOPMENT_STRATEGY.md`](INTERGRAX_DEVELOPMENT_STRATEGY.md) · `INTEGRAX_HARNESS_AUDIT_MAP.md` (no longer in the tree)

---

## 1. Purpose

Intergrax spreads **non-negotiable architectural rules** across domain pairs, feature pairs, additional canonical architecture owners, ADRs, and CI gates. The runtime hub [classification register](../../architecture/intergrax_runtime_architecture.md#architecture-artifact-classification-register) is the authoritative owner topology index. This document is the **single cross-layer authority** - normative MUST / MUST NOT / SHOULD rules plus a terse `SYS-INV-*` index with CI pointers.

**This file is not a second canon.** When semantics change, update the domain architecture first, then adjust the cross-layer rule and §5 row here. Do not copy long tables from ACP / APP / ORCH into this guide.

**Distinction from architecture principles:** [`INTERGRAX_ARCHITECTURE_PRINCIPLES.md`](../../architecture/INTERGRAX_ARCHITECTURE_PRINCIPLES.md) governs capability ownership, architecture evolution, domain creation, application adoption, and proof order (`PLATFORM-INV-*`). **This guide** (`SYS-INV-*`) is the cross-layer runtime and code **MUST / MUST NOT** index. Do not duplicate `PLATFORM-INV-*` definitions here - reference the principles document.

---

## 2. How to use

| Situation | Action |
|-----------|--------|
| **Onboarding** | Read [Cross-Layer System Invariants](.#cross-layer-system-invariants) + §4 (execution stack) before opening a domain pair |
| **Code review** | Check diff against cross-layer rules and §5 index; escalate violations before merge |
| **Domain implementation** | Read your domain pair; use cross-layer rules as guardrails |
| **External audit** | Cross-layer rules + §5 + §7 (CI mapping) + §8 (rejected patterns) + [MATURITY_TAXONOMY.md](MATURITY_TAXONOMY.md) four-axis statements |
| **LLM session start** | Hub → this file (cross-layer section) → one domain pair (per-iteration rule) |

**Decision hierarchy** (when rules appear to conflict): [`INTERGRAX_DEVELOPMENT_STRATEGY.md`](INTERGRAX_DEVELOPMENT_STRATEGY.md) §Decision hierarchy - strategy → ideal architecture → domain architecture → domain plan.

---

## 3. Meta-invariant

| ID | Rule | Canon |
|----|------|-------|
| **SYS-INV-00** | **The Harness is the product; agents are replaceable.** Platform runtime outlives any single agent implementation. | Hub · [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §2 · [ADR-AGENT-001](../adr/entries/2026-06-11/ADR-AGENT-001.md) |

---

# Cross-Layer System Invariants

Normative rules that **MUST** hold across Tier-0..3, Nexus, agents, tools, context, LLM, observability, policy, and documentation. Domain-specific detail lives in architecture pairs (§6); CI mapping in §5 and §7.

## 1. Tier boundary invariants

- Tier-0 `intergrax` provides universal, domain-agnostic primitives.
- Tier-0 **MUST NOT** import from `agents` or `applications`.
- Tier-1 `intergrax/runtime` owns Nexus, AgentEngine, UAEP, policy, runtime events, orchestration execution.
- Tier-2 `agents` owns domain-specific reasoning and domain step decisions.
- Tier-3 `applications` owns deployable hosts, manifests, profiles, rosters, intake surfaces and product composition.
- Business/product logic **MUST NOT** be implemented in Tier-0 or Tier-1 unless it is truly domain-agnostic.
- Applications compose the harness; they **MUST NOT** become agents.
- Agents run inside the harness; they **MUST NOT** become private runtimes.

**Canon:** [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §5 · [`TIER3_APPLICATION_ENVIRONMENT.md`](../../architecture/TIER3_APPLICATION_ENVIRONMENT.md) §28

## 2. Nexus invariants

- Nexus orchestrates tasks, graphs, routing, retries, HITL and finalization.
- Nexus **MUST NOT** become a domain reasoning agent.
- Nexus **MUST NOT** encode business conclusions, domain rubrics or product-specific decisions.
- Nexus **MAY** select agents and execution topology through typed plans.
- Nexus **MUST** delegate domain reasoning to Tier-2 agents.
- Nexus **MUST** delegate verification to Decision Verification / validation mechanisms.
- Nexus **MUST** delegate side effects to ToolRuntime.
- All application surfaces **MUST** converge on `UnifiedTaskRunner.run_task()` and `NexusLoop.handle_task()`.

**Canon:** [`ORCHESTRATION.md`](../../architecture/ORCHESTRATION.md) §56 · [`NEXUS_EXECUTION_FLOW.md`](../../architecture/NEXUS_EXECUTION_FLOW.md)

## 3. Agent invariants

- Agent authors implement domain behavior through `Agent.run()` / `on_next_step()` / approved step APIs.
- Agents decide the next domain move inside their bounded local loop.
- Agents **MUST NOT** implement private orchestration runtimes.
- Agents **MUST NOT** create HTTP servers, schedulers, queues, global loops or private OS lifecycles.
- Agents **MUST NOT** call vendor SDKs directly.
- Agents **MUST NOT** bypass ToolRuntime, PolicyEngine, ContextCompiler, MemoryView or RuntimeEventBus.
- Agents **MUST NOT** directly write to external systems except through approved tools.
- Agents **MUST** return typed outputs suitable for validation and evaluation, not only raw text.
- **One canonical agent lifecycle** — every production agent **MUST** enter runtime through Tier-0 Agent Distribution (install → bind → trust → activate → `RuntimeRevision`); applications and scenarios **MAY** own private agent packages but **MUST NOT** fork install/activate/registry lifecycle or bypass Agent Distribution with a local `AgentRegistry` registration path.
- **`AgentRegistry` is a derived runtime projection** of the active revision — not install state, not lifecycle authority, not a substitute for Agent Distribution.

**Canon:** [`AGENT_CONTRACTS_AND_ASSEMBLY.md`](../../architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md) §21 · [`AGENT_DISTRIBUTION.md`](../../architecture/AGENT_DISTRIBUTION.md) [Core mental model](../../architecture/AGENT_DISTRIBUTION.md#core-mental-model) · [`UNIFIED_EXECUTION_RUNTIME.md`](../../architecture/UNIFIED_EXECUTION_RUNTIME.md) §42

## 4. Tool and integration invariants

- ToolRuntime is the only side-effect gateway for agent-invokable actions.
- Agent-invokable side effects **MUST** pass through ToolRuntime.
- Agents and graph nodes **MUST NOT** call tool handlers or integrations directly.
- Tools are agent-facing semantic operations.
- Integrations are backend/vendor-facing adapters and **MUST NOT** be agent-facing.
- Typed Integration discovery is explicit and provider-owned; reflective discovery and inferred provider contracts are **FORBIDDEN** - catalog is sole authority; `registry_v2` is a derived projection only. See [`INTEGRATIONS.md`](../../architecture/INTEGRATIONS.md#provider-discovery-contract-canonical--p2-003-doc).
- External intake adapters **MUST** hand tasks to Tier-3 intake / `UnifiedTaskRunner.run_task()`, not directly to agents.
- Skills are declarative composition packs, not runtime loops.
- Skills **MUST NOT** contain execution control flow.
- Tool access **MUST** be resolved from AgentContract, SkillResolver, ToolProfile and RuntimePolicyBundle.
- Production applications **MUST NOT** enable all tools by default.

**Canon:** [`TOOLS.md`](../../architecture/TOOLS.md) · [`INTEGRATIONS.md`](../../architecture/INTEGRATIONS.md) · [`SKILLS.md`](../../architecture/SKILLS.md)

## 5. Context, memory and RAG invariants

- Memory is persisted state.
- Context is what the model sees in a specific step.
- Knowledge/RAG is document or corpus retrieval.
- Trace is immutable audit evidence.
- These concepts **MUST NOT** be conflated.
- ContextCompiler / ContextEngine is the **canonical production path** for LLM-facing context.
- Any alternative production context path **MUST** be explicitly approved and documented ([`CONTEXT_ENGINEERING.md`](../../architecture/CONTEXT_ENGINEERING.md) §12 Context Path Unification).
- Lab/test shortcuts **MUST NOT** be promoted to production by accident.
- Agents **MUST NOT** hand-assemble production prompts from unbounded history.
- Agents **MUST NOT** query vector stores directly.
- RAG retrieval **MUST** go through the approved RAG service / catalog tools.
- Knowledge indexes, long-term memory indexes and episodic/session indexes **MUST** remain logically separated.
- Vector indexes are retrieval indexes, not primary stores.

**Canon:** [`CONTEXT_ENGINEERING.md`](../../architecture/CONTEXT_ENGINEERING.md) · [`MEMORY.md`](../../architecture/MEMORY.md) · [`RAG.md`](../../architecture/RAG.md)

## 6. LLM invariants

- LLM calls **MUST** go through LLMAdapter / approved routing abstractions.
- Agents **MUST NOT** import provider SDKs directly.
- LLM responses **MUST** use typed envelopes, not bare strings.
- Structured outputs **MUST** be validated before being consumed by executors.
- Planner, verifier and producer profiles **SHOULD** be separable when risk or policy requires judge separation.

**Canon:** [`LLM_ADAPTERS.md`](../../architecture/LLM_ADAPTERS.md) · [`REASONING_AND_COGNITION.md`](../../architecture/REASONING_AND_COGNITION.md)

## 7. Observability invariants

- `RuntimeEvent` is the canonical runtime event/audit envelope for meaningful execution transitions.
- Logs, metrics, diagnostic traces and external sinks **MUST NOT** become competing sources of execution truth.
- New runtime components **SHOULD** emit through RuntimeEventBus / approved observability spine.
- New components **MUST** preserve correlation identifiers where available.
- Agents **MUST NOT** create private trace stores or private logging pipelines.
- Every meaningful execution transition **MUST** be traceable.
- Event payloads **MUST NOT** contain secrets; redaction **MUST** happen before persistence or external export where required.
- Domain-specific events **SHOULD** use namespaced `event_kind` / payload schemas instead of expanding platform lifecycle enums unnecessarily.

**Canon:** [`OBSERVABILITY.md`](../../architecture/OBSERVABILITY.md) - [Observability Event Spine](../../architecture/OBSERVABILITY.md#observability-event-spine) · [`UNIFIED_EXECUTION_RUNTIME.md`](../../architecture/UNIFIED_EXECUTION_RUNTIME.md) §42

## 8. Reliability, policy and HITL invariants

- Agents emit intent; runtime and policy execute retries, escalation, HITL and failure handling.
- Agents **MUST NOT** implement unbounded retry loops against tools, LLMs or integrations.
- Human approval is managed by Nexus / HITL mechanisms, not ad-hoc agent messages.
- High-risk side effects require policy approval and trace evidence.
- LLM-as-judge alone **MUST NOT** authorize irreversible high-risk side effects.
- Semantic verification **MUST NOT** override deterministic validation failure.
- Verification results must be traceable through the runtime observability spine.
- Human approval boundaries are owned by Nexus / HITL runtime, not ad-hoc agent flows.
- Idempotency **MUST** be used for side-effectful tools where applicable.
- Retry/failure/HITL decisions must be reconstructable through runtime events and attempt metadata.
- Agents may request recovery intent, but runtime owns retry policy and stop conditions.
- Every retry must have an identifiable retry layer (R0–R4).
- Terminal outcomes should expose explicit stop reasons.

**Canon:** [`RELIABILITY_FAILURE_AND_HITL.md`](../../architecture/RELIABILITY_FAILURE_AND_HITL.md#attempt-ledger) · [`DECISION_VERIFICATION.md`](../../architecture/DECISION_VERIFICATION.md)

## 9. Adaptive and scaling invariants

- Adaptive Harness Intelligence may observe, propose and evaluate changes.
- AHI must not silently mutate production prompts, routing, policies, profiles, retrievers, critic thresholds, tools or HITL boundaries.
- Production auto-apply is disabled by default unless explicitly enabled by governance.
- AHI recommendations must be traceable and evidence-backed.
- Elastic Capacity Plane scales infrastructure capacity only - ECP manages capacity, not graph topology or domain strategy.
- ECP **MUST NOT** decide agent topology or domain execution strategy.
- ECP **MUST NOT** change agent routing, HITL, tool permissions or product workflows.
- Production scaling mutations require explicit configuration/governance and traceable evidence.
- ECP **MUST NOT** be described as production autoscaler without maturity/evidence statement.

**Canon:** [`ADAPTIVE_HARNESS_INTELLIGENCE.md`](../../architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md#governance-boundary) · [`ELASTIC_CAPACITY_AND_SCALING.md`](../../architecture/ELASTIC_CAPACITY_AND_SCALING.md#production-boundary)

## 10. CodeCraft invariants

- CodeCraft **MUST NOT** become a second runtime or unrestricted code execution channel.
- Generated helper code is **ephemeral by default**.
- Production CodeCraft execution requires approved sandbox, policy, observability and validation.
- Generated code **MUST NOT** be promoted into durable tools without explicit review, tests and governance approval.
- CodeCraft **MUST NOT** bypass ToolRuntime, PolicyEngine, CVL or RuntimeEventBus.

**Canon:** [`CODE_CRAFT.md`](../../architecture/CODE_CRAFT.md#codecraft-safety-boundary)

## 11. Modality invariants

- Modality support is plane-specific and **MUST NOT** be treated as one maturity claim.
- Plane A generative multimodal LLM calls **MUST** go through LLMAdapter / model profiles.
- Plane B media/document ingest **MUST** preserve provenance and use approved ingest / RAG / indexing paths.
- Plane C dedicated CV / ML / inference **MUST** run through approved tools, services, integrations and deployment profiles.
- Media-derived context **MUST NOT** bypass ContextCompiler, Memory policy, RAG provenance or ToolRuntime where applicable.
- Heavy local inference models **MUST NOT** be used in production without explicit deployment/resource profile and maturity/evidence statement.
- Modality production readiness **MUST** be stated per plane using MATURITY_TAXONOMY.

**Canon:** [`MODALITY.md`](../../architecture/MODALITY.md#modality-production-boundary) · [`MATURITY_TAXONOMY.md`](MATURITY_TAXONOMY.md)

## 12. Documentation authority invariants

- `docs/project/architecture/intergrax_runtime_architecture.md` is the hub, not the detailed owner of every subsystem.
- Architecture documents define subsystem boundaries and contracts.
- Guides define operational authoring/workflow rules.
- [`AGENTS.md`](../../../../AGENTS.md) defines repo-wide coding agent behavior.
- Each `docs/project/architecture/*.md` file is the source of truth for its own subsystem.
- Each architecture document **SHOULD** have a corresponding implementation plan in `docs/project/maintainers/plans/*.md`.
- When documents conflict, the more specific domain architecture owns subsystem-specific rules.
- Any cross-layer rule **MUST** be reflected or referenced from this file (`SYSTEM_INVARIANTS.md`).
- Experimentation/DX architecture **MUST NOT** redefine cross-layer invariants or subsystem ownership rules - see [`EXPERIMENTATION_AND_DEVELOPER_EXPERIENCE.md`](../../architecture/EXPERIMENTATION_AND_DEVELOPER_EXPERIENCE.md#architecture-vs-implementation-rules-boundary).

**Canon:** [`INTERGRAX_DEVELOPMENT_STRATEGY.md`](INTERGRAX_DEVELOPMENT_STRATEGY.md) · hub [`intergrax_runtime_architecture.md`](../../architecture/intergrax_runtime_architecture.md)

---


## 13. Cross-layer concern index (2026-08-18)

Compact index of durable cross-layer concerns added or reinforced by Protocol v2 campaign findings. **Domain documents remain semantic owners** - do not copy audit findings verbatim here.

| Concern | Cross-layer rule (summary) | Canon |
|---------|---------------------------|-------|
| **Production qualification closure** | Tier-3/composition layer evaluates whether all mandatory components are simultaneously qualified for one target environment - domains own domain qualification only | [TIER3_APPLICATION_ENVIRONMENT.md](../../architecture/TIER3_APPLICATION_ENVIRONMENT.md#protocol-v2-cross-layer-composition-qualification-target-invariants-2026-08-18) |
| **Control-plane mutation governance** | State-changing control-plane mutations require a shared authority context (principal, scope, resource/revision, risk, approval evidence, mutation identity) - domain executors remain specialized | [GOVERNED_EXECUTION.md](../../architecture/GOVERNED_EXECUTION.md#protocol-v2-control-plane-mutation-target-invariants-2026-08-18) |
| **Persistence topology / concurrency** | STRICT/multi-host composition must declare required persistence capability per mechanism; domain ports own CAS/lease/transaction semantics | [PLATFORM_FOUNDATION.md](../../architecture/PLATFORM_FOUNDATION.md#protocol-v2-persistence-topology-target-invariants-2026-08-18) |
| **Proof / evidence provenance** | Structured proof outcomes are authoritative via platform receipt/store contracts - reviewer markdown is not source of truth | [PROOF_RECEIPTS.md](../../architecture/PROOF_RECEIPTS.md) |
| **Security fail-closed authority** | One authentication authority; security toggles and critical actions fail closed when enforcement is required but unproven | [SECURITY_BOUNDARIES](../../../audit_results/2026-08-18/SECURITY_BOUNDARIES.md) target invariants · [TIER3_APPLICATION_ENVIRONMENT.md](../../architecture/TIER3_APPLICATION_ENVIRONMENT.md) |
| **Hosting lifecycle / evidence ownership** | Application Hosting owns lifecycle; canonical observability export owns execution evidence - not ad-hoc host logs | [APPLICATION_HOSTING.md](../../architecture/APPLICATION_HOSTING.md) |
| **Plugin qualification / admission** | Plugin admission and activation mutate active state under governed qualification - not generic runtime bypass | [PLATFORM_PLUGINS.md](../../architecture/PLATFORM_PLUGINS.md) · [PLATFORM_EXTENSIBILITY](../../../audit_results/2026-08-18/PLATFORM_EXTENSIBILITY.md) |
| **Execution-context convergence** | Supported surfaces share one configured runner; routing/control identity derives from Task/Run - not surface-local defaults | [NEXUS_EXECUTION_FLOW.md](../../architecture/NEXUS_EXECUTION_FLOW.md) · [TIER3_APPLICATION_ENVIRONMENT.md](../../architecture/TIER3_APPLICATION_ENVIRONMENT.md) |
| **Maturity requalification** | Accepted findings affecting production/evidence safety require explicit maturity impact decision - severity alone does not auto-downgrade | [MATURITY_TAXONOMY.md](MATURITY_TAXONOMY.md#finding-and-evidence-driven-maturity-impact-2026-08-18) |

Remediation: **CLA-CANON-TOPOLOGY-INTEGRITY** - **ACCEPTED / PLANNED** only.


## 4. Execution stack (L1–L4)

Responsibility split - **who decides vs who executes vs who orchestrates**:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ L4  Application + NexusLoop.handle_task()                               │
│     Environment: profiles, AgentBinding, RequestIdentity, org envelope  │
│     Orchestration: Task graph, capability routing, HITL, Plane A log      │
│     DOES NOT: plan inside one agent's cognitive loop                      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ graph node → one Agent.run() per role
┌───────────────────────────────▼─────────────────────────────────────────┐
│ L3  Agent.run() - session decision loop (many steps, one user-facing run) │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ each iteration
┌───────────────────────────────▼─────────────────────────────────────────┐
│ L2  IntergraxAgent.on_next_step() - author domain hook                    │
│     READ typed state · UPDATE state_delta · DECIDE StepOutcome            │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ StepOutcome
┌───────────────────────────────▼─────────────────────────────────────────┐
│ L1  HarnessKernel.execute_step() - deterministic harness primitive        │
│     policy · gateways · trace · budgets · state merge · checkpoint hook   │
│     DOES NOT: domain replan · choose next graph agent                     │
└─────────────────────────────────────────────────────────────────────────┘
```

**Three cognition planes** (do not collapse):

| Plane | Owner | Question | Canon |
|-------|-------|----------|-------|
| **1 - Nexus task** | Tier-1 | Which agents, in what order? | [`ORCHESTRATION.md`](../../architecture/ORCHESTRATION.md) §56 · [`REASONING_AND_COGNITION.md`](../../architecture/REASONING_AND_COGNITION.md) §5 |
| **2 - UAEP step** | Tier-1 + Tier-2 | What does this agent do in one graph node? | [`AGENT_CONTRACTS_AND_ASSEMBLY.md`](../../architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md) §32 · [`UNIFIED_EXECUTION_RUNTIME.md`](../../architecture/UNIFIED_EXECUTION_RUNTIME.md) §42 |
| **3 - Tool loop** | Tier-1 | Which tools does the LLM invoke this iteration? | [`TOOLS.md`](../../architecture/TOOLS.md) · [ADR-TOOL-002](../adr/entries/2026-06-11/ADR-TOOL-002.md) |

---

## 5. System invariants (`SYS-INV-*` index)

Cross-layer normative rules above; this table maps **IDs · CI gates · domain canon** for reviews and audits.

Format: **ID · Layer · Rule · Canon · CI (if enforced)**

### 5.1 Tier boundaries and imports

| ID | Layer | Rule | Canon | CI |
|----|-------|------|-------|-----|
| **SYS-INV-01** | Tier-0 | `intergrax` **never** imports `agents` or `applications`. | [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §5.1 · §5.3 | `check_intergrax_no_applications_imports.py` |
| **SYS-INV-02** | Tier-2 | `agents` **never** imports `applications`. | [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §5.3 | `check_agents_no_tier3_imports.py` |
| **SYS-INV-03** | Tier-0 | Platform catalogs **never** orchestrate, route agents, or host HTTP product surfaces. | [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §5.1.2 | review |
| **SYS-INV-04** | Tier-1 | Nexus **never** implements agent business workflows or domain prompts. | [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §5.2 | review |
| **SYS-INV-05** | Tier-2 | Agents **never** own global orchestration, HTTP host wiring, or `AgentRegistry` lifecycle. | ACP §21.2 **ACP-INV-01** · §21.3 Rejected | `check_acp_ci_conformance_matrix.py` |
| **SYS-INV-06** | Tier-3 | Applications **compose** profiles and surfaces - **never** implement `on_next_step` cognition. | APP §28.1 **APP-INV-03** · §28.2 Rejected | `check_agent_registry_bypass.py` |
| **SYS-INV-36** | Tier-0/3 | **One canonical agent lifecycle** — all production agents enter runtime via Agent Distribution; private agents allowed, private lifecycle **not**; `AgentRegistry` is derived projection only. | [`AGENT_DISTRIBUTION.md`](../../architecture/AGENT_DISTRIBUTION.md) [Core mental model](../../architecture/AGENT_DISTRIBUTION.md#core-mental-model) | review |

### 5.2 Execution path (one pipeline)

| ID | Layer | Rule | Canon | CI |
|----|-------|------|-------|-----|
| **SYS-INV-07** | All | Every unit of work → **`Task` → `UnifiedTaskRunner` → `NexusLoop.handle_task()`** - no surface-specific Nexus forks. | ORCH §56.2 · APP **APP-INV-02** | `check_product_intake_parity.py` |
| **SYS-INV-08** | Entry | Application entry: **`run_task()`** / HTTP `/run`. Agent entry: **`Agent.run()`**. Never swap or use `NexusLoop` as agent session API. | ACP **ACP-INV-09** · APP **APP-INV-09** | `check_agent_acp_close_ci.py` |
| **SYS-INV-09** | Tier-2 | Agents **never call agents** - collaboration only via `ExecutionGraph` + `SharedTaskContext`. | ORCH §56.2.2 · UAEP §42 | review |
| **SYS-INV-10** | Tier-0/1 | **One canonical path** per universal concern (tools, RAG, LLM, memory, trace) - no parallel Tier-0 mechanisms. | [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §5.4 | `check_architecture_debt_burn_down.py` |

### 5.3 Responsibility split (L1–L4)

| ID | Layer | Rule | Canon | CI |
|----|-------|------|-------|-----|
| **SYS-INV-11** | Tier-1 | **Nexus orchestrates** tasks and graphs - **never cognates** (never replaces `on_next_step`). | Hub · ACP **ACP-INV-11** · [ADR-AGENT-001](../adr/entries/2026-06-11/ADR-AGENT-001.md) | review |
| **SYS-INV-12** | Tier-1 | **`HarnessKernel.execute_step`** runs one harness cycle - **never replans** domain reasoning or selects the next graph agent. | ACP §38 · **ACP-INV-11** | unit tests (`HarnessKernel`) |
| **SYS-INV-13** | Tier-1 | **`AgentRuntime.advance_step`** is glue only - policy, trace, budget, and state merge live in the kernel. | ACP §32.1 · §38.3 | review |
| **SYS-INV-14** | Tier-3 | Application **hooks are boundaries**, not step loops - no `on_next_orchestration_step()`. | APP §28.2 Rejected · **APP-INV-07** | review |
| **SYS-INV-15** | Tier-2 | Authors **never override** `run()`, `advance_step`, or `execute_step` in production agents. | ACP §29.4 · §32.0 | `check_agent_acp_close_ci.py` |

### 5.4 Platform gateways (single door)

| ID | Layer | Rule | Canon | CI |
|----|-------|------|-------|-----|
| **SYS-INV-16** | Tier-2 | Tools **never bypass** `ToolRuntime` / `RuntimeToolInvoker` / `tool_gateway`. | ACP **ACP-INV-04** · [`TOOLS.md`](../../architecture/TOOLS.md) §42.12 | `check_agent_registry_bypass.py` · `check_tool_invocation_patterns.py` |
| **SYS-INV-17** | Tier-2 | Integrations **never** via vendor SDK in agent code - catalog + Tier-3 wiring only. | [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §5.2 · [`INTEGRATIONS.md`](../../architecture/INTEGRATIONS.md) | `check_agents_vendor_imports.py` · `check_integration_vendor_imports.py` |
| **SYS-INV-37** | Tier-0 | Typed Integration discovery is explicit and provider-owned; reflective discovery, inferred contracts, and central vendor maps are **FORBIDDEN**; catalog is sole authority. | [`INTEGRATIONS.md`](../../architecture/INTEGRATIONS.md#provider-discovery-contract-canonical--p2-003-doc) | `test_p2_003_explicit_contract_specs.py` · `test_contract_registry_v2.py` |
| **SYS-INV-18** | Tier-2 | RAG **never** via direct `vectorstore.query` in agents - `ToolRuntime` / retrieval tools. | [`RAG.md`](../../architecture/RAG.md) §Design | `check_agent_registry_bypass.py` |
| **SYS-INV-19** | Tier-2 | Memory **never** via direct adapter writes - `memory_view` + resolved namespace only. | ACP §30.9 · [`MEMORY.md`](../../architecture/MEMORY.md) | review |
| **SYS-INV-20** | Tier-2 | LLM **never** via raw provider SDK - injected `LLMAdapter` or `StepLLMRouter` port. | [`LLM_ADAPTERS.md`](../../architecture/LLM_ADAPTERS.md) §Design | `check_agents_llm_adapter_response.py` |
| **SYS-INV-21** | Tier-2 | Skills **never** replace `ToolRuntime` or appear as fake `ToolContract` entries. | [`SKILLS.md`](../../architecture/SKILLS.md) · PLATFORM §7.1.8 | review |

### 5.5 Cognition planes and graphs

| ID | Layer | Rule | Canon | CI |
|----|-------|------|-------|-----|
| **SYS-INV-22** | Tier-1 | **Three cognition planes stay separate** - Nexus must not micromanage tool loops; agents must not rewrite global topology without delegation contracts. | RCL §5 · ACP **ACP-INV-07** | `check_reasoning_gates.py` |
| **SYS-INV-23** | Tier-1 | **`GraphExecutor` never** implements tool-level ReAct loops - tool iterations belong inside agent steps. | [`TOOLS.md`](../../architecture/TOOLS.md) · [ADR-TOOL-002](../adr/entries/2026-06-11/ADR-TOOL-002.md) | `check_agent_acp_ap02_tool_loop_boundary.py` |
| **SYS-INV-24** | Tier-1 | Capability routing resolves **`required_capability` → `capabilities[]`** - not Python class name or module path. | ACP §15 · §37.6 | `check_capability_routing.py` |

### 5.6 Governance, typing, and side effects

| ID | Layer | Rule | Canon | CI |
|----|-------|------|-------|-----|
| **SYS-INV-25** | Tier-3 | Organizational policy is **Tier-3 data** - agents consume merged context; harness enforces at hooks. | ACP **ACP-INV-12** · APP **APP-INV-08** · TIER3 §39 | review |
| **SYS-INV-26** | Tier-2 | Control flow via **`StepOutcome` factories** - never `sleep()` for HITL, never direct Slack/webhooks. | ACP **ACP-INV-05** · UAEP §42.10 | `check_agent_typed_state.py` |
| **SYS-INV-27** | Tier-2 | Author-facing APIs are **typed Pydantic only** - no untyped `dict` control flags in domain code. | ACP §32.0 | `check_agent_typed_state.py` |
| **SYS-INV-28** | Tier-2 | Side effects and diagnostics go **through the runtime bus** - agents do not publish to external queues directly. | UAEP §42.1 · §42.24 | review |
| **SYS-INV-29** | Tier-3 | **`ApplicationEnvironmentProfile`** is the composition root - no ad-hoc `getattr` wiring in hosts. | APP **APP-INV-06** · **APP-INV-10** | `check_harness_no_getattr.py` |
| **SYS-INV-30** | Tier-1 | **`AdaptationEngine.propose()` never** runs inside `NexusLoop` hot path. | [`ADAPTIVE_HARNESS_INTELLIGENCE.md`](../../architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md) | review |
| **SYS-INV-31** | Tier-1 | CodeCraft **never** becomes a second runtime or unrestricted code execution channel. | [`CODE_CRAFT.md`](../../architecture/CODE_CRAFT.md#codecraft-safety-boundary) | review |
| **SYS-INV-32** | Tier-1 | Generated helper code is **ephemeral by default** - no silent durable catalog expansion. | [`CODE_CRAFT.md`](../../architecture/CODE_CRAFT.md#promotion-boundary) | review |
| **SYS-INV-33** | Tier-1 | Production CodeCraft requires approved sandbox, policy, observability and validation. | [`CODE_CRAFT.md`](../../architecture/CODE_CRAFT.md#execution-modes) | review |
| **SYS-INV-34** | Tier-1 | CodeCraft promotion to durable tools requires review, tests and governance approval. | [`CODE_CRAFT.md`](../../architecture/CODE_CRAFT.md#promotion-boundary) · [`TOOLS.md`](../../architecture/TOOLS.md) | review |
| **SYS-INV-35** | Tier-1 | CodeCraft **never** bypasses ToolRuntime, PolicyEngine, CVL or RuntimeEventBus. | [`CODE_CRAFT.md`](../../architecture/CODE_CRAFT.md#disallowed-codecraft-actions) | review |

### 5.7 Dated notes (EQO-A remediation, 2026-11-16)

Additive notes recorded from Operator decisions of the EQO-A remediation planning. The invariant rows above are unchanged. Statements about the target state describe what the Operator decided; the code and gate changes are not part of this documentation change and are implemented by the code wave.

- **SYS-INV-01 (decision DP-13).** The Operator kept the canon: lower layers MUST NOT import `intergrax.applications`, with no grandfather exceptions ([`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md), dated note under "CI guards"). There is no allowlist for the twelve `intergrax/runtime` modules that import `intergrax.applications` at `origin/development` `2ab57e36d`; they were to be fixed by inversion. At `f717a5ad7` no module under `intergrax/runtime` has an import statement for `intergrax.applications`.
- **SYS-INV-10, LLM concern (decision DP-16).** The Tier-1 resolver in `intergrax/runtime/wiring/llm_resolver.py` is the canonical host LLM resolver and the Tier-3 resolver delegates to it; see [`LLM_ADAPTERS.md`](../../architecture/LLM_ADAPTERS.md) (Provider selection). At `f717a5ad7` the Tier-3 `resolve_llm_adapter` delegates to the Tier-1 resolver.
- **SYS-INV-06 and the section 7 map entry for `check_agent_registry_bypass.py` - scope of earlier claims (relabel; no re-certification).** Finding `EQOA-A3-016` (evidence level E3) in the [Campaign A findings register](../../maintainers/qualification/enterprise_quality_oversight/campaign_a/FINDINGS_REGISTER.md) records that the gate's own pattern, applied to git output, matches 9 non-test `agents/*` files at the SHAs of the CTRL-X, GOV-X2 and HARNESS-FINAL certifications (10 at the audit baseline `258bbf6ab`), and that the CTRL-X matrix rows CX-08 (Tools) and CX-10 (Agent Registry) show `Bypass` = 0 in [`CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md`](../../maintainers/qualification/CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md) (section 11) while the records do not reference this gate. Read those claims as **not covering this gate**. This note relabels the scope of historical claims only: it neither re-certifies nor withdraws CTRL-X, GOV-X2 or HARNESS-FINAL, and it states no verdict on the gate's current result. Whether CI ran the gate at those SHAs was not determinable in the audit.

---

## 6. Related invariant registers (domain detail)

Use these for **full tables**, rationale, and rejected-architecture history. §5 above is the cross-domain subset.

| Register | Location | Count |
|----------|----------|-------|
| **ACP design invariants** | [`AGENT_CONTRACTS_AND_ASSEMBLY.md`](../../architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md) §21.2 | ACP-INV-01 … 13 |
| **APP design invariants** | [`TIER3_APPLICATION_ENVIRONMENT.md`](../../architecture/TIER3_APPLICATION_ENVIRONMENT.md) §28.1 | APP-INV-01 … 10 |
| **Orchestration platform invariants** | [`ORCHESTRATION.md`](../../architecture/ORCHESTRATION.md) §56.2 | 7 numbered rules |
| **Hub strategic summaries** | [`intergrax_runtime_architecture.md`](../../architecture/intergrax_runtime_architecture.md) Agent + Application sections | ADR-AGENT-001..003 · APP-CON §28.1 |
| **Tier import matrix** | [`PLATFORM_FOUNDATION.md`](../../architecture/PLATFORM_FOUNDATION.md) §5.3 | FAUDIT-TIER |
| **Governance naming** | [`GOVERNANCE_CONSISTENCY_AUDIT.md`](../../../audit_results/legacy/GOVERNANCE_CONSISTENCY_AUDIT.md) | overlap risks |

**ID mapping:** `SYS-INV-*` rows **summarize** domain IDs (e.g. SYS-INV-11 ↔ ACP-INV-11). Prefer domain IDs in plan rows and ADRs; use `SYS-INV-*` in reviews and audit checklists.

---

## 7. CI enforcement map (selected)

Not every invariant has a dedicated gate - some are architectural review obligations. Primary scripts:

| Concern | Script |
|---------|--------|
| Tier-0 → applications import | `scripts/maintenance/check_intergrax_no_applications_imports.py` |
| Tier-2 → applications import | `scripts/maintenance/check_agents_no_tier3_imports.py` |
| Agent direct integration/tool bypass | `scripts/maintenance/check_agent_registry_bypass.py` |
| Vendor SDK in Tier-2 | `scripts/maintenance/check_agents_vendor_imports.py` |
| Capability routing | `scripts/maintenance/check_capability_routing.py` |
| Typed step outcomes / state | `scripts/maintenance/check_agent_typed_state.py` |
| ACP conformance matrix | `scripts/gates/check_acp_ci_conformance_matrix.py` |
| Tool loop vs graph boundary | `scripts/maintenance/check_agent_acp_ap02_tool_loop_boundary.py` |
| Profile wiring without getattr | `scripts/maintenance/check_harness_no_getattr.py` |
| LLM adapter response typing | `scripts/maintenance/check_agents_llm_adapter_response.py` |
| Reasoning plane gates | `scripts/maintenance/check_reasoning_gates.py` |

**Regression bundle** (after harness changes): see [`AGENT_INSTRUCTIONS.md`](AGENT_INSTRUCTIONS.md) Verification section.

---

## 8. Rejected patterns (quick anti-regression)

Do not reintroduce - full rationale in domain §21.3 / §28.2:

```text
REJECTED: NexusLoop responsibilities inside IntergraxAgent base class
REJECTED: Agent owns PolicyEngine, GraphExecutor, or AgentRegistry
REJECTED: Application.on_next_orchestration_step() mirroring IntergraxAgent.on_next_step
REJECTED: Tier-3 multi-agent pipelines in factory.py while-loops
REJECTED: Private while-True agent loops without UAEP step boundaries
REJECTED: nexus.run() / NexusLoop as agent plan brain
REJECTED: CapabilityRegistry as parallel catalog (use AgentRegistry + CapabilityGraph)
REJECTED: Application/scenario-local AgentRegistry install/activate bypass (use Agent Distribution lifecycle)
REJECTED: Second execution engine or 23rd domain pair for "application contracts"
REJECTED: Monolithic implementation plan files under plan/phases/
```

---

## 9. Maintenance

| Event | Action |
|-------|--------|
| New cross-layer rule | Add or update [Cross-Layer System Invariants](.#cross-layer-system-invariants) subsection; add §5 row if CI-mapped |
| New domain invariant (ACP-INV-*, APP-INV-*) | Add or update §5 row; link domain section - do not duplicate prose |
| New CI gate for an existing rule | Update §7 and the row's CI column |
| Semantic change | Domain architecture + ADR first; then this index |
| External audit (P2-ARCH-*) | Point auditors here; drill into §6 registers for evidence |

**Plan row:** [`PLATFORM_FOUNDATION.md`](../../maintainers/plans/PLATFORM_FOUNDATION.md) **P2-ARCH-01** (Done).

**ADR:** no ADR needed - index-only guide; canon unchanged.

---

## 10. Reading order

1. This file - [Cross-Layer System Invariants](.#cross-layer-system-invariants) + §4 execution stack
2. [`MATURITY_TAXONOMY.md`](MATURITY_TAXONOMY.md) - four-axis maturity vocabulary  
3. Hub [`intergrax_runtime_architecture.md`](../../architecture/intergrax_runtime_architecture.md)
4. **One** domain pair for your task ([`AGENTS.md`](../../../../AGENTS.md) task routing)
5. Author guides when building: [`AGENT_AUTHOR_MINIMAL_PATH.md`](AGENT_AUTHOR_MINIMAL_PATH.md) · [`TIER3_PRODUCT_HYPOTHESIS_CONTRACT.md`](TIER3_PRODUCT_HYPOTHESIS_CONTRACT.md) · [`AGENT_CREATION_GUIDE.md`](AGENT_CREATION_GUIDE.md) · [`APPLICATION_CREATION_GUIDE.md`](APPLICATION_CREATION_GUIDE.md)
6. Deep layer closeout (full domain): [`LAYER_COMPLETION_MODE.md`](LAYER_COMPLETION_MODE.md)

## 7.1 Runtime Invariant Service (RI-01) mapping

Documented `SYS-INV-*` rows remain the semantic authority. RI-01 adds a **typed evaluation runner** (intergrax/contracts/runtime_invariants.py, `intergrax/runtime/invariants/`) that executes **domain-owned rule packs** without redefining catalog IDs.

| RI domain pack | Example rule IDs | `SYS-INV-*` relationship |
| --- | --- | --- |
| Execution | `EE-INV-001` … `EE-INV-003` | Representative runtime probes aligned with execution identity / lifecycle canon (see execution architecture + UE gates) |
| Delegated provider | `DELEGATION-INV-001` … `DELEGATION-INV-004` | P2.1 read-only probes; does not replace delegated qualification suites |
| Governance | `GOV-INV-001` | Inner four-ID binding semantics consistent with GR-3 contracts |

New runtime rules MUST use globally unambiguous IDs (domain prefix). Do not duplicate a `SYS-INV-*` identifier for a different meaning.

Qualification: `docs/project/maintainers/qualification/RUNTIME_INVARIANT_SERVICE_RI01_QUALIFICATION.md`.

