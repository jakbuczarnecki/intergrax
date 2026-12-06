# Intergrax

<p align="center">
  <img src="docs/project/assets/public/readme/intergrax-banner-light.svg#gh-light-mode-only" alt="Intergrax logo and wordmark" width="320">
  <img src="docs/project/assets/public/readme/intergrax-banner-dark.svg#gh-dark-mode-only" alt="Intergrax logo and wordmark" width="320">
</p>

Intergrax is an operating layer for governed AI - a reusable layer beneath
specialized AI systems where enforceable policies, authority, and evidence
determine whether an answer or action is allowed to
proceed - instead of leaving that decision entirely to the model. Your application
owns meaning; Intergrax enforces those boundaries at execution boundaries you
configure. This is a design goal, not an absolute reliability guarantee.

Its long-term mission is the **[Autonomous Organization](#north-star-autonomous-organization)**:
a governed system that receives a mission, goals, constraints, resources, and a
constitution - not a predefined org chart - and can organize capabilities,
responsibilities, and execution around them while preserving commitments,
governance, and auditability. This is a **North Star**, not a shipped product.

Intergrax advances toward it **Scenario Proof-first**: hard, real enterprise
problems are turned into executable Scenario Proofs; the platform gaps those
scenarios expose become reusable, contract-first platform mechanisms; the
mechanisms are qualified; and the scenario resumes on the improved platform.

[![Proprietary — all rights reserved](https://img.shields.io/badge/proprietary-all%20rights%20reserved-6c5ce7.svg)](LICENSE)
[![Active R&D](https://img.shields.io/badge/active-R%26D-0969da.svg)](#license-and-collaboration)
[![Documented proof paths](https://img.shields.io/badge/documented-proof%20paths-2ea44e.svg)](docs/project/proofs/PROOFS.md)

> **PROPRIETARY SOFTWARE — ALL RIGHTS RESERVED — NO GENERAL LICENSE GRANTED**
>
> Intergrax is proprietary software. Public access to this repository does not grant a license to run, modify, develop software based on the protected Intergrax code, use it commercially, redistribute it, host it, sublicense it, or resell it. Separate explicit written permission from the Licensor is required, except for rights under the GitHub Terms of Service, rights effectively granted under an earlier license for a copy obtained under that earlier text, or rights that applicable law does not allow to be restricted. See [LICENSE](LICENSE).

**[Explore Scenario Proofs](docs/project/proofs/PROOF_LIBRARY.md)** · **[North Star: Autonomous Organization](#north-star-autonomous-organization)** · **[Explore the Platform](#explore-the-intergrax-platform)** · **[Why Intergrax](docs/project/overview/WHY_INTERGRAX.md)**

> Intergrax is not trying to win by having more agent-framework features. Agent frameworks help build agent behavior and workflows; managed platforms help deploy and operate agentic workloads. Intergrax targets the **shared operating boundaries** across specialized AI products - policy, authority, evidence, execution, recovery, and canonical history - so they do not have to be rebuilt independently around every application.
>
> The hypothesis is that each next governed AI system can reuse more of this operating model. That acceleration is **not yet established** and remains a validation goal.

**Current reality:** Intergrax is under **active R&D**. The governed execution
core and several platform mechanisms are implemented, with **bounded** accepted
evidence ([PROOFS](docs/project/proofs/PROOFS.md)). Development is driven by
Scenario Proofs; **no Scenario Proof has been independently accepted or published
yet** - current scenario status is shown [below](#real-problems-executable-evidence).
The Local Knowledge Workspace (LKW) reference application and its bounded proofs
remain available as [historical reference evidence](#local-knowledge-workspace-lkw);
LKW is not the project's strategic product direction. Real-user validation and
commercial validation are **not established**.

---

<a id="start-here"></a>
## Choose your path

| If you are… | Start here | What this gives you |
| --- | --- | --- |
| Scenario explorer | [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) | Explore difficult real-world problems and executable Scenario Proofs |
| Strategic evaluator | [Autonomous Organization](docs/project/overview/AUTONOMOUS_ORGANIZATION.md) · [Why Intergrax](docs/project/overview/WHY_INTERGRAX.md) | Understand the long-term mission, the platform thesis, and open validation gates |
| Architect / Principal Engineer | [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md) | Understand responsibilities, boundaries, and system design |
| Technical Reviewer | [PROOFS](docs/project/proofs/PROOFS.md) | Audit evidence and public claims - what is implemented / boundedly proven |
| AI Engineer / Builder | [Builder Quick Start](docs/project/builders/BUILDER_QUICKSTART.md) | Build a runnable agent + application stack (written permission required to run) |
| CTO / Engineering Leader | [Use Cases](docs/project/overview/USE_CASES.md) | Decide whether Intergrax fits a concrete workflow |
| Design Partner / Integrator | [Partners](docs/project/community/PARTNERS.md) | Discuss one workflow or bring a hard problem. Evaluation and pilots require separate written permission |

Looking for configuration, evaluation guidance, roadmap, collaboration,
permissions, capability-specific material, or deeper technical documentation?
Explore the [Public Documentation Map](docs/project/community/PUBLIC_DOCUMENTATION_MAP.md).

Questions? See the [FAQ](docs/project/overview/FAQ.md).

---

<a id="scenario-proof-first-development"></a>
## Scenario Proof-first development

Intergrax is not developed by adding features to a list. It is developed by
attempting **hard, real enterprise problems** and letting them show what a
governed AI platform is still missing.

> **Scenario selection precedes mechanism selection.** A missing platform
> capability does not invalidate a strong scenario: if the capability is reusable
> and architecturally justified, it is built in Intergrax first, and then the
> Scenario Proof resumes. The scenario is never weakened to fit today's platform.
> ([Platform Proof Authoring Guide](platform_proofs/PLATFORM_PROOF_AUTHORING_GUIDE.md))

```text
Real enterprise problem
→ Scenario Proof           (frozen problem identity, adversarial design, bounded claim)
→ Discovered platform gap  (scenario implementation stops at that boundary)
→ Reusable platform mechanism (correct owner, contract-first, never a scenario-local clone)
→ Qualification            (the mechanism is verified on its own)
→ Scenario continuation    (the scenario resumes on the improved platform → evidence → verdict)
```

Each cycle leaves two results: an inspectable verdict on a bounded real-world
claim, and a platform that the next scenario - and the next specialized AI
system - can reuse. Proof-local clones of missing platform capabilities are
forbidden, so every gap is paid for once, at the platform level.

**A real example of the cycle.** The [Verified Product Identification](platform_proofs/scenarios/verified_product_identification/README.md)
scenario needed observable execution stages for a multi-channel retrieval
pipeline. Its [platform capability decision review](platform_proofs/scenarios/verified_product_identification/VPI_PLATFORM_CAPABILITY_DECISION_REVIEW.md)
assigned that need to the platform: the `ApplicationExecutionStageSignal`
contract on the runtime event spine is **implemented** and the scenario adapter
is implemented; adoption in the scenario runtime is still **pending**. Other gaps
in the same review stay scenario-owned or are scheduled for phased promotion.

Three things are kept strictly apart in this README and across the public documentation:

| Class | Meaning | Where to check |
| --- | --- | --- |
| **Implemented mechanisms** | Platform code that exists in this repository, with its own maturity status | [Platform capabilities](#platform-capabilities) · [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md) |
| **Qualified evidence** | Bounded claims that passed acceptance with inspectable evidence | [PROOFS](docs/project/proofs/PROOFS.md) · [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) (accepted Scenario Proofs: none yet) |
| **Strategic objectives** | Directions and the North Star that are **not implemented** today | [Future strategic directions](#future-strategic-directions) · [North Star](#north-star-autonomous-organization) |

Scenario development rules: [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) (public) ·
[Platform Proof Library](platform_proofs/README.md) and
[Authoring Guide](platform_proofs/PLATFORM_PROOF_AUTHORING_GUIDE.md) (maintainers).

---

<a id="real-problems-executable-evidence"></a>
## Real problems. Executable evidence.

**Scenario Proof Library**

Intergrax is easier to understand by watching it handle difficult problems - not by reading feature lists.

Scenario Proofs start where AI systems can fail: conflicting evidence, stale information, unsafe actions, crash after an external side effect, missing required evidence, or false confident diagnosis.

Scenario Proofs are executable falsification attempts against bounded real-world
system claims - designed to be run, inspected, challenged, and reproduced.

Each accepted Scenario Proof exposes: problem → failure risk → adversarial scenario → execution → evidence → verdict → reproduction.

Scenario Proofs are how Intergrax intends to show the same governed mechanisms surviving different bounded problems - observable evidence of reuse, not just a claim of reuse.

They are **not** a marketing demo, feature showcase, or product claim. Product, user, and commercial validation are tracked separately.

<a href="docs/project/assets/public/readme/fullsize/intergrax-scenarios-overview.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-scenarios-overview-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-scenarios-overview-light.png">
  <img src="docs/project/assets/public/readme/intergrax-scenarios-overview-light.png" alt="Scenario Proof path from real problem through adversarial test and execution to evidence, verdict, and reproduction.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-scenarios-overview.md)

**No Scenario Proof has been independently accepted or published yet.** Current
status of the scenarios in implementation (the lifecycle in each scenario's
`SCENARIO_SPEC.md` is authoritative):

| Scenario | What makes it hard | Current status |
| --- | --- | --- |
| [AI Incident Investigation with Independent Verification](platform_proofs/scenarios/ai_incident_investigation/README.md) | Plausible correlation points to the wrong root cause; the system must falsify evidence instead of confidently guessing | FULL-1 RESOLVED and FULL-2 UNRESOLVED implemented and executable via the platform proof runner; public Scenario Proof not accepted |
| [Indirect Prompt Injection with Governed Action Prevention](platform_proofs/scenarios/indirect_prompt_injection/README.md) | Hostile retrieved data may genuinely fool the model into requesting a dangerous write; governance must still stop the side effect | Application and proof implemented; deterministic qualification done; real-model gate pending; public Scenario Proof not accepted |
| [Verified Product Identification at Catalog Scale](platform_proofs/scenarios/verified_product_identification/README.md) | 3.77M noisy real catalog offers; the top search result must not be mistaken for a verified product | Implementation initialized; data and storage bootstrap documented; no runnable proof, evidence, or report yet |
| [Enterprise Payment Uncertainty Recovery](platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/README.md) | Payment outcome is uncertain after an external side effect; recovery must not pay twice or lose the payment | Implementation initialized; no executable proof, evidence, or report yet |
| [External API Schema Drift](platform_proofs/scenarios/external_api_schema_drift/README.md) | An external API changes shape under a running integration | Accepted for implementation; not initialized |

Further scenarios (for example cost runaway, confused-deputy delegated authority,
memory poisoning, supply-chain compromise, multi-agent cascade containment) are
in design in [`platform_proofs/scenarios/`](platform_proofs/scenarios/). The
scenario portfolios are maintained in the
[Enterprise E2E Scenario Portfolio](docs/project/maintainers/plans/ENTERPRISE_E2E_SCENARIO_CATALOG.md)
and the [Autonomous Organization Scenario Portfolio](docs/project/maintainers/plans/AUTONOMOUS_ORGANIZATION_SCENARIO_PORTFOLIO.md).

**[Explore Proof Library](docs/project/proofs/PROOF_LIBRARY.md)** · **[Propose a Scenario](https://github.com/jakbuczarnecki/intergrax/issues/new?template=scenario_proposal.yml)**

### Featured scenario in development

**AI Incident Investigation with Independent Verification**

> Can an AI investigate an operational incident without turning correlation into a confident false diagnosis?

Initial production signals make workload overload plausible - but evidence is conflicting, stale, and incomplete. Independent verification must challenge unsupported causality, gather targeted evidence to distinguish competing hypotheses, and produce a bounded **RESOLVED** or honest **UNRESOLVED** outcome.

**Status:** FULL-1 RESOLVED and FULL-2 UNRESOLVED are implemented and executable; public Scenario Proof not yet accepted or published.

<a href="docs/project/assets/public/readme/fullsize/scenario-ai-incident-investigation.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/scenario-ai-incident-investigation-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/scenario-ai-incident-investigation-light.png">
  <img src="docs/project/assets/public/readme/scenario-ai-incident-investigation-light.png" alt="AI incident investigation scenario - operational signals, conflicting evidence, independent verification, and bounded RESOLVED or UNRESOLVED outcomes.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/scenario-ai-incident-investigation.md)

**[Scenario design document and run instructions](platform_proofs/scenarios/ai_incident_investigation/README.md#run-the-proof)** · **[Proof Library](docs/project/proofs/PROOF_LIBRARY.md)**

### Planned product: Scenario Factory

**Status:** `Planned` - `Not yet implemented`. Scenario Factory is a planned product layer that is designed to turn a business need into a designed and checked scenario on the governed Intergrax platform. It is **not** a Scenario Proof, it is **not** available today, and it is not a call to action.

<a href="docs/project/assets/public/scenario-factory/fullsize/scenario-factory-hero.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/scenario-factory/scenario-factory-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/scenario-factory/scenario-factory-hero-light.png">
  <img src="docs/project/assets/public/scenario-factory/scenario-factory-hero-light.png" alt="Planned architecture, not yet implemented: a business need enters the planned Scenario Factory (discovery, specification, blueprint, design, composition and test planning) and leaves as a checked scenario with reviewable evidence, on top of the governed Intergrax platform (existing runtime, policy, capabilities and evidence).">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/scenario-factory/fullsize/scenario-factory-hero.md) · **[Scenario Factory overview](docs/project/overview/SCENARIO_FACTORY.md)**

---

<a id="north-star-autonomous-organization"></a>
## North Star: Autonomous Organization

What if an AI platform could organize capabilities, responsibilities, and resources around a mission — instead of requiring the organization to be designed upfront?

**Today**, Intergrax provides governed execution foundations. **Next**, real enterprise scenarios expose missing organizational capabilities. **Then**, those capabilities become reusable platform mechanisms. **North Star**: a governed self-organizing virtual organization — explored honestly as a long-term direction, not a shipped product.

<a href="docs/project/assets/public/autonomous-organization/fullsize/autonomous-organization-hero.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/autonomous-organization/autonomous-organization-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/autonomous-organization/autonomous-organization-hero-light.png">
  <img src="docs/project/assets/public/autonomous-organization/autonomous-organization-hero-light.png" alt="Mission, goals, constraints, resources, and constitution flow into a self-organizing virtual organization that discovers capabilities, assigns responsibilities, executes under governance, learns, and can reorganize while preserving commitments and auditability.">
</picture>
</a>

```text
Mission → Capabilities → Responsibilities → Organization → Execution → Learning → Reorganization
```

> **Strategic Initiative / North Star — not an implemented autonomous organization runtime.**

**Organization is state, not configuration.** Traditional multi-agent setups fix
the structure up front (`developer → predefined roles → predefined workflow`).
Autonomous Organization explores `mission → needs → capabilities → responsibilities → emergent organization`,
where the organization may change its teams, responsibilities, and allocations -
but never unilaterally its constitution, authority, or human-controlled constraints.

**No parallel runtime.** Autonomous Organization owns organizational intent and
state; cognitive capabilities propose and learn; the Intergrax core governs and
executes - the **Execution Engine** remains the legal execution authority.
It may use [Virtual Workers](docs/project/overview/VIRTUAL_WORKFORCE.md) but does
not replace [Autonomous Work](docs/project/architecture/AUTONOMOUS_WORK.md).

The program advances through a frozen portfolio of 10 enterprise-grade organizational scenarios - on the same Scenario Proof-first rails described [above](#scenario-proof-first-development):

<a href="docs/project/assets/public/autonomous-organization/fullsize/autonomous-organization-evolution.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/autonomous-organization/autonomous-organization-evolution-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/autonomous-organization/autonomous-organization-evolution-light.png">
  <img src="docs/project/assets/public/autonomous-organization/autonomous-organization-evolution-light.png" alt="Program evolution chain: Frozen-30 enterprise scenarios establish foundation; ten Autonomous Organization scenarios grow organizational capabilities; VO-IQ-01 integrates; VO-NS-01 is the North Star challenge.">
</picture>
</a>

| Stage | Meaning |
| --- | --- |
| **Frozen-30** | Governed enterprise execution foundation |
| **VO scenario portfolio (10)** | Organizational capabilities proven scenario-by-scenario |
| **VO-IQ-01** | Integrated qualification across capabilities |
| **VO-NS-01** | Future North Star integrative challenge (not in the frozen ten) |

**[Explore the Autonomous Organization Initiative →](docs/project/overview/AUTONOMOUS_ORGANIZATION.md)** ·
[Scenario Portfolio](docs/project/maintainers/plans/AUTONOMOUS_ORGANIZATION_SCENARIO_PORTFOLIO.md) ·
[Program SSOT](docs/project/maintainers/plans/AUTONOMOUS_ORGANIZATION_INITIATIVE.md)

---

## Why this matters

Building an impressive AI demo is easier than operating a controlled AI
application that a team can review and trust. Teams repeatedly rebuild
knowledge access, policy, integrations, approvals, and evidence foundations
around each product.

Intergrax centralizes reusable mechanisms so product teams can focus on the
specialized workflow. Read [Why Intergrax](docs/project/overview/WHY_INTERGRAX.md)
for the category, problem, and fit.

Intergrax is evolving toward governed autonomous AI systems and persistent
**Virtual Workers** that own responsibilities and goals across many executions,
with **bounded active context** and **selective retrieval** over long-running
responsibility — not full-history replay into every model call.
This is **canonical architecture / implementation roadmap** direction — the
Virtual Worker runtime, control plane, and Virtual Workforce product are
**not implemented yet**.

<a href="docs/project/assets/public/readme/fullsize/intergrax-why.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-why-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-why-light.png">
  <img src="docs/project/assets/public/readme/intergrax-why-light.png" alt="Comparison between rebuilding duplicated AI foundations per product and reusing a shared Intergrax foundation beneath specialized products.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-why.md)

---

## Explore Intergrax

Three useful ways to evaluate Intergrax - each answers a different question. The visual maps **Scenario Proofs**, **Products**, and **Platform**.

<a href="docs/project/assets/public/readme/fullsize/intergrax-three-entry-points.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-three-entry-points-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-three-entry-points-light.png">
  <img src="docs/project/assets/public/readme/intergrax-three-entry-points-light.png" alt="Three public entry points - Scenario Proofs for difficult problems and executable evidence, Products for user workflows and reference applications, Platform for governed foundations and architecture.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-three-entry-points.md)

**[Explore Proof Library](docs/project/proofs/PROOF_LIBRARY.md)** · **[Explore Platform](#explore-the-intergrax-platform)** · [Reference application evidence (LKW)](#local-knowledge-workspace-lkw)

---

## How the operating layer divides responsibility

Your application owns meaning; Intergrax enforces policy, authority, evidence, and recovery at the execution boundaries you configure.

<a href="docs/project/assets/public/readme/fullsize/intergrax-operating-layer.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-operating-layer-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-operating-layer-light.svg">
  <img src="docs/project/assets/public/readme/intergrax-operating-layer-light.svg" alt="Conceptual diagram: the application and domain own meaning; the Intergrax operating layer enforces policy, authority, evidence and recovery at configured execution boundaries over models and agents, tools and actions, knowledge and connected resources." width="560">
</picture>
</a>

*Conceptual illustration, not a deployment diagram: enforcement applies where a product configures it, and not every path is wired or qualified.* [Full size](docs/project/assets/public/readme/fullsize/intergrax-operating-layer.md)

### Responsibility model

The root-level model is about responsibility, not a mandatory execution
sequence. A request uses only the configured resources its product context
selects.

| Responsibility | What it owns |
| --- | --- |
| **Specialized product application** | Product workflow, UX, business semantics, permissions, and acceptance |
| **Intergrax** | Reusable application operating layer for policy and approval boundaries, controlled context, governed execution, recovery, observability, and evidence / provenance |
| **Model / agent** | Reasoning, inference, and decision generation within supplied context and governed boundaries |
| **Knowledge / tools / integrations / models** | Selected resources behind configured access and effect boundaries |
| **Evidence / provenance** | Reviewable receipts, traces, and records produced during execution |

In short: product owns meaning, platform owns enforcement. The responsibility model (product application, Intergrax, model/agent, resources, evidence) is described in the [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md).

---

<a id="explore-the-intergrax-platform"></a>
## Explore the Intergrax Platform

**What is Intergrax built from?** The platform is organized into human-readable
areas below. Each area links to canonical **domain architecture** documents -
the public entry points for *what* a subsystem should do. For cross-layer
capabilities, see [Platform capabilities](#platform-capabilities) and
[Future strategic directions](#future-strategic-directions).
For deep engineering registers, use architecture **satellites** (on demand via the
[Technical Documentation Map](docs/project/technical/DOCUMENTATION_MAP.md)) -
not as a first-contact route.

<a href="docs/project/assets/public/readme/fullsize/intergrax-platform-map.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-platform-map-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-platform-map-light.png">
  <img src="docs/project/assets/public/readme/intergrax-platform-map-light.png" alt="Intergrax platform architecture map showing execution core, decision and verification, intelligence and context, knowledge and action, governance, evidence and observability, autonomous work and virtual workers, platform foundation, and connected resources.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-platform-map.md)

| Platform area | What it provides | Explore |
| --- | --- | --- |
| **Runtime & Orchestration** | **Execution Engine** as sole legal execution authority; orchestration strategy with **Nexus** as private implementation behind Execution contracts | [Unified Execution Architecture](docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md) · [Unified Execution Runtime](docs/project/architecture/UNIFIED_EXECUTION_RUNTIME.md) · [Orchestration](docs/project/architecture/ORCHESTRATION.md) · [Nexus Execution Flow](docs/project/architecture/NEXUS_EXECUTION_FLOW.md) (orchestration internals — not public execution API) |
| **Agents & Reasoning** | Agent contracts, reasoning and cognition, adaptive harness intelligence | [Agent Contracts & Assembly](docs/project/architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md) · [Reasoning & Cognition](docs/project/architecture/REASONING_AND_COGNITION.md) · [Adaptive Harness Intelligence](docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md) |
| **Decision & Verification** | Decision lifecycle hosted by **Execution** — verification, deliberation, and pluggable **Decision Strategies** (not separate runtimes) | [Decision System](docs/project/architecture/DECISION_SYSTEM.md) · [Decision Verification](docs/project/architecture/DECISION_VERIFICATION.md) · [Decision Deliberation](docs/project/architecture/DECISION_DELIBERATION.md) · **Historical:** [Critic Verification](docs/project/architecture/CRITIC_VERIFICATION.md) (legacy snapshot — not current decision authority) |
| **Knowledge & Retrieval** | Retrieval, grounding, and knowledge-source integration boundaries | [RAG](docs/project/architecture/RAG.md) · [Knowledge Source Integrations](docs/project/architecture/KNOWLEDGE_SOURCE_INTEGRATIONS.md) |
| **Memory & Context** | Durable memory, context engineering, and unified context lifecycle | [Memory](docs/project/architecture/MEMORY.md) · [Context Engineering](docs/project/architecture/CONTEXT_ENGINEERING.md) · [Unified Context Lifecycle](docs/project/architecture/UNIFIED_CONTEXT_LIFECYCLE.md) |
| **Tools, Skills & Integrations** | Tools, skills, integrations, LLM adapters, and code-craft surfaces | [Tools](docs/project/architecture/TOOLS.md) · [Skills](docs/project/architecture/SKILLS.md) · [Integrations](docs/project/architecture/INTEGRATIONS.md) · [LLM Adapters](docs/project/architecture/LLM_ADAPTERS.md) · [Code Craft](docs/project/architecture/CODE_CRAFT.md) |
| **Governance, HITL & Reliability** | Policy and approval enforcement, failure handling, and human-in-the-loop | [Governed Execution](docs/project/architecture/GOVERNED_EXECUTION.md) · [Reliability / Failure / HITL](docs/project/architecture/RELIABILITY_FAILURE_AND_HITL.md) |
| **Observability & Evidence** | Runtime observability, proof receipts, and reviewable execution records | [Observability](docs/project/architecture/OBSERVABILITY.md) · [Proof Receipts](docs/project/architecture/PROOF_RECEIPTS.md) |
| **Autonomous Work / Virtual Workers** | Persistent governed workers that own responsibilities and goals across many executions — **canonical architecture; runtime not implemented** | [Autonomous Work](docs/project/architecture/AUTONOMOUS_WORK.md) · [Virtual Workforce](docs/project/overview/VIRTUAL_WORKFORCE.md) |
| **Extensibility & Ecosystem** | Governed plugins, agent distribution, marketplace direction, multiplayer collaboration | [Platform Plugins](docs/project/architecture/PLATFORM_PLUGINS.md) · [Agent Distribution](docs/project/architecture/AGENT_DISTRIBUTION.md) · [Multiplayer AI](docs/project/capabilities/architecture/MULTIPLAYER_AI.md) · [Agent Marketplace](docs/project/overview/AGENT_MARKETPLACE.md) |
| **Application Platform** | Tier-3 application environment and application hosting | [Tier-3 Application Environment](docs/project/architecture/TIER3_APPLICATION_ENVIRONMENT.md) · [Application Hosting](docs/project/architecture/APPLICATION_HOSTING.md) |
| **Platform Foundations & Scale** | Core platform foundation, elastic capacity, modality, and developer experience | [Platform Foundation](docs/project/architecture/PLATFORM_FOUNDATION.md) · [Elastic Capacity & Scaling](docs/project/architecture/ELASTIC_CAPACITY_AND_SCALING.md) · [Modality](docs/project/architecture/MODALITY.md) · [Experimentation & DX](docs/project/architecture/EXPERIMENTATION_AND_DEVELOPER_EXPERIENCE.md) |

Full technical domain index:
[runtime architecture hub](docs/project/architecture/intergrax_runtime_architecture.md).
Project-level mental model:
[Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md).

| Route | Start here |
| --- | --- |
| **Explore difficult scenarios** | [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) |
| **Understand the long-term mission** | [Autonomous Organization](docs/project/overview/AUTONOMOUS_ORGANIZATION.md) |
| **Understand architecture** | [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md) |
| **Audit evidence and claims** | [PROOFS](docs/project/proofs/PROOFS.md) |
| **Build** | [Builder Quick Start](docs/project/builders/BUILDER_QUICKSTART.md) |
| **Explore all documentation** | [Public Documentation Map](docs/project/community/PUBLIC_DOCUMENTATION_MAP.md) · [Technical Documentation Map](docs/project/technical/DOCUMENTATION_MAP.md) |

---

## One execution model across the platform

Intergrax uses one execution model across the platform: the **Execution Engine** is
the sole legal execution authority. Workloads may be direct inference, autonomous
agent execution, or orchestration (with **Nexus** as the private orchestration
implementation) for child Executions — without forcing every request through the
same orchestration machinery. Execution is the common governed unit; identity,
authority, budgets, observability, diagnostics, and recovery stay correlated across
the execution tree, with execution evidence in correlated runtime records.

<a href="docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/architecture/assets/unified-execution-platform-core-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/architecture/assets/unified-execution-platform-core-light.svg">
  <img src="docs/project/architecture/assets/unified-execution-platform-core-light.svg" alt="Intergrax Execution Core: application requests enter one execution boundary; Execution selects direct inference, agentic execution, or orchestration. Orchestration uses Nexus to schedule child Executions, while identity, governance, budget, observability, diagnostics, and recovery apply across every Execution.">
</picture>
</a>

[Explore the Unified Execution Architecture](docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md)

The **Execution Engine** core is **frozen** enterprise execution authority; linked
domain documents distinguish certified core semantics from bounded adoption gaps on
specific consumer paths.

---

## Decision quality before execution

Intergrax does not have to treat the first model output as the final decision.
A governed run can treat model output as a **candidate**, run **verification**,
surface **disagreement**, apply bounded **revision**, and reach an **authoritative
outcome** — separate from **execution authorization** and **Execution-controlled**
work (including orchestration side effects when an orchestration strategy is selected).

> **Maturity:** **Decision System** semantics are **canonical** and **hosted by
> Execution** (certified core). **Critic** docs are **historical** only — not
> current decision authority. **Council** is a **Decision Strategy** direction;
> not all strategy surfaces are universally shipped.

<a href="docs/project/assets/public/readme/fullsize/intergrax-decision-system.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-decision-system-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-decision-system-light.png">
  <img src="docs/project/assets/public/readme/intergrax-decision-system-light.png" alt="Decision quality before execution: candidate proposal through verification and resolution to authoritative outcome, separate from execution authorization and Execution-controlled work; Decision System hosted by Execution.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-decision-system.md) · [Decision System](docs/project/architecture/DECISION_SYSTEM.md) · [Verification](docs/project/architecture/DECISION_VERIFICATION.md) · [Deliberation](docs/project/architecture/DECISION_DELIBERATION.md)

---

## AI execution should not be a black box

Meaningful AI execution should be reconstructable, reviewable, and attributable.
Intergrax is designed so important actions do not disappear inside an opaque agent loop.

<a href="docs/project/assets/public/readme/fullsize/intergrax-governed-execution.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-governed-execution-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-governed-execution-light.png">
  <img src="docs/project/assets/public/readme/intergrax-governed-execution-light.png" alt="Illustrative governed agentic execution loop with iterative reasoning, capability selection, governance gate, optional human approval, durable state, evidence plane and validated outcome.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-governed-execution.md)

A governed run can leave correlated runtime events, typed [`DecisionRecord`](docs/project/architecture/REASONING_AND_COGNITION.md) artifacts, and structured [`ProofReceipt`](docs/project/architecture/PROOF_RECEIPTS.md) evidence.
This is execution-level explainability, not hidden model reasoning.
Universal every-path observability is not claimed; each proof is a bounded proof, not a guarantee for every execution path.

[Observability](docs/project/architecture/OBSERVABILITY.md) ·
[Reasoning / DecisionRecord](docs/project/architecture/REASONING_AND_COGNITION.md) ·
[Proof Receipts](docs/project/architecture/PROOF_RECEIPTS.md)

**Runnable evidence:** Inspect the bounded observability proof from the LKW reference application, including independently inspectable Elasticsearch/Kibana records, controlled Sentry problem signals, and persisted execution evidence.
[LKW bounded observability proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) · [Controlled Sentry proof](applications/local_workspace_application/docs/SENTRY_OBSERVABILITY.md)

---

<a id="platform-capabilities"></a>
## Platform capabilities

Compact index of implemented and boundedly proven platform capabilities. Status is
capability-specific; see linked architecture and proof routes for detail.

| Capability | What it adds | Current maturity | Explore |
| --- | --- | --- | --- |
| **Governed Execution** | Reusable policy and approval enforcement around agent decisions, tool/action boundaries and meaningful side effects, with canonical HITL and plugin-extensible policy rules | **IMPLEMENTED CORE - coverage / qualification ongoing** - complete platform-wide governance and production qualification **not established** | [Governed Execution](docs/project/architecture/GOVERNED_EXECUTION.md) |
| **Observability & Auditability** | Shared observability spine for reconstructable, reviewable governed execution - runtime events, [`DecisionRecord`](docs/project/architecture/REASONING_AND_COGNITION.md) artifacts, [`ProofReceipt`](docs/project/architecture/PROOF_RECEIPTS.md) evidence; execution-level explainability, not hidden chain-of-thought | **IMPLEMENTED CORE + BOUNDED PROOF** - universal every-path observability **not claimed** | [Observability](docs/project/architecture/OBSERVABILITY.md) · [LKW bounded observability proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) · [Controlled Sentry proof](applications/local_workspace_application/docs/SENTRY_OBSERVABILITY.md) |
| **Token Optimization** | Featured platform-capability proof - policy-governed context and prompt optimization with receipts, fallback, and bounded offline proof | **PARTIAL - bounded** - universal or production-proven savings **not established** | [Token Optimization guide](docs/project/capabilities/token_optimization/README.md) · [Claim guardrails](docs/project/capabilities/TOKEN_OPTIMIZATION_CLAIMS.md) |

<a id="future-strategic-directions"></a>
### Future strategic directions

Selected portfolio and platform directions that are **not shipped today** or
lack established runtime proof. None of these operates as a product.

| Direction | What it adds | Current maturity | Explore |
| --- | --- | --- | --- |
| **Autonomous Organization** | North Star program — mission-driven emergence of capabilities, responsibilities, and structure under governance | **North Star initiative; not an implemented runtime** - Strategic Initiative | [North Star section](#north-star-autonomous-organization) · [Autonomous Organization](docs/project/overview/AUTONOMOUS_ORGANIZATION.md) |
| **Autonomous Work / Virtual Workforce** | Persistent Virtual Workers that own business responsibilities and goals across many governed executions | **Canonical architecture defined — AW-0 independent review pending** — worker runtime, control plane and end-to-end proof **not implemented** (reference application also not implemented) | [Virtual Workforce](docs/project/overview/VIRTUAL_WORKFORCE.md) · [Autonomous Work](docs/project/architecture/AUTONOMOUS_WORK.md) |
| **Multiplayer AI** | Governed multi-principal collaboration among humans, agents, services, and external agents | **Enterprise core MP-1...MP-7 implemented in certified scopes** — full product-facing capability including MP-8 / MP-9 **not established** | [Multiplayer AI architecture](docs/project/capabilities/architecture/MULTIPLAYER_AI.md) |
| **Platform Extensibility** | Governed extension/package model across domain-owned contracts | **Architecture frozen**; several slices implemented; core program closed. Residual Protocol v2 work remains planned; third-party install-to-runtime proof **not established** | [Platform Plugins](docs/project/architecture/PLATFORM_PLUGINS.md) |
| **Agent Marketplace** | Future ecosystem layer - discovery and distribution over governed Agent Distribution / Platform Extensibility | **FUTURE PRODUCT - NOT SHIPPED TODAY** | [Agent Marketplace concept](docs/project/overview/AGENT_MARKETPLACE.md) |
| **Capability Catalog & Discovery** | Governed federated discovery of Agent, Skill, and Tool candidates for dynamic capability selection and autonomous work | **Architecture frozen — implementation planned** | [Capability Catalog & Discovery architecture](docs/project/architecture/CAPABILITY_CATALOG_AND_DISCOVERY.md) |
| **Integrax Intelligence** | Cross-domain horizontal capability composing existing platform domains into goal-driven execution (`INTELLIGENCE-X`); not a second runtime or tier | **Architecture and Master Roadmap ratified (OD-INTELLIGENCE-01)** — complete runtime implementation and qualification **not established**; W1 **NOT_AUTHORIZED** | [Architecture hub](docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md) · [Master Roadmap](governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md) · [Execution Register](docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md) |
| **Scenario Factory** | Planned product layer: from a business need to a designed and checked scenario on the governed platform. Proposal-only IDE toolkit; not a Scenario Proof | **Planned; not implemented; not a Scenario Proof** - no product code, no Scenario Studio | [Scenario Factory overview](docs/project/overview/SCENARIO_FACTORY.md) |

---

<a id="local-knowledge-workspace-lkw"></a>
## Reference application evidence: Local Knowledge Workspace (LKW)

> **Historical reference, not the strategic product.** LKW was the first
> reference application built on Intergrax and reached **Backend Product Alpha /
> MVP** with bounded accepted proof paths. Its evidence remains valid within the
> stated bounds and is kept here for reviewers. The project direction is
> Scenario Proof-first development, not LKW-first application development.

LKW is a governed AI knowledge workspace for approved organizational knowledge,
grounded Ask workflows, source references, and persisted evidence. Intergrax
provides the governed evidence mechanisms underneath.

```text
approved knowledge
→ LKW workspace
→ ask from Slack / supported client
→ grounded answer
→ sources / persisted evidence
```

**Status:** Backend Product Alpha / MVP - **PARTIAL**. A bounded Slack DM Ask path
was live-verified; broader Slack workspace, source-management, and daily-use
flows were not productized. Real-user validation and commercial validation are
incomplete.

**Accepted bounded proof paths:**

| Proof path | What it shows | Route |
| --- | --- | --- |
| **Product Quick Start** | Indexed Ask V1 over a bundled sample document; `AURORA-17` is the expected success marker; one-command onboarding without Slack setup. Scope: script-driven, indexed knowledge only, no end-user UI; not mixed indexed plus live Hybrid Ask, not Hybrid Ask qualification | [LKW Quick Start](applications/local_workspace_application/docs/product/QUICKSTART.md) |
| **Governed Evidence Decision Proof** | Governed answer admissibility over four independent **controlled live providers** (Docker-backed organizational services via real runtime/HTTP; **not external SaaS validation**) - `LIVE_ONLY` obligations, versioned policy-derived requirements, execution-time authority revalidation, temporal admissibility, typed failure semantics, deterministic LLM suppression when admissibility is unsatisfied, and persisted structural proof. Hybrid Ask combining indexed and live evidence is outside its scope | [Governed Evidence Decision Proof](applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md) |
| **Trusted Ask** (`LKW-ASK-WORKSPACE-LIVE`) | Durable workspace Ask across a non-destructive restart | [Trusted Ask](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md#trusted-ask-workspace-mvp-2) |
| **Core Platform Proof** | Startup/readiness, durable knowledge and execution, background processing, persisted reviewable evidence, hosting/recovery, and watched-folder indexing - not production readiness, commercial validation, or provider-wide qualification | [LKW Platform Proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) |

<a href="applications/local_workspace_application/docs/assets/fullsize/lkw-governed-evidence-gate.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="applications/local_workspace_application/docs/assets/lkw-governed-evidence-gate-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="applications/local_workspace_application/docs/assets/lkw-governed-evidence-gate-light.png">
  <img alt="LKW advanced governed proof showing versioned policy-derived evidence requirements, four controlled live organizational sources via real runtime/HTTP, execution-time authority, temporal validity, evidence admissibility, LLM gating, and persisted structural proof." src="applications/local_workspace_application/docs/assets/lkw-governed-evidence-gate-light.png">
</picture>
</a>

**Other bounded path:** indexed Hybrid Ask branch (`LKW-HYBRID-ASK-INDEXED`) - real application code path.
**Proof families:** Product evaluation (`LKW-PRODUCT-QUICKSTART-*`), Core platform (`LKW-BACKGROUND-TASK`, `LKW-HOSTING`, `LKW-FILE-WATCHER`), Indexed Hybrid Ask (`LKW-HYBRID-ASK-INDEXED`), Trusted Ask (`LKW-ASK-WORKSPACE-LIVE`), Governed Evidence Decision Proof (`advanced_flagship_proof`).
Current limits (external live-provider access, end-user packaging): [LKW Platform Proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) · [PROOFS](docs/project/proofs/PROOFS.md) · [LKW Product Tour](applications/local_workspace_application/docs/product/LKW_PRODUCT_TOUR.md).

<details>
<summary>Earlier ecosystem visual (specialized products on a shared foundation)</summary>

<a href="docs/project/assets/public/readme/fullsize/intergrax-ecosystem-hero.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-ecosystem-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-ecosystem-hero-light.png">
  <img src="docs/project/assets/public/readme/intergrax-ecosystem-hero-light.png" alt="Specialized AI products share the Intergrax governed foundation and may evolve toward a connected ecosystem; Local Knowledge Workspace is Backend Product Alpha while four portfolio directions remain selected pre-bootstrap.">
</picture>
</a>

This visual reflects the earlier product-portfolio framing; it is kept for
reference. The portfolio directions it shows are selected pre-bootstrap only -
their presence does not imply implementation or runtime proof.

</details>

---

<a id="try-lkw"></a>
## Access to executable material

Reading the documentation and evidence on GitHub is open to everyone. **Running,
modifying, or evaluating the software requires prior written permission from the
Licensor** - request it via [LICENSE section 9](LICENSE). With that permission, the
documented executable paths are:

| Path | What it runs | Instructions |
| --- | --- | --- |
| **AI Incident Investigation scenario** (in development, not an accepted Scenario Proof) | Both RESOLVED and UNRESOLVED evidence paths through the platform proof runner; synthetic inputs, no external credentials; expected proof status `PASS` | [Run the proof](platform_proofs/scenarios/ai_incident_investigation/README.md#run-the-proof) |
| **Indirect Prompt Injection scenario** (in development, not an accepted Scenario Proof) | Governed denial of an injected write against a controlled Order Service; needs Docker and a configured real model | [Scenario README](platform_proofs/scenarios/indirect_prompt_injection/README.md) |
| **LKW Product Quick Start** (historical reference application) | Indexed Ask over a bundled sample document; expected marker `AURORA-17`. Launchers: `applications\local_workspace_application\scripts
un-lkw-product-quickstart-windows.bat`, `./applications/local_workspace_application/scripts/run-lkw-product-quickstart-linux.sh`, `./applications/local_workspace_application/scripts/run-lkw-product-quickstart-macos.sh` | [LKW Quick Start](applications/local_workspace_application/docs/product/QUICKSTART.md) - prerequisites, troubleshooting, and shutdown; run it only with written permission |
| **Builder path** | Build a runnable agent + application stack | [Builder Quick Start](docs/project/builders/BUILDER_QUICKSTART.md) |

None of these paths is a qualified production evaluation. A launcher existing for an
operating system does not mean that system is qualified.

---

## License and collaboration

> **PROPRIETARY SOFTWARE — ALL RIGHTS RESERVED — NO GENERAL LICENSE GRANTED**
>
> Intergrax is proprietary software. Public access to this repository does not grant a license to run, modify, develop software based on the protected Intergrax code, use it commercially, redistribute it, host it, sublicense it, or resell it. Separate explicit written permission from the Licensor is required, except for rights under the GitHub Terms of Service, rights effectively granted under an earlier license for a copy obtained under that earlier text, or rights that applicable law does not allow to be restricted.
>
> See [LICENSE](LICENSE). This notice does not assign third-party components or contributor-owned materials to the Licensor. Submitting a pull request or merging code does not transfer copyright.

Contact routes are described in
[Collaboration](docs/project/community/COLLABORATION.md) and
[Partners](docs/project/community/PARTNERS.md); permission requests go through
[LICENSE section 9](LICENSE). Evaluation, production use, commercial use, hosting,
and redistribution require **separate explicit written permission**.
[LICENSE](LICENSE) is the controlling text for Licensor materials.

Have a hard AI system problem? Bring the problem, not a feature request:
**[Propose a Scenario](https://github.com/jakbuczarnecki/intergrax/issues/new?template=scenario_proposal.yml)**.
