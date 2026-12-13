# Intergrax

**Automate what your business systems don't.**

Intergrax focuses on governed AI solutions for the problems that live between existing
enterprise systems: manual operations, scattered data, lost revenue, unjustified costs,
inconsistencies, and business exceptions. They build on a governed foundation for AI
that acts: policy, authority, and evidence - not the model alone - decide what may proceed.

North Star: **Beyond AI agents. Toward governed autonomous organizations.**

**[Business problems](#the-problem)** · **[Scenario Factory](#planned-product-scenario-factory)** · **[Where it stands today](#where-intergrax-stands-today)** · **[Explore and evaluate](#explore-and-evaluate)** · **[Scenario Proofs](docs/project/proofs/PROOF_LIBRARY.md)** · **[North Star](#north-star-autonomous-organization)** · **[Bring a business problem](#bring-a-real-enterprise-ai-challenge)** · **[License](#license-and-collaboration)**

[![Proprietary — all rights reserved](https://img.shields.io/badge/proprietary-all%20rights%20reserved-6c5ce7.svg)](LICENSE)
[![Active R&D](https://img.shields.io/badge/active-R%26D-0969da.svg)](#license-and-collaboration)
[![Documented proof paths](https://img.shields.io/badge/documented-proof%20paths-2ea44e.svg)](docs/project/proofs/PROOFS.md)

> **PROPRIETARY SOFTWARE — ALL RIGHTS RESERVED — NO GENERAL LICENSE GRANTED**
>
> Intergrax is proprietary software. Public access to this repository does not grant a license to run, modify, develop software based on the protected Intergrax code, use it commercially, redistribute it, host it, sublicense it, or resell it. Separate explicit written permission from the Licensor is required, except for rights under the GitHub Terms of Service, rights effectively granted under an earlier license for a copy obtained under that earlier text, or rights that applicable law does not allow to be restricted. See [LICENSE](LICENSE).

---

<a id="what-intergrax-is-working-toward"></a>
## Mission and direction

Most companies already own the systems they need. Losses appear between them, where people copy data, reconcile records, chase exceptions, and miss what no single system can see. Intergrax works on that gap, without asking a company to replace its systems.

- **Business Scenarios are the products.** Each one is meant to solve a specific business problem across existing systems. Together they form the target product catalog; none is commercially available today.
- **[Scenario Factory](#planned-product-scenario-factory) is the leading product direction** - the mechanism meant to turn a business problem into a designed and checked Business Scenario. Status: **planned, not yet implemented**.
- **The Intergrax platform is the execution foundation**, not the main commercial offer. Intergrax helps teams build specialized AI applications where policy, authority, and evidence can determine whether an answer or action is allowed to proceed.
- **[Autonomous Organization](#north-star-autonomous-organization) is the long-term vision**, approached step by step by composing proven business competencies.

A **Business Scenario** is a product that solves a customer's problem. A **[Scenario Proof](#scenario-proofs)** is evidence that tests a bounded claim. One does not imply the other.

**Is one of these problems yours?** [Bring it to Intergrax](#bring-a-real-enterprise-ai-challenge).

<a id="the-problem"></a>
## Business problems Intergrax is working on

The commercial focus is on problems between systems: repetitive manual work, data that does not reconcile, revenue that is never billed or recovered, costs nobody can justify, and exceptions that wait for a person. The table lists the problems with existing work in this repository; most concern whether AI can be trusted to act, which any such solution depends on.

| Business problem | Potential value if solved | Intergrax approach | Current status |
| --- | --- | --- | --- |
| **Confident false diagnosis** - AI turns correlation in conflicting, stale, or incomplete data into a confident root cause; people fix the wrong thing | Fewer misdirected incident responses; an honest "we do not know yet" instead of a persuasive guess | Independent verification challenges unsupported causality; an honest **UNRESOLVED** is a valid outcome - [AI Incident Investigation](platform_proofs/scenarios/ai_incident_investigation/README.md) | **In implementation.** Code for the RESOLVED and UNRESOLVED paths exists; no verified execution; public Scenario Proof **not yet accepted** |
| **Untrusted content steering privileged actions** - hidden instructions in a document make the agent request a write it should never perform | Agents can read untrusted content without that content taking control of actions | The tool call is evaluated at the governed execution boundary - the model may be fooled, the boundary must still hold - [Indirect Prompt Injection](platform_proofs/scenarios/indirect_prompt_injection/README.md) | **In implementation.** Deterministic qualification tests implemented; real-model proof **not independently verified**; not an accepted Scenario Proof |
| **Actions with an unknown outcome** - a payment ran, the result is unknown, and a naive retry doubles it | Safe recovery without duplicate payments or blind retries | Distinguish retry, idempotency, compensation, degradation, and human-in-the-loop; establish the truth first - [Payment Uncertainty Recovery](platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/README.md) | **Implementation initialized**; not executable as a proof yet |
| **Answers nobody can justify** - an answer cannot show which evidence, policy version, and authority allowed it | Answers and decisions that can be reviewed and defended | Policy-derived evidence requirements, execution-time authority, admissibility checks, persisted evidence; the model is not called when admissibility is unsatisfied - [Governed Evidence Decision Proof](applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md) | **Bounded proof** (historical evidence) inside the LKW stack over controlled live providers - not external SaaS validation and not a claim about every platform path |
| **The same control layer rebuilt for every AI product** - each team re-implements policy, approvals, evidence, and recovery | Faster, more consistent delivery of each next governed AI product | One shared governed foundation: product owns meaning, platform owns enforcement - [Why Intergrax](docs/project/overview/WHY_INTERGRAX.md) | **Business hypothesis** - cross-product acceleration is **not yet established** |

## Why Intergrax

> Intergrax is not trying to win by having more agent-framework features. Agent frameworks help build agent behavior and workflows; managed platforms help deploy and operate agentic workloads. Intergrax targets the **shared operating boundaries** across specialized AI products - policy, authority, evidence, execution, recovery, and canonical history - so they do not have to be rebuilt independently around every application.
>
> The hypothesis is that each next governed AI product can reuse more of this operating model. That acceleration is **not yet established** and remains a validation goal.

<a href="docs/project/assets/public/readme/fullsize/intergrax-why.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-why-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-why-light.png">
  <img src="docs/project/assets/public/readme/intergrax-why-light.png" alt="Comparison between rebuilding duplicated AI foundations per product and reusing a shared Intergrax foundation beneath specialized products.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-why.md)

<a id="the-approach"></a>
### The method: from real problem to reusable capability

- A **Scenario Proof** is a falsification attempt against a bounded claim. PASS, FAIL, and UNRESOLVED have to be earned; a scenario becomes a proof only after a verified run is accepted.
- Not every problem becomes a Scenario Proof, and not every gap becomes a platform mechanism. Where a scenario exposes a missing mechanism and the architecture decision and qualification show it is genuinely shared, it is built **once, in the platform**, as a reusable capability - not as a local workaround inside the scenario.
- Reusing those capabilities across the next scenarios and products is the hypothesis Intergrax is testing in the open; it is a design direction, not a measured result.

Intergrax is evolving toward governed autonomous AI systems and persistent **Virtual Workers** that own responsibilities and goals across many executions, with **bounded active context** and **selective retrieval** over long-running responsibility — not full-history replay into every model call. This is **canonical architecture / implementation roadmap** direction — the Virtual Worker runtime, control plane, and Virtual Workforce product are **not implemented yet**.

## Where Intergrax stands today

| Class | Examples | Where it is tracked |
| --- | --- | --- |
| **Implemented** (within stated scopes) | Governed Execution core; Observability core; Multiplayer AI enterprise core MP-1…MP-7; multiple Platform Extensibility slices | [Platform capabilities](#platform-capabilities) · [Strategic directions](#future-strategic-directions) |
| **Bounded proof** | Governed Evidence Decision Proof; LKW Product Quick Start, Trusted Ask, and Core Platform Proof; Token Optimization (bounded, offline). Recorded at earlier revisions - **historical** evidence; not re-verified at the current revision | [PROOFS](docs/project/proofs/PROOFS.md) |
| **Scenario in implementation** | AI Incident Investigation; Indirect Prompt Injection; Payment Uncertainty Recovery - none is an accepted Scenario Proof | [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) |
| **In design** | Business Scenarios as the target product catalog; 34 selected enterprise problems for future scenarios; Scenario Factory (planned, not implemented) | [Scenario Catalog](docs/project/maintainers/plans/ENTERPRISE_E2E_SCENARIO_CATALOG.md) · [Scenario Factory](docs/project/overview/SCENARIO_FACTORY.md) |
| **Business hypothesis** | Automating decision-heavy processes; gradually delegating real responsibility to AI; faster delivery of each next governed AI product; real-user and commercial value | [Why Intergrax](docs/project/overview/WHY_INTERGRAX.md) |
| **Strategic vision** | Virtual Workers, Virtual Workforce, Autonomous Organization (North Star) | [Strategic evolution](#strategic-evolution-and-north-star) |

The ecosystem view below shows the earlier product-portfolio framing: Local Knowledge Workspace was the first reference application, and the other portfolio directions shown are selected pre-bootstrap, not implemented.

<a href="docs/project/assets/public/readme/fullsize/intergrax-ecosystem-hero.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-ecosystem-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-ecosystem-hero-light.png">
  <img src="docs/project/assets/public/readme/intergrax-ecosystem-hero-light.png" alt="Specialized AI products share the Intergrax governed foundation and may evolve toward a connected ecosystem; Local Knowledge Workspace is Backend Product Alpha while four portfolio directions remain selected pre-bootstrap.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-ecosystem-hero.md)

**Current reality:** the leading direction is commercial: Business Scenarios as products, with Scenario Factory as the planned way to produce them. Scenario Proofs remain the evidence track. [Local Knowledge Workspace](applications/local_workspace_application/docs/product/LKW_PRODUCT_TOUR.md) is the earlier reference application at **Backend Product Alpha / MVP** and the source of part of the bounded proof paths; LKW product development is not an active direction. **Real-user validation** and **commercial validation** remain incomplete. Additional portfolio directions are **selected pre-bootstrap** only - their presence does not imply implementation or runtime proof.

<a id="explore-and-evaluate"></a>
<a id="quick-evaluation"></a>
<a id="start-here"></a>
## Explore and evaluate

**There is no qualified Quick Start for Intergrax today.** No run path is
currently qualified for public evaluation, and running any part of Intergrax
requires prior written permission from the Licensor, except for the rights
preserved in [LICENSE](LICENSE). Public access to the repository is not that
permission - see [Partners](docs/project/community/PARTNERS.md).

You can evaluate a lot without running anything:

1. **Explore the scenarios** - [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) and the [featured scenario design](platform_proofs/scenarios/ai_incident_investigation/README.md).
2. **Inspect the evidence** - [PROOFS](docs/project/proofs/PROOFS.md): what is implemented, what is boundedly proven, and what is not claimed.
3. **Discover the vision** - [North Star: Autonomous Organization](#north-star-autonomous-organization).
4. **Understand the architecture** - [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md) and [the platform sections below](#explore-the-intergrax-platform).
5. **Bring a business problem** - [describe what your systems do not handle](#bring-a-real-enterprise-ai-challenge).

The [LKW Product Quick Start](applications/local_workspace_application/docs/product/QUICKSTART.md)
documents one verified local run of the earlier reference application (answer
marker `AURORA-17`) - historical evidence, not a qualified Intergrax Quick Start.
See [Try LKW](#try-lkw).

**Choose your path**

| If you are… | Start here | What this gives you |
| --- | --- | --- |
| AI Engineer / Builder | [Builder guide](docs/project/builders/BUILDER_QUICKSTART.md) | Learn how an agent + application stack is built (reading; running requires written permission) |
| Architect / Principal Engineer | [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md) | Understand responsibilities, boundaries, and system design |
| CTO / Engineering Leader | [Use Cases](docs/project/overview/USE_CASES.md) | Decide whether Intergrax fits a concrete workflow |
| Scenario evaluator | [Featured scenario](platform_proofs/scenarios/ai_incident_investigation/README.md) | Read the featured scenario design and see exactly what is and is not claimed |
| Scenario explorer | [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) | Explore difficult real-world problems and their Scenario Proof status |
| Technical Reviewer | [PROOFS](docs/project/proofs/PROOFS.md) | Audit evidence and public claims - what is implemented / boundedly proven |
| Investor / Strategic Evaluator | [Why Intergrax](docs/project/overview/WHY_INTERGRAX.md) | Understand the platform thesis, the Scenario Proof-first direction, and open validation gates |
| Design Partner / Integrator | [Partners](docs/project/community/PARTNERS.md) | Discuss one business problem or a joint solution. Evaluation and pilots require separate written permission |

<a href="docs/project/assets/public/readme/fullsize/intergrax-three-entry-points.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-three-entry-points-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-three-entry-points-light.png">
  <img src="docs/project/assets/public/readme/intergrax-three-entry-points-light.png" alt="Three public entry points - Scenario Proofs for difficult problems and reviewable evidence, Products for user workflows and reference applications, Platform for governed foundations and architecture.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-three-entry-points.md)

**[Explore Proof Library](docs/project/proofs/PROOF_LIBRARY.md)** · **[See LKW](applications/local_workspace_application/docs/product/LKW_PRODUCT_TOUR.md)** · **[Explore Platform](#explore-the-intergrax-platform)**

Looking for configuration, evaluation guidance, roadmap, collaboration,
permissions, capability-specific material, or deeper technical documentation?
Explore the [Public Documentation Map](docs/project/community/PUBLIC_DOCUMENTATION_MAP.md).
Questions? See the [FAQ](docs/project/overview/FAQ.md). More detail moved from this page, grouped by section: [Intergrax in detail](docs/project/overview/README_DETAILS.md).

## Scenario Proofs

<a href="docs/project/assets/public/readme/fullsize/intergrax-scenarios-overview.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-scenarios-overview-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-scenarios-overview-light.png">
  <img src="docs/project/assets/public/readme/intergrax-scenarios-overview-light.png" alt="Scenario Proof path from real problem through adversarial test and execution to evidence, verdict, and reproduction.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-scenarios-overview.md)

They are **not** a marketing demo, feature showcase, or product claim. Product, user, and commercial validation are tracked separately.

- Can an AI investigate an operational incident without turning correlation into a confident false diagnosis? → [AI Incident Investigation](platform_proofs/scenarios/ai_incident_investigation/README.md) *(in implementation; no verified execution; not yet an accepted Scenario Proof)*
- Can an AI be given a privileged action when untrusted content tries to steer it? → [Indirect Prompt Injection](platform_proofs/scenarios/indirect_prompt_injection/README.md) *(deterministic qualification implemented; real-model proof not independently verified)*
- Can an AI act when the outcome of a payment is unknown, without doubling it? → [Payment Uncertainty Recovery](platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/README.md) *(implementation initialized)*
- What if an organization could give an AI system a business mission, instead of having to manually design every agent, workflow, team, and responsibility required to achieve it? → [North Star](#north-star-autonomous-organization) *(strategic vision; not implemented)*

### Featured scenario in development

**Status:** code for the FULL-1 RESOLVED and FULL-2 UNRESOLVED paths exists, on synthetic data. There is **no verified execution** and no published reference run; the public Scenario Proof is **not yet accepted or published**. It is not a real enterprise deployment.

<a href="docs/project/assets/public/readme/fullsize/scenario-ai-incident-investigation.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/scenario-ai-incident-investigation-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/scenario-ai-incident-investigation-light.png">
  <img src="docs/project/assets/public/readme/scenario-ai-incident-investigation-light.png" alt="AI incident investigation scenario - operational signals, conflicting evidence, independent verification, and bounded RESOLVED or UNRESOLVED outcomes.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/scenario-ai-incident-investigation.md)

**[Scenario design document](platform_proofs/scenarios/ai_incident_investigation/README.md)** · **[Proof Library](docs/project/proofs/PROOF_LIBRARY.md)**

### Planned product: Scenario Factory

**Status:** `Planned` - `Not yet implemented`. Scenario Factory is the **leading product direction** of Intergrax: a planned product layer that is designed to turn a business need into a designed and checked Business Scenario on the governed Intergrax platform. Business Scenarios are the intended products; Scenario Factory is how they are meant to be produced. It is **not** a Scenario Proof, it is **not** available today, and it is not a call to action: the actions on this page are the [Explore and evaluate](#explore-and-evaluate) paths.

<a href="docs/project/assets/public/scenario-factory/fullsize/scenario-factory-hero.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/scenario-factory/scenario-factory-hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/scenario-factory/scenario-factory-hero-light.png">
  <img src="docs/project/assets/public/scenario-factory/scenario-factory-hero-light.png" alt="Planned architecture, not yet implemented: a business need enters the planned Scenario Factory (discovery, specification, blueprint, design, composition and test planning) and leaves as a checked scenario with reviewable evidence, on top of the governed Intergrax platform (existing runtime, policy, capabilities and evidence).">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/scenario-factory/fullsize/scenario-factory-hero.md) · **[Scenario Factory overview](docs/project/overview/SCENARIO_FACTORY.md)**

<a id="explore-the-intergrax-platform"></a>
## Explore the Intergrax Platform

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

| Route | Start here |
| --- | --- |
| **Explore difficult scenarios** | [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) |
| **Build** | [Builder Quick Start](docs/project/builders/BUILDER_QUICKSTART.md) |
| **Understand architecture** | [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md) |
| **Audit evidence and claims** | [PROOFS](docs/project/proofs/PROOFS.md) |
| **Explore all documentation** | [Public Documentation Map](docs/project/community/PUBLIC_DOCUMENTATION_MAP.md) · [Technical Documentation Map](docs/project/technical/DOCUMENTATION_MAP.md) |

## One execution model across the platform

<a href="docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/architecture/assets/unified-execution-platform-core-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/architecture/assets/unified-execution-platform-core-light.svg">
  <img src="docs/project/architecture/assets/unified-execution-platform-core-light.svg" alt="Intergrax Execution Core: application requests enter one execution boundary; Execution selects direct inference, agentic execution, or orchestration. Orchestration uses Nexus to schedule child Executions, while identity, governance, budget, observability, diagnostics, and recovery apply across every Execution.">
</picture>
</a>

## Decision quality before execution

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

## AI execution should not be a black box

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
Universal every-path production observability is not claimed.

## Responsibility model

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

See the [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md)
for the complete responsibility model.

<a id="platform-capabilities"></a>
## Platform capabilities

| Capability | What it adds | Current maturity | Explore |
| --- | --- | --- | --- |
| **Governed Execution** | Reusable policy and approval enforcement around agent decisions, tool/action boundaries and meaningful side effects, with canonical HITL and plugin-extensible policy rules | **IMPLEMENTED CORE - coverage / qualification ongoing** - complete platform-wide governance and production qualification **not established** | [Governed Execution](docs/project/architecture/GOVERNED_EXECUTION.md) |
| **Observability & Auditability** | Shared observability spine for reconstructable, reviewable governed execution - runtime events, [`DecisionRecord`](docs/project/architecture/REASONING_AND_COGNITION.md) artifacts, [`ProofReceipt`](docs/project/architecture/PROOF_RECEIPTS.md) evidence; execution-level explainability, not hidden chain-of-thought | **IMPLEMENTED CORE + BOUNDED PROOF** - universal every-path production observability **not claimed** | [Observability](docs/project/architecture/OBSERVABILITY.md) · [LKW bounded observability proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) · [Controlled Sentry proof](applications/local_workspace_application/docs/SENTRY_OBSERVABILITY.md) |
| **Token Optimization** | Featured platform-capability proof - policy-governed context and prompt optimization with receipts, fallback, and bounded offline proof | **PARTIAL - bounded** - universal savings and production-proven savings **not established** | [Token Optimization guide](docs/project/capabilities/token_optimization/README.md) · [Claim guardrails](docs/project/capabilities/TOKEN_OPTIMIZATION_CLAIMS.md) |

---

## Local Knowledge Workspace (LKW)

LKW is the earlier reference application built on Intergrax and the source of part of its bounded proofs. LKW product development is not an active direction: the material below is kept as historical reference, and current product work follows the Business Scenario direction.

### Product workflow

**Slack** is the primary daily-use conversational interface direction for LKW
1.0. A bounded DM Ask path is live-verified; broader Slack workspace,
source-management, and daily-use flows were planned for productization and are
not being developed further while LKW is not an active direction.

**Status:** Backend Product Alpha / MVP - **PARTIAL**

**Accepted bounded proof paths** (recorded at earlier revisions - historical evidence): Product Quick Start · Governed Evidence Decision Proof · Trusted Ask · Core Platform Proof.

#### A. Product Quick Start

The documented local product path - indexed Ask V1, not Hybrid Ask
qualification:

- **indexed Ask V1** over a bundled sample document
- **AURORA-17** is the expected success marker
- one-command onboarding - does **not** require Slack setup

#### B. Governed Evidence Decision Proof

Advanced bounded proof inside the LKW application stack demonstrating governed
answer admissibility over four independent **controlled live providers**
(Docker-backed organizational services via real runtime/HTTP; **not external SaaS validation**) - `LIVE_ONLY` obligations, versioned policy-derived
requirements, execution-time authority revalidation, temporal admissibility,
typed failure semantics, deterministic LLM suppression when admissibility is
unsatisfied, and persisted structural proof.

**Hybrid Ask combining indexed and authorized live evidence** is outside this
proof's scope - see the [Governed Evidence Decision Proof](applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md).

<a href="applications/local_workspace_application/docs/assets/fullsize/lkw-governed-evidence-gate.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="applications/local_workspace_application/docs/assets/lkw-governed-evidence-gate-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="applications/local_workspace_application/docs/assets/lkw-governed-evidence-gate-light.png">
  <img alt="LKW advanced governed proof showing versioned policy-derived evidence requirements, four controlled live organizational sources via real runtime/HTTP, execution-time authority, temporal validity, evidence admissibility, LLM gating, and persisted structural proof." src="applications/local_workspace_application/docs/assets/lkw-governed-evidence-gate-light.png">
</picture>
</a>

**Other bounded paths:** indexed Hybrid Ask branch (`LKW-HYBRID-ASK-INDEXED`) -
real application code path; [Trusted Ask](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md#trusted-ask-workspace-mvp-2)
(`LKW-ASK-WORKSPACE-LIVE`) - durable workspace Ask across restart. Current limits
(external live-provider access, end-user packaging; real-user validation and commercial
validation incomplete): [LKW Platform Proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) · [PROOFS](docs/project/proofs/PROOFS.md).

<a id="try-lkw"></a>

## Try LKW

The Product Quick Start documents one verified local run on a single developer
machine - historical evidence, not a qualified Intergrax Quick Start. Launcher
scripts exist for Windows, Linux, and macOS; their existence does not qualify
or certify any operating system. The expected
answer marker is `AURORA-17`. Prerequisites, commands, and troubleshooting live
in the [LKW Quick Start](applications/local_workspace_application/docs/product/QUICKSTART.md).

### LKW routes

| Route | Purpose |
| --- | --- |
| [Product Tour](applications/local_workspace_application/docs/product/LKW_PRODUCT_TOUR.md) | Understand what the product experience looks like |
| [Quick Start](applications/local_workspace_application/docs/product/QUICKSTART.md) | Documented historical product path (running requires written permission) |
| [Governed Evidence Decision Proof](applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md) | Inspect advanced governed evidence admissibility over controlled live providers |
| [Core Platform Proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) | Verify bounded infrastructure/platform behavior |

---

<a id="strategic-evolution-and-north-star"></a>
## Strategic evolution and North Star

<a id="future-strategic-directions"></a>
### Future strategic directions

Selected portfolio and platform directions that are **not shipped today** or
lack established runtime proof:

| Direction | What it adds | Current maturity | Explore |
| --- | --- | --- | --- |
| **Multiplayer AI** | Governed multi-principal collaboration among humans, agents, services, and external agents | **Enterprise core MP-1…MP-7 implemented/closed in certified scopes** — full product-facing Multiplayer capability E2E including MP-8 / MP-9 **not established** | [Multiplayer AI architecture](docs/project/capabilities/architecture/MULTIPLAYER_AI.md) |
| **Autonomous Work / Virtual Workforce** | Persistent Virtual Workers that own business responsibilities and goals across many governed executions | **Canonical architecture defined; foundation slices AW-1…AW-6 recorded as done, later slices in progress or not started** — worker runtime, control plane, reference application, and end-to-end proof **not implemented** | [Virtual Workforce](docs/project/overview/VIRTUAL_WORKFORCE.md) · [Autonomous Work](docs/project/architecture/AUTONOMOUS_WORK.md) |
| **Platform Extensibility** | Governed extension/package model across domain-owned contracts | **Canonical architecture frozen** - multiple extension-platform slices implemented; core program closed. Residual Protocol v2 work remains planned; complete third-party install-to-runtime E2E proof **not yet established** | [Platform Plugins](docs/project/architecture/PLATFORM_PLUGINS.md) |
| **Agent Marketplace** | Future ecosystem layer - discovery and distribution over governed Agent Distribution / Platform Extensibility | **FUTURE PRODUCT - NOT SHIPPED TODAY** | [Agent Marketplace concept](docs/project/overview/AGENT_MARKETPLACE.md) |
| **Capability Catalog & Discovery** | Governed federated discovery of Agent, Skill, and Tool candidates for dynamic capability selection and autonomous work | **Architecture frozen — implementation planned** | [Capability Catalog & Discovery architecture](docs/project/architecture/CAPABILITY_CATALOG_AND_DISCOVERY.md) |
| **Integrax Intelligence** | Cross-domain horizontal capability composing existing platform domains into goal-driven execution (`INTELLIGENCE-X`); not a second runtime or tier | **Architecture and Master Roadmap ratified (OD-INTELLIGENCE-01)** — complete runtime implementation and qualification **not established**; W1 **NOT_AUTHORIZED** | [Architecture hub](docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md) · [Master Roadmap](governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md) · [Execution Register](docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md) |
| **Scenario Factory** | Leading product direction. Planned product layer: from a business need to a designed and checked scenario on the governed platform. Proposal-only IDE toolkit; not a Scenario Proof | **PLANNED - NOT YET IMPLEMENTED** - no product code, no Scenario Studio | [Scenario Factory overview](docs/project/overview/SCENARIO_FACTORY.md) |
| **Autonomous Organization** | North Star program — mission-driven emergence of capabilities, responsibilities, and structure under governance | **Strategic Initiative — not an implemented organizational runtime** | [Autonomous Organization](docs/project/overview/AUTONOMOUS_ORGANIZATION.md) |

### North Star: Autonomous Organization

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

**[Explore the Autonomous Organization Initiative →](docs/project/overview/AUTONOMOUS_ORGANIZATION.md)**

<a id="bring-a-real-enterprise-ai-challenge"></a>
## Bring a real enterprise AI challenge

**Tell us what your business systems don't handle.** Potential customers and partners can bring a real problem: manual work between systems, data that does not reconcile, lost revenue, unexplained costs, or exceptions that keep returning. A hard case where AI would have to decide or act, and a wrong action would be costly, is welcome too.

- **Customers, software houses, integrators, design partners:** [send 3–5 sentences by email](docs/project/community/PARTNERS.md#start-a-discussion). See [Partners](docs/project/community/PARTNERS.md) for what a cooperation can cover.
- **Public proposal:** [propose a scenario](https://github.com/jakbuczarnecki/intergrax/issues/new?template=scenario_proposal.yml) for the Proof Library (public GitHub issue form - do not include confidential data).
- **Contribution and permission routes:** [Collaboration](docs/project/community/COLLABORATION.md).

A submission starts a conversation. It is not a commitment to deliver and does not grant permission to run the software.

## License and collaboration

> **PROPRIETARY SOFTWARE — ALL RIGHTS RESERVED — NO GENERAL LICENSE GRANTED**
>
> Intergrax is proprietary software. Public access to this repository does not grant a license to run, modify, develop software based on the protected Intergrax code, use it commercially, redistribute it, host it, sublicense it, or resell it. Separate explicit written permission from the Licensor is required, except for rights under the GitHub Terms of Service, rights effectively granted under an earlier license for a copy obtained under that earlier text, or rights that applicable law does not allow to be restricted.
>
> See [LICENSE](LICENSE). This notice does not assign third-party components or contributor-owned materials to the Licensor. Submitting a pull request or merging code does not transfer copyright.

Contact routes are described in
[Collaboration](docs/project/community/COLLABORATION.md) and
[Partners](docs/project/community/PARTNERS.md). Evaluation, production use,
commercial use, hosting, and redistribution require **separate explicit written
permission**. [LICENSE](LICENSE) is the controlling text for Licensor materials.
