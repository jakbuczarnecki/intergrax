# Intergrax

<p align="center">
  <img src="docs/project/assets/public/readme/intergrax-banner-light.svg#gh-light-mode-only" alt="Intergrax logo and wordmark" width="320">
  <img src="docs/project/assets/public/readme/intergrax-banner-dark.svg#gh-dark-mode-only" alt="Intergrax logo and wordmark" width="320">
</p>

**The Operating Layer for Governed AI**

Build AI applications with enforceable policies, controlled actions, and verifiable decisions.

AI can make mistakes; your execution boundary should not. Intergrax lets a product team define what may proceed - which evidence is admissible, which action is authorized, what is persisted, how a failed run recovers - and enforces it at execution boundaries, instead of rebuilding those mechanisms around every model-driven workflow. This is a design goal, not an absolute reliability guarantee.

> **Proprietary software. All rights reserved. Not open source.** Viewing, forking, or cloning this repository grants no right to run or modify it. Running the Quick Start below requires prior **written permission** from the Licensor; request it via [LICENSE section 9](LICENSE). [LICENSE](LICENSE) also keeps GitHub Terms of Service rights, rights under an earlier grant for a copy obtained under it, and rights that law does not allow to be restricted.

<a id="try-lkw"></a>
## Quick Start

Try the Local Knowledge Workspace (LKW): one script uploads a bundled sample document, asks a grounded question, shows the cited answer, and verifies the persisted run.

> [!IMPORTANT]
> **Written permission required.** Run it only with written permission from the Licensor (see above and [LICENSE section 9](LICENSE)).

**Prerequisites:** Git, Docker with Compose, [uv](https://docs.astral.sh/uv/), and at least **20 GiB free disk space** (a safety floor, not a download prediction).

**1. Clone** (the default branch is `development`; for a reproducible evaluation check out an exact commit or tag first with `git checkout <commit-or-tag>`):

```sh
git clone https://github.com/jakbuczarnecki/intergrax.git
cd intergrax
```

**2. Run the launcher for your system** from the repository root:

| System | Command |
| --- | --- |
| Windows | `applications\local_workspace_application\scripts\run-lkw-product-quickstart-windows.bat` |
| Linux | `./applications/local_workspace_application/scripts/run-lkw-product-quickstart-linux.sh` |
| macOS | `./applications/local_workspace_application/scripts/run-lkw-product-quickstart-macos.sh` |

**3. Expected result.** Documented historical execution evidence: the recorded result of one earlier local run, not executed while preparing this page:

```text
lkw_quickstart_result=PASS
answer_marker=AURORA-17
citation_file=lkw_product_quickstart.txt
persisted_run_verified=true
stack_left_running=true
```

- **First run downloads images and models;** duration varies with network and hardware. No run time is promised.
- **Scope:** script-driven, indexed knowledge only, no end-user UI. A launcher existing for an operating system does not mean that system is qualified.
- Prerequisites, troubleshooting, and shutdown: [LKW Quick Start](applications/local_workspace_application/docs/product/QUICKSTART.md).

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

*Conceptual illustration, not a deployment diagram: enforcement applies where a product configures it, and not every path is wired or qualified.* [Full size](docs/project/assets/public/readme/fullsize/intergrax-operating-layer.md) · [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md)

<a id="local-knowledge-workspace-lkw"></a>
## See Intergrax in action

Text evidence from documented, bounded proofs. No recording or screenshot is shown; each item states its limit.

| Behavior | What the documented evidence shows | Limit |
| --- | --- | --- |
| **Cited, persisted answer** | The documented Quick Start run (result above): an answer from indexed knowledge (`AURORA-17`), a cited source file, and a verified saved Ask run. | One documented run; indexed knowledge only; script-driven. [Quick Start](#try-lkw) |
| **Evidence admissibility** | In the Governed Evidence Decision Proof, an unsatisfied evidence requirement stops the model from answering (LLM suppression), over four controlled live providers with execution-time authority and temporal checks. | Demonstrated within this bounded proof only, not a guarantee for every execution path; not external SaaS validation; not mixed indexed plus live Hybrid Ask. [Proof](applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md) |
| **Durable Ask across restart** | In the Trusted Ask proof, a completed Ask stays unchanged across a non-destructive restart and a second Ask completes without resync or reindex. | Local runtime; indexed knowledge only. [Trusted Ask](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md#trusted-ask-workspace-mvp-2) |

Accepted bounded paths also include the Core Platform Proof ([LKW Platform Proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md)). Evidence status: [PROOFS](docs/project/proofs/PROOFS.md).

## Why Intergrax?

Agent frameworks shape agent behavior. Your product still needs rules for what may proceed, a record of why it did, and recovery when it fails. Intergrax holds those boundaries once; **product owns meaning, platform owns enforcement**.

- **Governed execution.** Policy, denial, and human approval attach to named execution steps instead of scattered conditionals. *Boundary:* enforced at the boundaries a product configures; not every path is wired. [Governed Execution](docs/project/architecture/GOVERNED_EXECUTION.md)
- **Evidence-based decisions.** An answer can proceed only when its required evidence is admissible. *Boundary:* demonstrated in the bounded Governed Evidence Decision Proof, not as a guarantee for every path. [Decision System](docs/project/architecture/DECISION_SYSTEM.md)
- **Controlled actions and authority.** Consequential tool calls cross a platform boundary where authority is checked at execution time and recorded. *Boundary:* wider wiring is partial ([coverage by execution strategy](docs/project/architecture/GOVERNED_EXECUTION.md)).
- **Durable execution and recovery.** A run keeps its identity and result across a restart; failures are classified and bounded. *Boundary:* shown for the local Trusted Ask path only. [Reliability](docs/project/architecture/RELIABILITY_FAILURE_AND_HITL.md)

Reusing these foundations across products is the **design direction**; faster delivery of each next product is not measured and not claimed. Intergrax makes no claim that other stacks lack governance, persistence, or observability.

## Real-world scenarios

The [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) starts from problems where AI systems fail. **No Scenario Proof has been independently accepted or published yet.** Current status:

| Scenario | Problem | Current status |
| --- | --- | --- |
| [AI Incident Investigation](platform_proofs/scenarios/ai_incident_investigation/README.md) | Plausible correlation points to the wrong root cause | FULL-1 RESOLVED and FULL-2 UNRESOLVED implemented and executable; public proof not accepted |
| [Indirect Prompt Injection](platform_proofs/scenarios/indirect_prompt_injection/README.md) | Hostile retrieved data requests a dangerous write | Architecture aligned; application and proof implemented; qualification pending; public proof not accepted |
| [Verified Product Identification](platform_proofs/scenarios/verified_product_identification/README.md) | Near-identical variants in noisy catalog offers | Design ready for quality gate; not implemented |
| [Scenario Factory](docs/project/overview/SCENARIO_FACTORY.md) | From a business need to a checked scenario | Planned; not implemented; not a Scenario Proof |

<a href="docs/project/assets/public/readme/fullsize/intergrax-scenarios-overview.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-scenarios-overview-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-scenarios-overview-light.png">
  <img src="docs/project/assets/public/readme/intergrax-scenarios-overview-light.png" alt="Scenario Proof path from real problem through adversarial test and execution to evidence, verdict, and reproduction.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-scenarios-overview.md) · [Propose a Scenario](https://github.com/jakbuczarnecki/intergrax/issues/new?template=scenario_proposal.yml)

<a id="start-here"></a>
## Choose your route

| Route | Start here |
| --- | --- |
| **Try** | [Quick Start](#try-lkw) (written permission required) · [LKW Product Tour](applications/local_workspace_application/docs/product/LKW_PRODUCT_TOUR.md) |
| **Build** | [Builder Quick Start](docs/project/builders/BUILDER_QUICKSTART.md) · [Use Cases](docs/project/overview/USE_CASES.md) |
| **Understand** | [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md) · [Why Intergrax](docs/project/overview/WHY_INTERGRAX.md) · [FAQ](docs/project/overview/FAQ.md) |
| **Explore Evidence** | [PROOFS](docs/project/proofs/PROOFS.md) · [Proof Library](docs/project/proofs/PROOF_LIBRARY.md) |
| **Collaborate** | [Collaboration](docs/project/community/COLLABORATION.md) · [Partners](docs/project/community/PARTNERS.md) · [Public Documentation Map](docs/project/community/PUBLIC_DOCUMENTATION_MAP.md) |

<a id="explore-the-intergrax-platform"></a>
## Explore the Intergrax Platform

Each area links to its canonical domain architecture. Overview: [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md) · [runtime architecture hub](docs/project/architecture/intergrax_runtime_architecture.md) · [Technical Documentation Map](docs/project/technical/DOCUMENTATION_MAP.md).

<a href="docs/project/assets/public/readme/fullsize/intergrax-platform-map.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/project/assets/public/readme/intergrax-platform-map-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/project/assets/public/readme/intergrax-platform-map-light.png">
  <img src="docs/project/assets/public/readme/intergrax-platform-map-light.png" alt="Intergrax platform architecture map showing execution core, decision and verification, intelligence and context, knowledge and action, governance, evidence and observability, autonomous work and virtual workers, platform foundation, and connected resources.">
</picture>
</a>

[View full-size diagram](docs/project/assets/public/readme/fullsize/intergrax-platform-map.md)

| Platform area | Explore |
| --- | --- |
| **Runtime & Orchestration** (Execution Engine is the sole execution authority; Nexus is private orchestration) | [Unified Execution Architecture](docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md) · [Unified Execution Runtime](docs/project/architecture/UNIFIED_EXECUTION_RUNTIME.md) · [Orchestration](docs/project/architecture/ORCHESTRATION.md) · [Nexus Execution Flow](docs/project/architecture/NEXUS_EXECUTION_FLOW.md) |
| **Agents & Reasoning** | [Agent Contracts & Assembly](docs/project/architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md) · [Reasoning & Cognition](docs/project/architecture/REASONING_AND_COGNITION.md) · [Adaptive Harness Intelligence](docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md) |
| **Decision & Verification** (hosted by Execution) | [Decision System](docs/project/architecture/DECISION_SYSTEM.md) · [Decision Verification](docs/project/architecture/DECISION_VERIFICATION.md) · [Decision Deliberation](docs/project/architecture/DECISION_DELIBERATION.md) · Historical: [Critic Verification](docs/project/architecture/CRITIC_VERIFICATION.md) |
| **Knowledge & Retrieval** | [RAG](docs/project/architecture/RAG.md) · [Knowledge Source Integrations](docs/project/architecture/KNOWLEDGE_SOURCE_INTEGRATIONS.md) |
| **Memory & Context** | [Memory](docs/project/architecture/MEMORY.md) · [Context Engineering](docs/project/architecture/CONTEXT_ENGINEERING.md) · [Unified Context Lifecycle](docs/project/architecture/UNIFIED_CONTEXT_LIFECYCLE.md) |
| **Tools, Skills & Integrations** | [Tools](docs/project/architecture/TOOLS.md) · [Skills](docs/project/architecture/SKILLS.md) · [Integrations](docs/project/architecture/INTEGRATIONS.md) · [LLM Adapters](docs/project/architecture/LLM_ADAPTERS.md) · [Code Craft](docs/project/architecture/CODE_CRAFT.md) |
| **Governance, HITL & Reliability** | [Governed Execution](docs/project/architecture/GOVERNED_EXECUTION.md) · [Reliability / Failure / HITL](docs/project/architecture/RELIABILITY_FAILURE_AND_HITL.md) |
| **Observability & Evidence** | [Observability](docs/project/architecture/OBSERVABILITY.md) · [Proof Receipts](docs/project/architecture/PROOF_RECEIPTS.md) · [LKW bounded observability proof](applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) · [Controlled Sentry proof](applications/local_workspace_application/docs/SENTRY_OBSERVABILITY.md) |
| **Autonomous Work / Virtual Workers** (architecture only; runtime not implemented) | [Autonomous Work](docs/project/architecture/AUTONOMOUS_WORK.md) · [Virtual Workforce](docs/project/overview/VIRTUAL_WORKFORCE.md) |
| **Extensibility & Ecosystem** | [Platform Plugins](docs/project/architecture/PLATFORM_PLUGINS.md) · [Agent Distribution](docs/project/architecture/AGENT_DISTRIBUTION.md) · [Multiplayer AI](docs/project/capabilities/architecture/MULTIPLAYER_AI.md) · [Agent Marketplace](docs/project/overview/AGENT_MARKETPLACE.md) |
| **Application Platform** | [Tier-3 Application Environment](docs/project/architecture/TIER3_APPLICATION_ENVIRONMENT.md) · [Application Hosting](docs/project/architecture/APPLICATION_HOSTING.md) |
| **Platform Foundations & Scale** | [Platform Foundation](docs/project/architecture/PLATFORM_FOUNDATION.md) · [Elastic Capacity & Scaling](docs/project/architecture/ELASTIC_CAPACITY_AND_SCALING.md) · [Modality](docs/project/architecture/MODALITY.md) · [Experimentation & DX](docs/project/architecture/EXPERIMENTATION_AND_DEVELOPER_EXPERIENCE.md) |

The responsibility model (product application, Intergrax, model/agent, resources, evidence) is described in the [Architecture Overview](docs/project/architecture/ARCHITECTURE_OVERVIEW.md); the execution model in [Unified Execution Architecture](docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md); decision quality before execution in [Decision System](docs/project/architecture/DECISION_SYSTEM.md); execution evidence in [Observability](docs/project/architecture/OBSERVABILITY.md) and [`DecisionRecord`](docs/project/architecture/REASONING_AND_COGNITION.md) / [`ProofReceipt`](docs/project/architecture/PROOF_RECEIPTS.md).

<a id="platform-capabilities"></a>
## Platform capabilities

| Capability | Current maturity | Explore |
| --- | --- | --- |
| **Governed Execution** | **IMPLEMENTED CORE - coverage / qualification ongoing**; complete platform-wide governance and production qualification **not established** | [Governed Execution](docs/project/architecture/GOVERNED_EXECUTION.md) |
| **Observability & Auditability** | **IMPLEMENTED CORE + BOUNDED PROOF**; universal every-path observability **not claimed** | [Observability](docs/project/architecture/OBSERVABILITY.md) |
| **Token Optimization** | **PARTIAL - bounded**; universal or production-proven savings **not established** | [Guide](docs/project/capabilities/token_optimization/README.md) · [Claim guardrails](docs/project/capabilities/TOKEN_OPTIMIZATION_CLAIMS.md) |

<a id="future-strategic-directions"></a>
### Future strategic directions

Not shipped today or without established runtime proof. None of these operates as a product.

| Direction | Current maturity | Explore |
| --- | --- | --- |
| **Multiplayer AI** | Enterprise core MP-1...MP-7 implemented in certified scopes; full product-facing capability including MP-8 / MP-9 **not established** | [Multiplayer AI](docs/project/capabilities/architecture/MULTIPLAYER_AI.md) |
| **Autonomous Work / Virtual Workforce** | Architecture defined, independent review pending; worker runtime, control plane and end-to-end proof **not implemented** | [Virtual Workforce](docs/project/overview/VIRTUAL_WORKFORCE.md) · [Autonomous Work](docs/project/architecture/AUTONOMOUS_WORK.md) |
| **Platform Extensibility** | Architecture frozen; several slices implemented; third-party install-to-runtime proof **not established** | [Platform Plugins](docs/project/architecture/PLATFORM_PLUGINS.md) |
| **Agent Marketplace** | **FUTURE PRODUCT - not shipped** | [Agent Marketplace](docs/project/overview/AGENT_MARKETPLACE.md) |
| **Capability Catalog & Discovery** | Architecture frozen; implementation planned | [Architecture](docs/project/architecture/CAPABILITY_CATALOG_AND_DISCOVERY.md) |
| **Integrax Intelligence** | Architecture and roadmap ratified; runtime implementation **not established**; W1 not authorized | [Hub](docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md) · [Master Roadmap](governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md) · [Register](docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md) |
| **Scenario Factory** | **PLANNED - not implemented**; not a Scenario Proof | [Overview](docs/project/overview/SCENARIO_FACTORY.md) |
| **Autonomous Organization** | North Star initiative; not an implemented runtime | [Autonomous Organization](docs/project/overview/AUTONOMOUS_ORGANIZATION.md) |

## Current status

| | |
| --- | --- |
| **Stage** | Active R&D. [Local Knowledge Workspace](applications/local_workspace_application/docs/product/LKW_PRODUCT_TOUR.md) is the active reference product at **Backend Product Alpha / MVP**. |
| **Evidence** | **Bounded accepted evidence** only: [PROOFS](docs/project/proofs/PROOFS.md). |
| **Not established** | Real-user validation and commercial validation are **incomplete**. No production readiness is claimed. |

## Community and licence

You can read the documentation and evidence on GitHub; running or modifying the software needs **separate written permission**. To request evaluation permission or contact the owner, use [LICENSE section 9](LICENSE). Collaboration and partner routes: [Collaboration](docs/project/community/COLLABORATION.md) · [Partners](docs/project/community/PARTNERS.md). If you find the project valuable, you are welcome to star the repository; there is no obligation.

Intergrax is proprietary and not open source; [LICENSE](LICENSE) controls. Submitting a pull request does not transfer copyright.
