<!--
© Artur Czarnecki. All rights reserved.
Intergrax is proprietary, source-visible software. No general use license is granted.
See LICENSE. This notice does not claim ownership of third-party or contributor-owned materials.
-->

# Intergrax in detail

Detail moved from the [README](../../../README.md), grouped by its sections.

## Mission and direction

| Question | Short answer |
| --- | --- |
| **What is it?** | A governed foundation for AI that decides and acts inside organizations - reusable mechanisms for policy, authority, evidence, execution, and recovery beneath specialized AI products. |
| **For whom?** | Enterprise architects, engineering leaders, and AI product teams who need AI to do real work they can review and defend. |
| **What problem?** | When AI acts, a wrong output can become an incident, a payment, a data change, or a decision someone must later justify. |
| **What value?** | The aim: AI that can be trusted with more responsibility, because what it may do, on which evidence, and under whose authority is enforced and recorded. This value is a hypothesis under test, not a measured result. |
| **Where is it heading?** | Toward the [North Star: Autonomous Organization](../../../README.md#north-star-autonomous-organization) - an organization gives AI a mission, and AI organizes the work to pursue it, under governance. |
| **Where to learn more?** | [Why Intergrax](WHY_INTERGRAX.md) · [Proof Library](../proofs/PROOF_LIBRARY.md) · [Architecture](../../../README.md#explore-the-intergrax-platform) · [FAQ](FAQ.md) |

**How AI responsibility is expected to grow:** Assistants → Task agents →
Complex problem solving → Persistent responsibilities → Mission-driven,
self-organizing organizations.

| Stage | What it means | Where Intergrax is |
| --- | --- | --- |
| Assistants and task agents | AI answers questions and performs bounded tasks | Governed foundations for this exist today, within stated scopes |
| Complex problem solving | AI works through difficult problems with conflicting evidence and side effects | Tested scenario by scenario; most scenarios are still in implementation or design |
| Persistent responsibilities | Virtual Workers own goals across many executions | Architecture defined; worker runtime and product **not implemented** |
| Mission-driven organizations | AI organizes capabilities and responsibilities around a mission | **North Star** - a long-term direction, not a product |

## Business problems Intergrax is working on

When an AI system acts inside an organization, its mistakes can change records,
trigger work, and affect people directly - on top of the harm a wrong answer can
already cause.
These are concrete problems Intergrax is working on. The scenarios are synthetic
test designs, not customer deployments, and their status differs.

The wider frozen portfolio records 34 selected enterprise problems - from
cross-tenant isolation and deceptive human approval to regional outage recovery.
They are problems selected for future scenario design, not 34 finished scenario
designs, and most of them are not yet implemented. See the
[Enterprise E2E Scenario Catalog](../maintainers/plans/ENTERPRISE_E2E_SCENARIO_CATALOG.md) for the
selection and the [Proof Library](../proofs/PROOF_LIBRARY.md) for what is published.

**Have a problem like these?** [Bring a real enterprise AI challenge](../../../README.md#bring-a-real-enterprise-ai-challenge).

## Why Intergrax

**Product owns meaning; platform owns enforcement.**

Building an impressive AI demo is easier than operating a controlled AI
application that a team can review and trust. Teams repeatedly rebuild
knowledge access, policy, integrations, approvals, and evidence foundations
around each product.

Intergrax centralizes those mechanisms - knowledge, actions, approvals,
integrations, recovery, and reviewable evidence - so product teams can focus on
the specialized workflow. Read [Why Intergrax](WHY_INTERGRAX.md)
for the category, problem, and fit.

Intergrax does not start from a feature list. It starts from a difficult problem
and asks whether the system can survive it:

```text
Real problem → Scenario → Platform gap → Reusable capability → Proof
```

## Where Intergrax stands today

Intergrax is **proprietary** and under **active R&D**. Today it builds and
verifies foundations; it is **not** an autonomous organization and does not
claim to be one.

## Explore and evaluate

**Documented bounded proofs you can inspect** (each has a narrow scope; reading needs no permission, running does):

| Proof | What it shows | Limits |
| --- | --- | --- |
| [Governed Evidence Decision Proof](../../../applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md) | Governed answer admissibility over four controlled live providers | Historical evidence inside the LKW stack; not external SaaS validation; Hybrid Ask is outside its scope |
| [Trusted Ask](../../../applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md#trusted-ask-workspace-mvp-2) | Durable workspace Ask across restart | Historical evidence; not real-user or commercial validation |
| [Core Platform Proof](../../../applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) | Startup and readiness, durable knowledge and execution, background processing, watched-folder indexing | Historical evidence; not production readiness |
| [Token Optimization](../capabilities/token_optimization/README.md) | Policy-governed context and prompt optimization with receipts and fallback | Bounded offline proof; universal or production-proven savings **not established** |

Three useful ways to explore Intergrax - each answers a different question. The visual maps **Scenario Proofs**, **Products**, and **Platform**.

## Scenario Proofs

**Scenario Proof Library**

Intergrax is easier to understand by following how it is tested against difficult problems - not by reading feature lists.

Scenario Proofs start where AI systems can fail: conflicting evidence, stale information, unsafe actions, crash after an external side effect, missing required evidence, or false confident diagnosis.

Each accepted Scenario Proof exposes: problem → failure risk → adversarial scenario → execution → evidence → verdict → reproduction.

Scenario Proofs are how Intergrax intends to show the same governed mechanisms surviving different bounded problems - observable evidence of reuse, not just a claim of reuse.

**Questions Intergrax is built to answer**

**[Explore Proof Library](../proofs/PROOF_LIBRARY.md)** · **[Propose a Scenario](https://github.com/jakbuczarnecki/intergrax/issues/new?template=scenario_proposal.yml)**

**AI Incident Investigation with Independent Verification**

> Can an AI investigate an operational incident without turning correlation into a confident false diagnosis?

A wrong root cause sends people to fix the wrong thing. Initial production signals make workload overload plausible - but evidence is conflicting, stale, and incomplete. Independent verification must challenge unsupported causality, gather targeted evidence to distinguish competing hypotheses, and produce a bounded **RESOLVED** or honest **UNRESOLVED** outcome.

## Explore the Intergrax Platform

**What is Intergrax built from?** The platform is organized into human-readable
areas below. Each area links to canonical **domain architecture** documents -
the public entry points for *what* a subsystem should do. For cross-layer
capabilities, see [Platform capabilities](../../../README.md#platform-capabilities) and
[Future strategic directions](../../../README.md#future-strategic-directions).
For deep engineering registers, use architecture **satellites** (on demand via the
[Technical Documentation Map](../technical/DOCUMENTATION_MAP.md)) -
not as a first-contact route.

Full technical domain index:
[runtime architecture hub](../architecture/intergrax_runtime_architecture.md).
Project-level mental model:
[Architecture Overview](../architecture/ARCHITECTURE_OVERVIEW.md).

## One execution model across the platform

Intergrax uses one execution model across the platform: the **Execution Engine** is
the sole legal execution authority. Workloads may be direct inference, autonomous
agent execution, or orchestration (with **Nexus** as the private orchestration
implementation) for child Executions — without forcing every request through the
same orchestration machinery. Execution is the common governed unit; identity,
authority, budgets, observability, diagnostics, and recovery stay correlated across
the execution tree.

[Explore the Unified Execution Architecture](../architecture/UNIFIED_EXECUTION_ARCHITECTURE.md)

The **Execution Engine** core is **frozen** enterprise execution authority; linked
domain documents distinguish certified core semantics from bounded adoption gaps on
specific consumer paths.

## Decision quality before execution

Intergrax does not have to treat the first model output as the final decision.
A governed run can treat model output as a **candidate**, run **verification**,
surface **disagreement**, apply bounded **revision**, and reach an **authoritative
outcome** — separate from **execution authorization** and **Execution-controlled**
work (including orchestration side effects when an orchestration strategy is selected).

## AI execution should not be a black box

Meaningful AI execution should be reconstructable, reviewable, and attributable.
Intergrax is designed so important actions do not disappear inside an opaque agent loop.

[Observability](../architecture/OBSERVABILITY.md) ·
[Reasoning / DecisionRecord](../architecture/REASONING_AND_COGNITION.md) ·
[Proof Receipts](../architecture/PROOF_RECEIPTS.md)

**Bounded evidence (historical):** Inspect the LKW observability proof, including independently inspectable Elasticsearch/Kibana records, controlled Sentry problem signals, and persisted execution evidence.
[LKW bounded observability proof](../../../applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md) · [Controlled Sentry proof](../../../applications/local_workspace_application/docs/SENTRY_OBSERVABILITY.md)

## Platform capabilities

Compact index of implemented and boundedly proven platform capabilities. Status is
capability-specific; see linked architecture and proof routes for detail.

## Local Knowledge Workspace (LKW)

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

[Read the Product Quick Start (historical run record)](../../../applications/local_workspace_application/docs/product/QUICKSTART.md)

## Try LKW

Running it requires prior written permission from the Licensor - see the notice in the [LKW Quick Start](../../../applications/local_workspace_application/docs/product/QUICKSTART.md) and [LICENSE](../../../LICENSE).

**Core Platform Proof** is separate from Product Quick Start and Trusted Ask: a
platform-level bounded proof covering startup/readiness, durable knowledge and
execution, background processing, persisted reviewable evidence, hosting/recovery,
and watched-folder indexing - not production readiness, commercial validation,
or provider-wide qualification.

**Proof families:** Product evaluation (`LKW-PRODUCT-QUICKSTART-*`), Core platform (`LKW-BACKGROUND-TASK`, `LKW-HOSTING`, `LKW-FILE-WATCHER`), Indexed Hybrid Ask (`LKW-HYBRID-ASK-INDEXED`), Trusted Ask (`LKW-ASK-WORKSPACE-LIVE`), Governed Evidence Decision Proof (`advanced_flagship_proof`).

## Strategic evolution and North Star

Where Intergrax is heading, kept apart from what exists today. Nothing in this section is a shipped product.

What if an AI platform could organize capabilities, responsibilities, and resources around a mission — instead of requiring the organization to be designed upfront?

**Today**, Intergrax provides governed execution foundations. **Next**, real enterprise scenarios expose missing organizational capabilities. **Then**, those capabilities become reusable platform mechanisms. **North Star**: a governed self-organizing virtual organization — explored honestly as a long-term direction, not a shipped product.

The program is designed to advance through a portfolio of 10 organizational scenarios (VO-S01–VO-S10); they are designs for future work, not implemented scenarios or accepted Scenario Proofs.

## Bring a real enterprise AI challenge

Submitted problems are considered under Scenario Proof-first development.
Submitting a problem is not a commitment to implement it, to run a pilot, or
to make anything commercially available, and evaluating Intergrax still
requires written permission.
