<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# INTELLIGENCE-X — canonical product roadmap

This is the entry point for **what** INTELLIGENCE-X must deliver. It grants no authority, prescribes no way of working (the execution environment does) and records no progress (the [execution register](../../../capabilities/plan/INTEGRAX_INTELLIGENCE.md) does). Publishing it opens no gate, closes no package and changes no Operator decision.

| Companion | Answers |
|---|---|
| [Requirement trace](INTELLIGENCE_X_REQUIREMENT_TRACE.md) | Where every requirement came from and which result carries it |
| [Acceptance criteria](INTELLIGENCE_X_ACCEPTANCE_CRITERIA.md) | What must be shown to accept results, gates and the program |
| [Source reconciliation](INTELLIGENCE_X_SOURCE_RECONCILIATION.md) | Which sources are active, historical, superseded or unresolved |
| [Execution register](../../../capabilities/plan/INTEGRAX_INTELLIGENCE.md) | Current status and evidence |

## 1. End product goal

Intergrax products and agents give the platform a business goal with acceptance criteria and limits, and receive a **verified outcome** — or an explicit partial, failed or blocked result — from one shared, governed, goal-directed execution behavior. The platform understands the goal, selects authorized capabilities, forms and coordinates agents, executes, detects failure, revises strategy, recovers, and verifies the result with minimal routine human intervention. Success is verified outcomes per unit of time, cost and human intervention; not architecture size, number of agents or test counts.

Strategic order: Enterprise Foundation → Integrax Intelligence → product ecosystem. Scenario Factory is the first product consumer.

## 2. Scope

**In scope:** the twelve pillars II-01..II-12 (goal, planning, reasoning, team, collaboration, tool, context, recovery, verification, adaptive, experience, resource) and the seven operational requirement groups II-OPR-01..07, integrated into existing owners; the consumption contract; its qualification and scoped consumer readiness.

**Out of scope:** a second Nexus, execution engine, scheduler, tool runtime, budget ledger, memory store or control plane; a new physical tier or an `intergrax/intelligence/` monolith; model-weight training or uncontrolled self-modification; rebuilding Scenario Factory, SEF-X or Virtual Workforce; unrestricted production readiness; live provider or environment admission (PROD-Q, Path B); expansion of ARCH-FREEZE or Enterprise Campaign scope.

The orchestration of agents **inside the Intergrax product** is a product requirement here. The orchestration of developer agents that build it is not part of this roadmap.

## 3. Architectural invariants

| ID | Invariant | Mandatory behavior |
|---|---|---|
| II-INV-01 | Goal First | Accepted objective and criteria govern execution; plans are revisable means |
| II-INV-02 | Single Execution Authority | Every effectful operation and child execution passes canonical admission |
| II-INV-03 | Adaptive Planning | Revisions are typed, validated, versioned, evidence-bound; valid work is preserved |
| II-INV-04 | Governed Autonomy | No inferred authorization, privilege escalation or HITL bypass |
| II-INV-05 | Dynamic Collaboration | Teams adapt through canonical topology and communication, within scope |
| II-INV-06 | Evidence-Based Decisions | Structured decisions with references and reasons; untrusted text is not authority |
| II-INV-07 | Outcome Verification | Success needs acceptance evidence beyond the executor's declaration |
| II-INV-08 | Recovery Before Escalation | Try authorized alternatives; never blindly repeat an uncertain effect |
| II-INV-09 | Bounded Intelligence | Time, token, cost, attempt, depth and resource budgets bind children |
| II-INV-10 | Experience Reuse | Only validated, scoped, versioned experience; benefit is measured |
| II-INV-11 | Provider Neutrality | Profile- and policy-driven, replaceable, qualified model and backend selection |
| II-INV-12 | Single Semantic Ownership | Extend existing owners; no duplicate contracts, stores, validators or control planes |

Also binding on every result:

- One canonical execution tree; the Tier-0–Tier-3 dependency direction is unchanged.
- Governed autonomy with fail-closed admission. A denied action stays denied; it is not laundered through another agent, tool or provider.
- Tenant isolation at every child, message, artifact, context, tool and experience boundary.
- Durability, recovery and reconciliation of uncertain external effects before any retry.
- Child constraints and budgets are inherited from the parent.
- Adaptation is controlled: approval, promotion and rollback.

## 4. Source hierarchy

Higher wins. A conflict is a defect to report, not a licence to pick.

1. Recorded Operator decisions (OD-INTELLIGENCE-01 and later; see [reconciliation](INTELLIGENCE_X_SOURCE_RECONCILIATION.md#2-binding-operator-decisions)) and applicable platform canon (SYS-INV, UEA-INV, frozen contracts).
2. [Capability architecture v1.1 R3.1](../../../capabilities/architecture/INTEGRAX_INTELLIGENCE.md) — behavior, ownership, contracts, pillars.
3. [Master Roadmap v1.0 R3](../../../../../governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md) — ratified package acceptance text, gates and dependencies. It remains the ratified historical version and is not edited.
4. This roadmap with its trace and acceptance criteria — the consolidated product view of 1–3. Where it differs in product meaning from 1–3, those govern.
5. The execution register — state only.

This document is the current product entry point. There is one work catalogue, the 69 packages of the Master Roadmap; IX-R01..R11 group them and add none. The header of the architecture document still names only the Master Roadmap and predates this entry point ([reconciliation U-11](INTELLIGENCE_X_SOURCE_RECONCILIATION.md#5-unresolved)).

Developer-procedure text inside 2 or 3 (and in historical plans and tickets) is not carried into this roadmap and does not bind how work is organized ([policy hierarchy](../../../../../governance/POLICY-HIERARCHY.md)).

## 5. Results

Eleven functional results carry all 69 historical packages. Packages remain trace keys and acceptance bundles, not mandatory units of execution; their dependencies and acceptance obligations stay in force.

| Result | Delivers | Product and technical outputs | Packages |
|---|---|---|---|
| IX-R01 | Ratified capability architecture and documentation adoption | Layer and tier boundaries, capability contract, invariant traceability, ownership model, canonical documentation integration (AR section 14), environment qualification plan | II-W0-01..05 |
| IX-R02 | Cross-program dependency adoption and Foundation acceptance binding | Finite approved Foundation acceptance definition, global roadmap registration, SFX and SEF dependency overlays, II-FIND-11 and II-FIND-12 reconciliation | II-W0-06 |
| IX-R03 | Verified baseline and measurement protocol | Mechanism and contract inventory, doc/code reconciliation, reachability and duplicate-owner audits, reference workloads with sealed populations, baseline measurement, gap classification (`REUSE_VERIFIED`, `WIRING_REQUIRED`, `EXTENSION_REQUIRED`, `NEW_CAPABILITY_REQUIRED`) and locked thresholds | II-W1-01..07 |
| IX-R04 | Goal execution contract and first vertical slice | Goal contract, goal-to-execution binding, authorization and budget, progress and completion projection, durable checkpoint, first end-to-end reference on the real runtime | II-W2-01..06 |
| IX-R05 | Planning, reasoning and plan revision | Plan generation, validation and repair, dynamic decomposition, dependency revision, three-plane cognition, non-progress detection | II-W3-01..06 |
| IX-R06 | Agent team collaboration | Agent selection, delegation, shared task context, typed questions and handoffs, conflict resolution, team replacement, blocker isolation | II-W4-01..07 |
| IX-R07 | Tools, context, model routing and resources | Tool selection and composition, result verification, context distribution and compaction, model routing, aggregate budget | II-W5-01..07 |
| IX-R08 | Recovery, verification and stop discipline | Obstacle classification, recovery strategy, local correction, global revision, independent-branch continuation, completeness verification, independent evaluation, stop and escalation | II-W6-01..08 |
| IX-R09 | Governed adaptation and experience | Outcome feed to Adaptive Harness Intelligence, strategy patterns, experience reuse, recommendations, durable governance, experiments, promotion and rollback | II-W7-01..06 |
| IX-R10 | Enterprise scale, isolation, security and consumers | Process-local and distributed execution, distributed budget, recovery after process loss, tenant isolation, adversarial qualification, Autonomous Work integration, SFX/SEF consumer contract, ARCH-FREEZE impact and regression | II-W8-01..08 |
| IX-R11 | Final qualification and consumer readiness | Final benchmark and baseline comparison, multi-domain, cost and latency, architecture audit, enterprise delta certification, published evidence, consumer gate record | II-W9-01..08 |

## 6. Dependencies and gates

```mermaid
flowchart LR
    R01[IX-R01] --> R02[IX-R02] --> E{{GATE-II-ENTRY}} --> R03[IX-R03]
    R03 --> A{{GATE-II-ARCH}} --> R04[IX-R04]
    ENV{{ENV-QUALIFIED}} --> R04
    R03 --> ENV
    R04 --> R05[IX-R05] --> R06[IX-R06] --> C{{GATE-II-CORE}}
    C --> R07[IX-R07] --> R08[IX-R08] --> R09[IX-R09] --> AD{{GATE-II-ADAPTIVE}}
    AD --> R10[IX-R10] --> EN{{GATE-II-ENTERPRISE}}
    subgraph R11[IX-R11]
        direction TB
        P[II-W9-01..07 complete] --> AC[II-AC-01..13 accepted]
        AC --> IND[Independent component of II-AC-14 accepted]
        IND --> DEC[Authorized consumer-gate decision]
        DEC --> G{{GATE-INTELLIGENCE-CONSUME record}}
        G --> REM[Remaining II-AC-14 and II-W9-08 complete]
        REM --> CL[Formal W9 and IX-R11 closure]
    end
    EN --> P
```

The diagram is the gate spine: it orders acceptance and gate records, not implementation. Independent preparation and implementation follow the [delivery specification](../../delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md) 1.8a and 1.8b. Beyond the spine, direct result dependencies also exist (for example IX-R06 on IX-R04, IX-R08 on IX-R05..07) and package dependencies are in [trace section 8](INTELLIGENCE_X_REQUIREMENT_TRACE.md#8-historical-packages-6969). Neither graph has a cycle.

- IX-R01 and IX-R02 need no ARCH-FREEZE. Judged and accepted IX-R03 results need EXIT-W0, `GATE-II-ENTRY` and W1 authority. Before the gate they exist only as candidates.
- `GATE-INTELLIGENCE-CONSUME` is reached inside IX-R11. Completion of IX-R11 is not a condition for opening it: II-W9-08 and the rest of II-AC-14 are completed after the gate record.
- `GATE-II-ENTRY` needs formal ARCH-FREEZE closure and every criterion of the approved Foundation binding accepted with exact evidence. Four things stay distinct: approval of the predicate **definition**, formal **adoption** of the dependency, actual **satisfaction** of the predicate, and the **decision** to open the gate.
- Acceptance and publication of IX-R04 need `GATE-II-ARCH` and `ENV-QUALIFIED`.
- INTELLIGENCE-X is not a predecessor of ARCH-FREEZE or SCENARIO-GATE and does not depend on completing Scenario Factory or SEF-X. SFX-P5+ consumption of Intelligence takes effect only through the adopted dependency of IX-R02.
- Gate conditions and the final closure order are in [acceptance criteria](INTELLIGENCE_X_ACCEPTANCE_CRITERIA.md#7-gates).

## 7. Responsibility boundaries

| Owner | Keeps |
|---|---|
| Intelligence (logical capability) | How existing mechanisms are used to realize an accepted goal; one consumption contract and one outcome meaning. It owns no runtime |
| Execution Engine, Nexus, ToolRuntime, Governance, Budget, Memory, persistence, observability | Their existing semantics as sole owners |
| Products and applications | Business goal, domain semantics, permissions, acceptance criteria, user experience |
| Scenario Factory | Scenario semantics, specification, package and product lifecycle, Studio |
| SEF-X | Engineering authority, workspace, code-change lifecycle, engineering evidence and publication controls |
| CodeCraft | Generated code, qualified engineering tools, sandbox |
| Autonomous Work | Durable responsibility, Worker lifecycle, cadence, dispatch, wake-up |

Per-concern ownership: [ownership matrix](INTELLIGENCE_X_OWNERSHIP_MATRIX.md), [II-W0-04](w0/II-W0-04_SEMANTIC_OWNERSHIP.md).

## 8. Integration requirements

- **Universal Intelligence Consumption Contract (II-OPR-01):** accepted goal revision, product-owned acceptance, canonical tenant and principal, context references, capability restrictions, autonomy envelope, budgets, canonical invocation, progress and evidence access, wait/cancel/resume, verified outcome or explicit non-success. No parallel API that bypasses execution admission; no new public type before IX-R03 reconciles existing ones.
- **Autonomous Work:** shared cognition, recovery and verification inside admitted work (II-W8-06).
- **Scenario Factory and SEF-X:** consumer contract with a reference adopter, not a full product build (II-W8-07). `GATE-SEF-CONSUME`, `GATE-SEF-FULL` and `GATE-SFX-FULL` keep their meaning; HO-2, CON-N-01, OD-SEF-02 Option 3 and OD-SEF-R2 stay binding unless formally amended.
- **Foundation:** each wave's minimum Foundation prerequisites (MP section 3.1) and ARCH-FREEZE impact analysis with required recertification (II-W8-08).
- **Limits:** PROD-Q, Path B and live provider qualification are unchanged.

## 9. Evidence, qualification and closure

Defined in [acceptance criteria](INTELLIGENCE_X_ACCEPTANCE_CRITERIA.md): evidence levels from code presence to program closure, REF-II-01..06, the six load profiles, four separated benchmark populations with custody and contamination controls, matched baseline, no threshold change after results, independent exact-SHA qualification, II-AC-01..14 and the acyclic II-W9-08 / II-AC-14 order. The program closes against a finite approved consumer-readiness contract.

## 10. Decisions reserved to the Operator

- Opening any `GATE-II-*` (DEC-01: sole opening authority). `GATE-INTELLIGENCE-CONSUME` belongs to the Operator / authorized certifier, which DEC-01 does not change.
- Approval of the Foundation acceptance binding together with the ARCH-FREEZE and Enterprise Campaign owners, and recording FOUNDATION-ACCEPTED (DEC-12).
- Recording ENV-QUALIFIED (DEC-03) and choosing the model, tooling and configuration qualified.
- Any change to the environment freeze needed for distributed qualification (DEC-07), before `GATE-II-ADAPTIVE` / IX-R10.
- Amending ratified architecture or Master Roadmap; changing gates, frozen contracts or other programs' approved plans.
- The open items in [reconciliation section 5](INTELLIGENCE_X_SOURCE_RECONCILIATION.md#5-unresolved).

## 11. Progress

Status, evidence, blockers and next eligible work are only in the [execution register](../../../capabilities/plan/INTEGRAX_INTELLIGENCE.md). Historical progress stays countable as formally closed packages out of 69; a result is closed when all its packages are accepted and the integrated wave evidence is accepted (MP section 6).
