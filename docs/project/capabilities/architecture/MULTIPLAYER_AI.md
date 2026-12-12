<!--
© Artur Czarnecki. All rights reserved.
Intergrax is source-available under the Intergrax Evaluation and Collaboration License 1.0.
See LICENSE for permitted evaluation, collaboration, and contribution use.
-->

# Multiplayer AI — Multi-layer Feature Architecture

**Multiplayer AI** is Intergrax's cross-layer platform capability for governed, multi-principal collaboration: shared work, durable collaborative outputs, collaborative association with canonical decisions and approvals, principal-scoped context views, activity and provenance, and interoperability with external agents - without collapsing those primitives into a single product channel, conversation transport, or application-local feature.

## Why it matters

Ordinary multi-agent orchestration is not multiplayer. Multiplayer AI addresses:

- multiple **principal identities** (humans, agents, services, future external agents),
- **shared work** with explicit assignments and lifecycle,
- **durable work artifacts** and versioning,
- **decisions / approvals** distinct from execution pause/resume,
- **principal-scoped context** - not a shared memory dump,
- **collaborative activity / provenance** for audit and governance,
- humans + agents + external agents acting under explicit membership and delegation.

Multiplayer AI is **not** Slack chat, group conversation, shared memory, execution pause/resume machinery, or multi-agent orchestration relabeled. Channels are **adapters**; LKW is a **reference consumer**, not owner of platform primitives; **Governance/HITL** and **`ExecutionContinuationPort`** own execution pause/resume — Multiplayer exposes collaborative binding/projection over those canonical capabilities, not parallel Decision/HITL authority.

## Current Enterprise Maturity Boundary

**Canonical Multiplayer maturity SSOT.** Other docs must link or summarize this section — they must not invent a competing status matrix.

**Summary:** Multiplayer enterprise core through MP-7 is implemented/closed in its certified scopes. External-agent interoperability (MP-8) and advanced product-facing collaboration UX (MP-9) remain future work.

> **Scope label (EQO-A remediation note, as of 2026-11-16):** the MP-* statuses in this section are feature-local — feature-local, not IIAC certified; no independent-audit artefact located. The roadmap carries no MP-* stage row. Covering owners: PDC domain D8 for business artifacts (`collaborative_work`), stage `TENANT-X` for tenant isolation (historical CLOSED stages are not automatically tenant-certified, roadmap) and `GOV-X2` for the governance seam. Not an ARCH-FREEZE closure; no re-certification is implied.

### ENTERPRISE CORE IMPLEMENTED (MP-1…MP-7)

| Slice | Final status | Exact certified scope (do not inflate) |
| ----- | ------------ | -------------------------------------- |
| **MP-0** | **ACCEPTED / CLOSED** | Architecture baseline + roadmap (docs); accepted as dependency of MP-1+ |
| **MP-1** | **CLOSED / FINAL INDEPENDENT REVIEW PASS** | Principal, WorkspaceMembership, Delegation / effective authority |
| **MP-2** | **APPROVED / CLOSED** | Shared Work (WorkItem, Assignment, lifecycle) |
| **MP-3** | **ENTERPRISE CERTIFIED / CLOSED** | WorkArtifact / WorkArtifactVersion (MP-3A…MP-3H) |
| **MP-4R** | **CLOSED** (MP-4 **FORMALLY CLOSED**; MP-4D docs **CLOSED**) | Canonical Decision / Governance / Execution binding & projection — Decision authority **not** Multiplayer-owned |
| **MP-5** | **ENTERPRISE CERTIFIED / CLOSED** | Principal-scoped ContextView (MP-5A…MP-5H) |
| **MP-6** | **ENTERPRISE CERTIFIED / CLOSED** | Collaborative Activity + provenance (MP-6A…MP-6H) |
| **MP-7** | **ENTERPRISE BOUNDARY CERTIFIED / CLOSED** | **Multiplayer Tier-3 consumability boundary certified** — **not** LKW Multiplayer product adoption complete |

### CAPABILITY EXPANSION PLANNED (MP-8…MP-9)

| Slice | Final status |
| ----- | ------------ |
| **MP-8** | **PLANNED / NOT STARTED** |
| **MP-9** | **PLANNED / NOT STARTED** |

### Explicitly not claimed / deferred

| Claim | Status |
| ----- | ------ |
| Full product-facing Multiplayer capability E2E (including MP-8 / MP-9) | **not established** |
| Platform/core enterprise proof for MP-1…MP-7 certified scopes | **established** (see qualification evidence + ADRs) |
| Capability-wide cross-primitive backend E2E (single end-to-end scenario spanning Principal→Activity) | **established for certified scenario** — MP-FINAL-3 CLOSED / CERTIFIED |
| Multiplayer diagnostics / operability E2E | **established for certified scenario(s)** — MP-FINAL-2 CLOSED / RECERTIFIED (C1 operator contract boundary) |
| LKW Multiplayer adoption complete | **false** — MP-7 certifies Tier-3 consumability boundary only |

> [!NOTE]
> Distinguish **platform/core E2E** (slice-certified MP-1…MP-7) from **product-facing end-to-end UX workflow** (not established; MP-9 future). Do not substitute adjacent capabilities (LKW, Slack, HITL, UCL) for missing Multiplayer primitives.

**Primary audience:** CTOs, principal/staff engineers, and product architects evaluating governed multi-principal collaboration on Intergrax.

**Related canon:** [`COLLABORATIVE_WORK`](../../architecture/COLLABORATIVE_WORK.md) · [`../plan/MULTIPLAYER_AI.md`](../plan/MULTIPLAYER_AI.md) · qualification: [`MP-5H`](../../maintainers/qualification/MP-5H_FINAL_ENTERPRISE_CERTIFICATION.md) · [`MP-6`](../../maintainers/qualification/MP-6_FINAL_ENTERPRISE_CERTIFICATION.md) · [`MP-7D`](../../maintainers/qualification/MP-7D_FINAL_REFERENCE_CONSUMER_BOUNDARY_ENTERPRISE_CERTIFICATION.md) · ADR-MP-006 / ADR-MP-007 / ADR-MP-008

## At a glance

| Concern | Ownership / maturity |
| -------- | --------------------- |
| **Principal** | MP-1 - Collaborative Work; **CLOSED** |
| **Membership / delegation** | MP-1 - Collaborative Work; **CLOSED** |
| **Shared work** | MP-2 - Collaborative Work; **CLOSED** |
| **Work artifacts** | MP-3 — **ENTERPRISE CERTIFIED / CLOSED** (ADR-MP-004; MP-3A…MP-3H) |
| **Decision / approval** | **REUSED** canonical Decision System + Governance/HITL + Multiplayer binding/projection (**MP-4R CLOSED**); not Multiplayer-owned authority |
| **Context view** | MP-5 — **ENTERPRISE CERTIFIED / CLOSED**; principal-scoped; composes UCL/CE/Memory/Knowledge |
| **Activity / provenance** | MP-6 — **ENTERPRISE CERTIFIED / CLOSED**; **MP-6A–G — CLOSED / RECERTIFIED or CERTIFIED**; **MP-6H — CLOSED / CERTIFIED** ([`MP-6_FINAL_ENTERPRISE_CERTIFICATION.md`](../../maintainers/qualification/MP-6_FINAL_ENTERPRISE_CERTIFICATION.md); subject to independent audit) |
| **LKW relation** | MP-7 — Tier-3 consumability boundary certified; LKW is reference consumer - not owner |
| **HITL relation** | **REUSED** Governance/HITL + `ExecutionContinuationPort` — not Decision owner; Nexus internal orchestration only |
| **External agent interoperability** | MP-8 — **PLANNED / NOT STARTED**; AgentDirectory ≠ AgentRegistry; Principal kind ≠ AgentDirectory |
| **Current maturity** | **ENTERPRISE CORE IMPLEMENTED** (MP-1…MP-7); **CAPABILITY EXPANSION PLANNED** (MP-8…MP-9); full product-facing Multiplayer UX E2E **not established** |
| **Go deeper** | [Visual architecture](#visual-architecture-mp-final-1) · [Engineering canon](#engineering-canon) · [§Roadmap summary](#roadmap-summary) |

## Core mental model

```text
Principal
  ↓
Workspace / Membership / Delegation
  ↓
Shared Work
  ↓
Work Artifacts
  ↓
typed binding / projection (MP-4R4+)
  ↓
Canonical Decision / Governance (platform-owned)
  ↓
Principal-scoped Context View
  ↓
Activity / Provenance
  ↓
application UX / channels
```

**Boundary rules (do not merge):**

| Surface | Role |
| -------- | ---- |
| **Channels** (Slack, conversation) | Adapters - surface primitives; do not own Shared Work or Decision |
| **LKW** | First reference consumer (MP-7) - not owner of Principal, WorkItem, WorkArtifact, Decision |
| **Governance/HITL + ExecutionContinuationPort** | Public continuation boundary → Execution Engine; Decision ≠ HITL; Nexus **internal orchestration implementation only** |
| **UCL / Memory / RAG** | Reused subsystems for ContextView (MP-5) - not Multiplayer primitive owners |
| **AgentRegistry** | Execution/routability - AgentDirectory (MP-8) is collaborative identity |

```text
Tier-0/Tier-1 platform Multiplayer primitives
  → public contracts + runtime enforcement
  → Tier-2 agents (consume, do not own)
  → Tier-3 applications (LKW first reference consumer; others later)
```

## Visual architecture (MP-FINAL-1)

Diagrams below are a **visual index** of this SSOT. They do not introduce new public contracts, ownership, or authority. **Platform operates on contracts, not implementations.**

**Legend:** solid edge = owned dependency / runtime flow · dashed edge = reused / reference integration · rounded contract node = public replaceable seam · persistence adapters (e.g. production-qualified store) are **not** platform ABI.

### Diagram 1 — Capability ownership map

```mermaid
flowchart TB
  T3["Tier-3 Applications<br/>(LKW = reference consumer)"]
  COMP["Application Composition"]
  CW["Collaborative Work<br/>semantic owner"]
  P["Principal / Membership / Delegation"]
  WI["WorkItem / Assignment"]
  WA["WorkArtifact"]
  BIND["Decision Binding / projection"]
  CV["ContextView<br/>(eligibility / projection)"]
  ACT["Collaborative Activity"]
  DEC["Decision / Governance<br/>REUSED — not CW-owned"]
  EXE["Execution<br/>REUSED — reference only"]
  CE["Context Engineering / UCL<br/>REUSED"]
  MEM["Memory / RAG / Knowledge<br/>REUSED"]
  OBS["Observability / Evidence<br/>REUSED — factual refs"]

  T3 -->|contracts| COMP --> CW
  CW --> P
  CW --> WI
  CW --> WA
  CW --> BIND
  CW --> CV
  CW --> ACT
  BIND -.->|associates only| DEC
  WI -.->|ExecutionProvenanceRef| EXE
  CV -.->|canonical refs| CE
  CV -.->|canonical refs| MEM
  ACT -.->|evidence refs| OBS
```

### Diagram 2 — Layer / dependency architecture

```mermaid
flowchart TB
  CONS["Tier-3 consumer"]
  PUB["Public contracts<br/>(replaceable seams)"]
  COMP2["Composition roots<br/>(host / CW wiring)"]
  DOM["Runtime / domain implementation<br/>(Collaborative Work)"]
  REPO["Repository / provider adapters<br/>(production-qualified — not ABI)"]

  CONS --> PUB
  COMP2 --> PUB
  DOM --> PUB
  COMP2 --> DOM --> REPO
```

**Allowed:** Tier-3 consumer and composition/implementation **depend on** contracts. Composition wires implementation; providers are adapters.

**FORBIDDEN (not drawn as a runtime edge):** contracts importing implementation / any upward leak of ABI into the public contract layer.

### Diagram 3 — Authority / mutation path

```mermaid
flowchart LR
  PR["Principal"] --> MEMB["Membership"]
  MEMB --> DEL["Delegation"]
  DEL --> EFF["Effective authority"]
  EFF --> POL["Policy layers"]
  POL --> MSE["MeaningfulSideEffectAuthorizationPort<br/>(replaceable contract)"]
  MSE -->|ALLOW| MUT["Authoritative mutation"]
  MSE -->|missing authority / policy| DENY["DENY — fail-closed"]
```

### Diagram 4 — Shared work lifecycle relation

```mermaid
flowchart TB
  WI2["WorkItem"]
  ASG["Assignments<br/>(0..N principals)"]
  EXR["Executions<br/>(reference only — not 1:1 Task)"]
  ART["WorkArtifacts / versions"]
  DB["Decision bindings<br/>(association only)"]

  WI2 --> ASG
  WI2 -.-> EXR
  WI2 --> ART
  WI2 -.-> DB
```

WorkItem is **not** a Nexus Task. Multiple executions may relate to one WorkItem.

### Diagram 5 — ContextView composition

```mermaid
flowchart TB
  SCOPE["Principal / scope"]
  VIS["Visibility policy"]
  PORTS["Source composition ports<br/>(replaceable)"]
  ADP["Source adapters<br/>(translate only)"]
  REFS["Canonical refs from:<br/>CW · Memory · Knowledge/RAG · UCL"]
  VIEW["ContextView"]

  SCOPE --> VIS --> PORTS --> ADP --> REFS --> VIEW
```

**ContextView owns eligibility/projection** — not source truth, not payload hydration.

### Diagram 6 — Collaborative Activity

```mermaid
flowchart LR
  SRC["Source domain"]
  SAD["Source adapter"]
  PUBP["CollaborativeActivityPublicationPort<br/>(replaceable)"]
  ING["Ingestion policy"]
  INT["Append intent"]
  STORE["Append store"]
  READ["Authorized read"]
  CONS2["Activity consumer"]

  SRC --> SAD --> PUBP --> ING --> INT --> STORE --> READ --> CONS2
  SRC -.->|cannot bypass into store| STORE
```

Collaborative Activity ≠ Observability / RuntimeEvent technical log. Observability remains a reused factual plane; Diagnostics **interprets** evidence and is **not** Multiplayer authority.

### Diagram 7 — Tier-3 consumption / MP-7

```mermaid
flowchart TB
  CFG["Host configuration"]
  OVERRIDE["Explicit MeaningfulSideEffectAuthorizationPort<br/>(optional whole-port override)"]
  EVAL["MeaningfulSideEffectPolicyEvaluator<br/>(injected or default)"]
  DEF["RuntimePolicyEngine<br/>(default implementation — not public ABI)"]
  HOST["Host composition"]
  PORT["MeaningfulSideEffectAuthorizationPort<br/>(public replaceable contract)"]
  T3["Tier-3 consumer"]
  REQ["CollaborativeWorkEnforcementRequest"]
  CW["Collaborative Work enforcement"]

  CFG --> HOST
  OVERRIDE -.->|highest precedence| HOST
  DEF -.->|default only if no evaluator given| EVAL
  EVAL --> HOST
  HOST --> PORT
  PORT --> T3
  T3 --> REQ
  REQ --> CW
```

Host composition **creates / selects / returns** `MeaningfulSideEffectAuthorizationPort`. Tier-3 consumer **consumes** that port only — it does not construct the evaluator or select `RuntimePolicyEngine`. Explicit whole-port override bypasses default evaluator/repository composition. `RuntimePolicyEngine` is the **default implementation** of `MeaningfulSideEffectPolicyEvaluator`, not a platform contract.

MP-7 certifies **Multiplayer Tier-3 consumability boundary** — not LKW Multiplayer adoption complete.

### Diagram 8 — Capability maturity

```mermaid
flowchart LR
  subgraph CORE["ENTERPRISE CORE CLOSED"]
    MP1[MP-1] --> MP2[MP-2] --> MP3[MP-3] --> MP4R[MP-4R] --> MP5[MP-5] --> MP6[MP-6] --> MP7[MP-7]
  end
  subgraph FUTURE["FUTURE / NOT STARTED"]
    MP8[MP-8] --> MP9[MP-9]
  end
  MP7 -.-> MP8
```

## Operability / Diagnostics Boundary

- Evidence / Observability are **reused** factual planes; Multiplayer holds references and publishes Collaborative Activity separately.
- Diagnostics **consumes/interprets** evidence — it is **not** Multiplayer authority and must not be treated as a second diagnostic authority owned by Multiplayer.
- **MP-FINAL-2 — CLOSED / RECERTIFIED** (after **MP-FINAL-2-C1**). Initial qualification proved Failure→Evidence→Diagnostics→operator projection; independent audit found the operator result type lived in runtime implementation namespace (**PARTIAL PASS**). C1 established the public operator-facing contract boundary in `intergrax.contracts.diagnostics`.
- Evidence: [`MP-FINAL-2_MULTIPLAYER_DIAGNOSTICS_OPERABILITY_E2E_CERTIFICATION.md`](../../maintainers/qualification/MP-FINAL-2_MULTIPLAYER_DIAGNOSTICS_OPERABILITY_E2E_CERTIFICATION.md), [`MP-FINAL-2-C1_OPERATOR_FACING_DIAGNOSTICS_CONTRACT_BOUNDARY_QUALIFICATION.md`](../../maintainers/qualification/MP-FINAL-2-C1_OPERATOR_FACING_DIAGNOSTICS_CONTRACT_BOUNDARY_QUALIFICATION.md).

### Diagram 9 — MP-FINAL-2 operability flow (certified)

```mermaid
flowchart LR
  OP["Multiplayer operation / failure"] --> FE["Evidence Plane<br/>FunctionalEvidencePersistence"]
  FE --> FDA["Diagnostics interpretation<br/>FunctionalDiagnosticAnalyzer"]
  FDA --> PROJ["FunctionalOperatorProjector<br/>implementation"]
  PROJ --> CTR["Operator contract<br/>FunctionalDiagnosticOperatorProjection"]
  CTR --> OPS["Operator"]
  OP -. "≠ technical log" .-> ACT["CollaborativeActivity"]
  FDA -. "≠ authority" .-> AUTH["Authorization / policy"]
```

**Invariants preserved:** Diagnostics ≠ authority; CollaborativeActivity ≠ technical RuntimeEvent / diagnostic Problem; Multiplayer does not own a second diagnostic engine or problem store; operator consumes `intergrax.contracts.diagnostics` (not accidental runtime DTO ownership).

### Diagram 10 — Capability-Wide Backend E2E (certified)

```mermaid
flowchart TD
  P["Principal / Membership / Authority<br/>owner: Collaborative Work<br/>contract: collaborative_work"]
  WI["WorkItem<br/>owner: Collaborative Work<br/>contract: WorkItem"]
  ASG["Assignment<br/>owner: Collaborative Work<br/>contract: Assignment"]
  ART["WorkArtifact + Version<br/>owner: Collaborative Work<br/>contract: WorkArtifact / ArtifactContentRef"]
  BIND["CollaborativeDecisionBinding<br/>Multiplayer owns binding / projection"]
  DEC["DecisionProposalRef<br/>owner: Decision / Governance<br/>canonical Decision truth"]
  CV["ContextView<br/>Multiplayer owns eligibility / projection<br/>contract: context_view*"]
  ACT["Collaborative Activity<br/>owner: Collaborative Work<br/>contract: collaborative_activity*"]

  P --> WI --> ASG --> ART --> BIND
  DEC -. "public DecisionProposalRef seam" .-> BIND
  BIND --> CV --> ACT
  WI -. "CW reference catalog" .-> CV
  ART -. "CW reference catalog" .-> CV
  WI -. "source-integrated publication" .-> ACT
  ASG -. "source-integrated publication" .-> ACT
  ART -. "source-integrated publication" .-> ACT
  BIND -. "source-integrated publication" .-> ACT
  CV -. "source-integrated publication" .-> ACT
```

**Certified wording:** Capability-wide backend E2E established for certified cross-primitive scenario. Evidence: [`MP-FINAL-3_CAPABILITY_WIDE_BACKEND_E2E_CERTIFICATION.md`](../../maintainers/qualification/MP-FINAL-3_CAPABILITY_WIDE_BACKEND_E2E_CERTIFICATION.md). Not a claim that every Multiplayer workflow is proven. No LKW product adoption; no mega-orchestrator; provider implementations are not ABI.

## Product / Visual UX Boundary

- **MP-9 = PLANNED / NOT STARTED.**
- Mermaid / documentation visual architecture **≠** product UI.
- Do not treat this hub's diagrams as a product-facing collaboration UX surface.

## External Agent Boundary

- **MP-8 = PLANNED / NOT STARTED.**
- Existing Principal kind `EXTERNAL_AGENT` (semantic kind) and ExternalWork / `ExternalWorkIntegration` may be reused later — they do **not** complete MP-8.
- **Agent kind ≠ AgentDirectory.** AgentDirectory / governed external-agent interoperability remains future work.

## Engineering canon

**Status:** **MP-1 — CLOSED / FINAL INDEPENDENT REVIEW PASS** — **MP-2 — APPROVED / CLOSED** — **MP-3 — ENTERPRISE CERTIFIED / CLOSED** — **MP-4R CLOSED** / **MP-4 FORMALLY CLOSED** — **MP-5 — ENTERPRISE CERTIFIED / CLOSED** (**MP-5A — APPROVED / CLOSED**; **MP-5 ownership — FROZEN**; ADR-MP-006) — **MP-6 — ENTERPRISE CERTIFIED / CLOSED** — **MP-7 — ENTERPRISE BOUNDARY CERTIFIED / CLOSED** (Tier-3 consumability boundary). **MP-8 / MP-9 — PLANNED / NOT STARTED**. Canonical maturity: [Current Enterprise Maturity Boundary](#current-enterprise-maturity-boundary).
**Feature plan (1:1):** [`../plan/MULTIPLAYER_AI.md`](../plan/MULTIPLAYER_AI.md)
**Primary anchor domain:** [`COLLABORATIVE_WORK`](../../architecture/COLLABORATIVE_WORK.md) (MP-1 ownership frozen - ADR-MP-001; MP-2 Shared Work - ADR-MP-003 **COMPLETE**; MP-3 WorkArtifact - ADR-MP-004 **Accepted**; decomposition **APPROVED / CLOSED**)
**Related domains:** `UNIFIED_EXECUTION_RUNTIME`, `ORCHESTRATION`, `UNIFIED_CONTEXT_LIFECYCLE`, `CONTEXT_ENGINEERING`, `MEMORY`, `RAG`, `RELIABILITY_FAILURE_AND_HITL`, `NEXUS_EXECUTION_FLOW`, `OBSERVABILITY`, `PROOF_RECEIPTS`, `INTEGRATIONS`, `AGENT_CONTRACTS_AND_ASSEMBLY`, `APPLICATION_HOSTING`
**Current active task:** **MP-FINAL-4 — FINAL RECERTIFICATION PASSED / CLOSED** — **MP-FINAL-4-R1** closed final evidence-chain integrity correction — **MULTIPLAYER ENTERPRISE CORE — FINAL CERTIFIED / CLOSED**. **MP-FINAL-3 — CLOSED / CERTIFIED**. **MP-FINAL-2 — CLOSED / RECERTIFIED** (**MP-FINAL-2-C1 — CLOSED / CERTIFIED**). **MP-FINAL-1 — CLOSED / RECERTIFIED** (R1 composition-flow + provenance correction). **MP-7D — CLOSED / ENTERPRISE CERTIFIED** ([`MP-7D_FINAL_REFERENCE_CONSUMER_BOUNDARY_ENTERPRISE_CERTIFICATION.md`](../../maintainers/qualification/MP-7D_FINAL_REFERENCE_CONSUMER_BOUNDARY_ENTERPRISE_CERTIFICATION.md)). **MP-7 — ENTERPRISE BOUNDARY CERTIFIED / CLOSED**. **MP-6 — ENTERPRISE CERTIFIED / CLOSED** (**MP-6H — CLOSED / CERTIFIED** — [`MP-6_FINAL_ENTERPRISE_CERTIFICATION.md`](../../maintainers/qualification/MP-6_FINAL_ENTERPRISE_CERTIFICATION.md)). **MP-5 — ENTERPRISE CERTIFIED / CLOSED** (**MP-5H-D1 — CLOSED / CERTIFIED**; historical **MP-5H — CLOSED / FINAL CERTIFICATION PASSED** — [`MP-5H-D1_POST_B4_DELTA_ENTERPRISE_RECERTIFICATION.md`](../../maintainers/qualification/MP-5H-D1_POST_B4_DELTA_ENTERPRISE_RECERTIFICATION.md)).
**Previous:** **MP-7 — ENTERPRISE BOUNDARY CERTIFIED / CLOSED** (subject to independent audit). **MP-4D7** — Documentation regression gates — **CLOSED** (SSOT: [`DECISION_APPROVAL_GOVERNANCE`](../../architecture/DECISION_APPROVAL_GOVERNANCE.md) § MP-4D7)

## Cursor read scope (token budget)

**Do not read this entire file in one session.**

- **Default:** §Purpose, §Strategic position, §Roadmap summary, §Capability classification, §Anti-substitution rules.
- **MP-0 / roadmap review:** §MP-0 through §MP-9 phase summaries + §Likely domain ownership.
- **Plan / task selection:** [`../plan/MULTIPLAYER_AI.md`](../plan/MULTIPLAYER_AI.md) read-scope block + active `MP-*` section only.
- **Satellites:** none required for MP-0. Create only when a future phase needs a cross-domain register.

---

## Purpose

Multiplayer AI is a **cross-layer Intergrax platform capability** for governed, multi-principal collaboration: shared work, durable collaborative outputs, **collaborative association/projection over canonical Decision and Governance capabilities**, principal-scoped context views, activity and provenance, and interoperability with external agents - without collapsing those primitives into a single product channel, conversation transport, or application-local feature.

Multiplayer AI is **not**:

- a Slack or conversation-channel product vertical,
- LKW conversation-context ownership,
- Token Optimization or UCL relabeled as multiplayer,
- Hybrid Ask or any single application workflow,
- Nexus orchestration internals (Nexus is **internal** orchestration strategy only; public continuation is **`ExecutionContinuationPort`**),

**LKW** (Local Knowledge Workspace) is the **first reference consumer** of platform Multiplayer primitives. LKW does **not** own Principal, WorkItem, WorkArtifact, Decision, ContextView, Activity, or AgentDirectory contracts.

```text
Tier-0/Tier-1 platform Multiplayer primitives
  → public contracts + runtime enforcement
  → Tier-2 agents (consume, do not own)
  → Tier-3 applications (LKW first reference consumer; others later)
```

Forbidden dependency direction:

```text
applications/local_workspace_application → defines platform Multiplayer ABI
intergrax/runtime/* → applications/local_workspace_application  (for multiplayer ownership)
```

---

## Strategic position

| Rule | Meaning |
|------|---------|
| **Platform primitive rule** | Each MP phase introduces or adopts a reusable collaborative primitive owned at the platform boundary unless explicitly classified as product-only UX. |
| **Reuse rule** | Adjacent existing capabilities may be **reused** where proven; they must not be **substituted** for a missing Multiplayer primitive. |
| **HITL rule** | Collaborative Decision / Approval semantics are distinct from execution pause/resume. Multiplayer **consumes** canonical Governance/HITL and **`ExecutionContinuationPort`**; it does not expose a public Nexus bridge. |
| **Channel adapter rule** | Slack, conversation channels, and notification surfaces are **adapters** that may surface Multiplayer primitives; they do not own Shared Work, WorkArtifact, or Decision. |
| **Context rule** | Principal-scoped `ContextView` composes existing UCL, Context Engineering, Memory, Knowledge, and Token Optimization mechanisms; it does not replace them or inherit their plan IDs. |
| **LKW rule** | LKW adopts platform primitives in MP-7; prior LKW rows remain application capabilities until explicitly integrated. |
| **Ownership rule** | Domain architecture/plan pairs remain authoritative. This feature doc **coordinates** them; it does not override domain canon. Before each `MP-1+` implementation phase: bounded ownership check → synchronize owning domain architecture/plan with concrete MP-owned rows. |

---

## Roadmap summary

```text
MP-0 → MP-1 → MP-2 → MP-3 → MP-4R → MP-5 → MP-6 → MP-7
  [ENTERPRISE CORE CLOSED in certified scopes]

MP-FINAL-1 (docs/visual) → MP-FINAL-2 (diagnostics) → MP-FINAL-3 (capability-wide backend E2E)
  → MP-FINAL-4 (final core recertification)

MP-8 → MP-9
  [CAPABILITY EXPANSION — PLANNED / NOT STARTED]
```

Canonical status: [Current Enterprise Maturity Boundary](#current-enterprise-maturity-boundary).

| Phase | Summary |
|-------|---------|
| **MP-0** | **ACCEPTED / CLOSED** — canonical architecture and implementation roadmap (this document + plan hub). |
| **MP-1** | **CLOSED** — Principal, WorkspaceMembership, Delegation / effective authority |
| **MP-2** | **CLOSED** — Shared Work: WorkItem, Assignment, lifecycle and concurrency |
| **MP-3** | **ENTERPRISE CERTIFIED / CLOSED** — WorkArtifact and WorkArtifactVersion |
| **MP-4R** | **CLOSED:** canonical Decision / Governance / Execution integration via public contracts (**MP-4R0…MP-4R8 CLOSED**). **MP-4D** = documentation/proof closure only. **Historical MP-4** (pre-rebase Decision/Approval/HITL bridge) **superseded** by ADR-MP-009. |
| **MP-5** | **ENTERPRISE CERTIFIED / CLOSED** — Principal-scoped ContextView |
| **MP-6** | **ENTERPRISE CERTIFIED / CLOSED** — Collaborative Activity + provenance / evidence linkage |
| **MP-7** | **ENTERPRISE BOUNDARY CERTIFIED / CLOSED** — Multiplayer Tier-3 consumability boundary (not full LKW product adoption) |
| **MP-FINAL-1…4** | Final hardening program (docs/visual → diagnostics → capability-wide backend E2E → recertification) |
| **MP-8** | **PLANNED / NOT STARTED** — AgentDirectory / external-agent interoperability |
| **MP-9** | **PLANNED / NOT STARTED** — Advanced collaborative UX / notifications / optional realtime |

---

## Capability classification

Classification applies per phase. Until MP-1+ ownership is confirmed, rows below are **architectural intent**, not implementation truth.

### REUSED EXISTING CAPABILITY (may integrate; not MP phase owners)

| Existing capability | Role relative to Multiplayer | Must not substitute for |
|---------------------|------------------------------|-------------------------|
| `LKW-CONVERSATION-CONTEXT-*` | LKW conversation/context capability; may later integrate where relevant | MP-1 Principal / Membership / Delegation |
| `CONVERSATION-CHANNEL-1` (`ConversationChannelIntegrationContract`) | External near-real-time human ↔ application channel adapter | MP-1 foundation |
| Slack shared-conversation / Slack vertical integration rows | Product/channel adapter; may surface multiplayer UX | MP-2 Shared Work ownership |
| `LKW-HYBRID-ASK-*` | Application workflow; may later create or consume WorkArtifacts | MP-3 WorkArtifact primitive |
| Slack approval/decision surfacing rows | Channel presentation of decisions | Canonical Decision System (Multiplayer binding only) |
| Governance/HITL + `ExecutionContinuationPort` | Execution pause/resume when policy or human gate requires it | Decision semantics alone (Decision System owns Decision) |
| Decision System (`DECISION_APPROVAL_GOVERNANCE`, `decision_*` contracts) | Canonical Decision authority (identity, version, lifecycle, resolution, finalization); Multiplayer reuses it | Must not be duplicated or re-owned as Multiplayer Decision authority |
| Evidence Plane / Diagnostics | Factual evidence and interpretation authority | Multiplayer-owned evidence or diagnostic stores |
| UCL (`UNIFIED_CONTEXT_LIFECYCLE`) | Durable/ephemeral context lifecycle, artifact coordination | Principal-scoped ContextView (MP-5 owns visibility policy only) |
| Context Engineering (`CONTEXT_ENGINEERING`) | Budget authority, assembly, provenance of model-facing context | Principal-scoped ContextView (MP-5 owns eligibility; CE owns assembly) |
| Memory (`MEMORY`) | Durable conversation/session ledger | Principal-scoped ContextView (MP-5 owns eligibility; Memory owns stores) |
| RAG / Knowledge (`RAG`, `KNOWLEDGE_SOURCE_INTEGRATIONS`) | Knowledge retrieval and source boundaries | Principal-scoped ContextView (MP-5 owns eligible scope; RAG owns retrieval) |
| Token Optimization (`TOKEN_OPTIMIZATION`, `TOKEN-10E-*`) | Token economy and compaction executors | MP-5 ContextView primitive |
| ExternalWork / `ExternalWorkIntegration` | Governed external work host lifecycle | MP-8 AgentDirectory and A2A adapter boundary |
| `notification_channel` integrations | Outbound notification delivery | MP-9 subscriptions (optional) |

### NEW CAPABILITY REQUIRED (platform Multiplayer primitives)

| Primitive | MP phase | Notes |
|-----------|----------|-------|
| Principal (collaborative identity) | MP-1 | Distinct from generic request-context principal fields where product semantics require membership |
| WorkspaceMembership | MP-1 | Who belongs to a collaborative workspace and in what role |
| Delegation / effective authority | MP-1 | Who may act for whom, with what effective permissions |
| WorkItem | MP-2 | Addressable unit of shared work |
| Assignment | MP-2 | Binding of principals/agents to WorkItem with lifecycle |
| Shared Work lifecycle and concurrency rules | MP-2 | Platform-owned, not channel-owned |
| WorkArtifact | MP-3 | Durable collaborative output identity |
| WorkArtifactVersion | MP-3 | Versioning, lineage, provenance |
| Collaborative Decision binding / projection | MP-4R4+ (future, design gate) | Associates Shared Work with canonical Decision/Governance — **not** a second Decision authority |
| ContextView (principal-scoped) | MP-5 | Composes UCL/CE/Memory/Knowledge; does not relabel TOKEN/UCL rows |
| Activity (collaborative) | MP-6 | Observable collaborative events with evidence linkage |
| AgentDirectory | MP-8 | Registry/discovery for internal and external agents |
| External-agent interoperability boundary | MP-8 | Reuse ExternalWork; future A2A adapter at integration boundary |
| Collaborative UX / subscriptions / optional realtime | MP-9 | Product and hosting surfaces; only when justified |

---

## Anti-substitution rules (canonical)

The following mappings are **explicitly forbidden** in roadmap, architecture, and plan text:

1. `LKW-CONVERSATION-CONTEXT-*` is **not** the MP-1 architectural anchor.
2. `CONVERSATION-CHANNEL-1` is **not** the foundation of Principal / Membership / Delegation.
3. Slack shared-conversation rows are **not** MP-2; Slack is a channel adapter, not Shared Work owner.
4. `LKW-HYBRID-ASK-*` is **not** MP-3; Hybrid Ask may use WorkArtifacts later, but WorkArtifact is a platform primitive.
5. Slack vertical rows are **not** MP-4R; Slack may surface Decisions; **Decision System** owns Decision; **Governance/HITL** owns approval/HITL; Multiplayer may bind/project only.
6. `TOKEN-10E-*` is **not** Multiplayer MP-5 implementation; Multiplayer may reuse UCL/Token Optimization work.
7. Do **not** force-map existing adjacent rows to MP phases merely because concepts are related.
8. Existing capabilities → `REUSED EXISTING CAPABILITY`. Missing primitives → `NEW CAPABILITY REQUIRED`. Never substitute adjacent rows for missing primitives.
9. `UCL ≠ Principal-scoped ContextView` — UCL owns lifecycle; MP-5 owns principal visibility and composition policy.
10. `Memory ≠ Principal-scoped ContextView` — Memory owns records and recall; MP-5 owns eligibility and projection.
11. `RAG result ≠ Principal-scoped ContextView` — RAG owns retrieval; MP-5 owns eligible knowledge scope.
12. `Context Engineering ≠ Principal-scoped ContextView` — CE owns model-facing assembly and budget; MP-5 owns collaborative visibility.
13. `Token Optimization ≠ MP-5 implementation` — reuse executors; do not relabel TOKEN rows as MP-5.
14. `LKW conversation context ≠ platform Principal-scoped ContextView` — LKW is MP-7 consumer only.
15. `SharedContextView` / `DecisionContextView` ≠ Principal-scoped ContextView — distinct read models; no semantic merge.
16. `ContextView ≠ storage` — no ContextView database, memory store, or vector store in MP-5.

---

## Canonical architecture rules

These rules are the normative Multiplayer contract. They freeze semantics and
boundaries without prematurely choosing concrete enums, storage, database,
API, or runtime implementations.

### Principal and effective authority

Conceptual Principal kinds include `HUMAN`, `AGENT`, `SERVICE`, and future
`EXTERNAL_AGENT`. The kind is a semantic contract, not a frozen enum or class
design.

The following concepts are distinct:

```text
Principal != AgentDefinition
Principal != AgentAssignment
Principal != AgentRun
```

Effective authority is the intersection of all applicable constraints:

```text
Principal authority
  ∩ WorkspaceMembership
  ∩ Delegation where applicable
  ∩ Workspace policy
  ∩ Resource policy
  ∩ Runtime/tool policy
```

- Delegation MUST NEVER amplify authority beyond the delegator.
- Agent authority MUST NOT silently equal human authority.
- `tenant_id` is an ownership/admin scope, not authorization proof.
- `workspace_id` is a resource scope, not authorization proof.
- Privileged or meaningful side effects fail closed when effective authority
  cannot be proven.
- No concrete RBAC storage is chosen by MP-0.

### Workspace and tenant boundary

`Tenant != User`. Tenant remains the higher ownership/admin boundary.
Workspace is the collaborative shared-work boundary. Every durable
workspace-owned Multiplayer aggregate carries `tenant_id + workspace_id`
where applicable. Membership is explicit and is never inferred merely from
tenant or workspace identifiers.

Cross-tenant federation is out of scope for the initial Multiplayer
foundation. The current LKW Workspace implementation is not moved by MP-0-R1.
Workspace platformization remains an explicit future architecture decision.

### Collaborative work versus execution

```text
WorkItem != Nexus Task
WorkItemState != TaskState
```

A WorkItem is durable collaborative work: it may outlive a task or run,
contain multiple Unified Executions, involve humans and agents, and produce
multiple artifacts and decisions. A Nexus Task remains an execution unit when
orchestration strategy applies. Nexus is an internal orchestration control
plane — not the Collaborative Work contract boundary — and does not own
collaborative membership or WorkItem lifecycle. Canonical
`TaskId`/`RunId`/`AttemptId`/`ExecutionId` remain execution identities;
collaborative identity does not replace them. WorkItem execution links use
neutral `ExecutionProvenanceRef` (all four IDs required; `EventId` out of
scope) — provenance only, no lifecycle substitution.

### Artifacts and decisions

```text
WorkArtifactVersion != UCL OptimizationArtifact
Decision != WorkArtifact
Decision != HITL
Approval outcome != WorkArtifactVersion.status
Evidence != execution authorization
```

`WorkArtifactVersion` is the authoritative versioned collaborative output.
WorkArtifacts may outlive executions. A canonical Decision may exist without an
active execution. When execution must pause for human/policy gates, continuation flows
**Governance/HITL → `ExecutionContinuationPort` → Execution Engine**; Multiplayer creates
no second approval, pause, or Decision authority (see ADR-MP-009).

### Memory and principal-scoped context

Memory is not the source of truth for `WorkspaceMembership`, `Delegation`,
`WorkItem`, `Assignment`, `WorkArtifact`, or `Decision`. No
`MultiplayerMemory` is created. Private user memory does not automatically
become shared workspace memory; promotion from private to shared state
requires explicit action or governed policy.

Context is principal-specific. Shared workspace state is not automatically
visible model context. External agents receive only the minimum required
context, resources, and delegated authority; they do not receive
uncontrolled workspace or organization context. UCL remains the canonical
context lifecycle.

### Activity, trace, and projections

`Collaborative Activity != Runtime Trace`. Activity is a user/product-facing
collaborative projection. Runtime Trace/Evidence remains execution and audit
truth for runtime behavior. Activity feeds, search indexes, and derived
projections are never authoritative sources for permissions, decisions,
artifacts, or lifecycle state.

### Concurrency and idempotency

Mutable authoritative Multiplayer state uses optimistic concurrency through
`revision`, `expected_revision`, or equivalent explicit compare-and-set
semantics. A stale mutation fails with an explicit conflict; authoritative
shared state never silently uses last-write-wins. This direction applies at
least to WorkspaceMembership, mutable Delegation, WorkItem, the current
WorkArtifact version pointer, Decision, and collaborative policy/configuration.
MP-0 does not choose the database implementation.

Meaningful side-effecting Multiplayer commands require idempotency semantics,
including membership/invite and delegation mutations, retryable WorkItem
creation, assignment, artifact publication, decision response, and external
delegation. Storage implementation remains open.

### Agent directory and interoperability

`AgentDirectory != Nexus AgentRegistry`. AgentRegistry remains an execution
and routability concern. AgentDirectory represents collaborative/external
agent identity, capabilities, trust, and discovery direction. A2A and other
protocols are adapters/transports; provider or transport types do not enter
canonical Multiplayer domain contracts.

### Evidence and provenance

The target conceptual lineage is:

```text
Principal
  → Delegation
  → Assignment / WorkItem
  → Nexus Task
  → Run
  → agent/tool/model/provider execution
  → WorkArtifactVersion
  → Decision
  → responding/approving Principal
```

Existing execution evidence supplies the runtime portion of this chain.
Multiplayer extends it with collaborative identity and work lineage; it does
not replace existing Evidence.

---

## Phase architecture summaries

### MP-0 - Canonical architecture and implementation roadmap

**Scope:** Feature architecture/plan pair, README index entry, capability classification, anti-substitution rules, provisional domain ownership map.

**Out of scope:** Domain plan edits, satellites (unless genuinely required), code, tests, MP-1+ implementation.

**Acceptance:** Reviewable MP-0 docs; roadmap MP-0…MP-9 preserved; canonical rules and invariants are present; no incorrect row substitution; ownership marked provisional where unproven.

---

### MP-1 - Principal, WorkspaceMembership and Delegation / effective authority

**Intent:** Establish who collaborates, in which workspace, with what roles, and what effective authority applies when one principal acts for another.

**Owning domain:** [`COLLABORATIVE_WORK`](../../architecture/COLLABORATIVE_WORK.md) - frozen by ADR-MP-001 / ADR-MP-002

**Reused (not owners):** `RequestIdentity` / run-scoped principal propagation; `MeaningfulSideEffectRequest` policy enforcement; LKW principal documentation in application layer (consumer reference only).

**New required:** collaborative Principal model, WorkspaceMembership, Delegation / effective authority contracts and enforcement hooks — **MP-1 CLOSED** per [`COLLABORATIVE_WORK`](../../architecture/COLLABORATIVE_WORK.md).

---

### MP-2 - Shared Work: WorkItem, Assignment, lifecycle and concurrency

**Status:** **APPROVED / CLOSED** — ADR-MP-003 **Accepted; implementation COMPLETE**; COLLAB-WORK-2A…2G **APPROVED / CLOSED**.

**Intent:** Platform-owned shared work units with explicit assignment, lifecycle states, and concurrency semantics independent of delivery channel.

**Owning domain:** [`COLLABORATIVE_WORK`](../../architecture/COLLABORATIVE_WORK.md) — frozen by ADR-MP-003

**Reused (not owners):** `ORCHESTRATION` (graph policy; explicit WorkItem context consumption), `UNIFIED_EXECUTION_RUNTIME` (`TaskId`, `RunId`, `AttemptId`, `ExecutionId`, outcomes), `NEXUS` (internal orchestration consumer/producer of Executions — not a Collaborative Work contract dependency), `BACKGROUND_TASKS` (may execute work associated with a WorkItem), `OBSERVABILITY` / `PROOF_RECEIPTS` (provenance consumption).

**Delivered:** WorkItem, Assignment, shared-work lifecycle, concurrency, idempotency, and `WorkItemExecutionLink` provenance — contracts (2A) and implementation (2B…2G).

**Next capability slice:** *(none — MP-2 closed)*. **Historical (at time of earlier slice notes):** MP-5F was once listed here as NEXT; **MP-5F / MP-5 are now ENTERPRISE CERTIFIED / CLOSED**. See [Current Enterprise Maturity Boundary](#current-enterprise-maturity-boundary).

---

### MP-3 - WorkArtifact and WorkArtifactVersion

**Status:** **ENTERPRISE CERTIFIED / CLOSED** — ADR-MP-004 **Accepted**; **architecture decomposition — APPROVED / CLOSED**; **MP-3A…MP-3H — APPROVED / CLOSED**.

**Intent:** Durable collaborative outputs with explicit versioning and provenance, reusable across applications and agents.

**Owning domain:** [`COLLABORATIVE_WORK`](../../architecture/COLLABORATIVE_WORK.md) — frozen by ADR-MP-004

**Frozen semantics:** WorkArtifact aggregate + immutable WorkArtifactVersion; CAS `current_version_id`; atomic create (artifact + first version via `ArtifactPublicationRepository.create_artifact_with_initial_version(...)`); subsequent publish via `publish_version(...)`; typed read/direct ports only for non-authoritative access; neutral `ArtifactContentRef`; principal provenance; optional `ExecutionProvenanceRef`; evidence references version (not owned by CW).

**Reused (not owners):** UCL optimization artifact lifecycle patterns (consumption only); Memory indexing/retrieval; Proof Receipts attestation; optional neutral `ExecutionProvenanceRef`; LKW/channel adapters (consumer mappings only).

**Delivered (gates):** ownership freeze (ADR-MP-004); implementation-ready decomposition (COLLAB-WORK-3).

**New required (implementation):** MP-3A…MP-3H slices per [`COLLABORATIVE_WORK` plan](../../maintainers/plans/COLLABORATIVE_WORK.md) § COLLAB-WORK-3.

| Slice | Scope | Status |
|-------|-------|--------|
| MP-3A | Contracts + invariants + `ArtifactContentRef` | APPROVED / CLOSED |
| MP-3B | Ports + in-memory + `ArtifactPublicationRepository` (atomic initial create + publish) | APPROVED / CLOSED |
| MP-3C | Publication service + MP-1 authority | APPROVED / CLOSED |
| MP-3D | SQLite transactional persistence | APPROVED / CLOSED |
| MP-3E | PostgreSQL + qualification | APPROVED / CLOSED |
| MP-3F | Content storage adapters | APPROVED / CLOSED |
| MP-3G | Execution/evidence integration | APPROVED / CLOSED |
| MP-3H | Final enterprise certification | APPROVED / CLOSED |

**Next active task:** *(none — MP-3 closed)*. **Historical (superseded current-state claim):** earlier notes listed **MP-5F — NEXT**; MP-5F…MP-5H and **MP-5 — ENTERPRISE CERTIFIED / CLOSED**. See [Current Enterprise Maturity Boundary](#current-enterprise-maturity-boundary).

**Architectural implementation slices:** MP-3A contracts → MP-3B ports/publication port (atomic initial create + publish) → MP-3C service + authority → MP-3D SQLite → MP-3E PostgreSQL → MP-3F content adapters → MP-3G execution/evidence → MP-3H closure. MP-3F follows MP-3E (metadata/content-ref qualification does not require live content provider).

---

### MP-4R — Canonical core integration (replaces pre-rebase MP-4 program)

**Status:** **MP-4 — FORMALLY CLOSED** · **MP-4R0…MP-4R8 CLOSED** — ADR-MP-009 **Accepted**; MP-4B/MP-4C/MP-4D **RETIRED**; Evidence adoption = `FunctionalEvidencePersistence` + projection (operation outcome); association fact **not** in frozen Evidence Plane v2 (**non-blocking** limitation). **MP-4D1–D8 CLOSED** · **MP-4 documentation certification — CLOSED**.

**Intent:** Associate collaborative work (WorkItem, WorkArtifact) with **canonical** Decision, Governance/HITL, Execution continuation (`ExecutionContinuationPort`), Evidence, and Diagnostics — without owning Decision lifecycle, Approval/HITL authority, execution state, evidence facts, or diagnostic interpretation.

**MP-4R3 boundary (closed):** Multiplayer does **not** own execution continuation. **`ExecutionContinuationPort`** is the canonical public continuation boundary. Governance/HITL owns authorization. Execution owns lifecycle. Nexus is internal only. **MP-4R3 establishes/adopts boundary and qualification; no artificial Multiplayer continuation runtime was required** — `intergrax/collaborative_work` has no production continuation port caller today.

**Owning domain:** [`DECISION_APPROVAL_GOVERNANCE`](../../architecture/DECISION_APPROVAL_GOVERNANCE.md) (integration hub) · Collaborative Work (MP-2/MP-3 primitives).

**Frozen semantics:** Collaborative **binding/projection** only; anti-substitution invariants retained under canonical owners; contract-first integration; **no public Nexus dependency** from Multiplayer production modules.

**Reused (not owners):** Decision System; Governed Execution / HITL; `ExecutionContinuationPort`; Evidence Plane; Diagnostics; MP-1 authority.

**Legacy removed (MP-4R2):** `intergrax/contracts/approval.py`, `intergrax/approval/` — human judgment via canonical `decision_human_review` + Governance/HITL. MP-4B module **removed** (MP-4R1); `intergrax/contracts/decision/` = Integration SPI only.

**Next active task:** *(none for MP-4 documentation certification — CLOSED)*. **No MP-4R implementation.**

**R7 scope (summary):** architectural/cross-domain E2E on canonical production contracts; binding PostgreSQL separately qualified in **MP-4R4**. Detail: architecture hub § R7 provider scope.

**Association truth vs evidence:** `CollaborativeDecisionBindingRepository` = association truth; Evidence Plane = operation execution facts only. Multiplayer consumes canonical Evidence Plane contracts (`intergrax.contracts.functional_evidence`); it does **not** own evidence persistence or reinterpret frozen `PipelineEvidenceKind` semantics. MP-4R5 delivers **operation execution evidence coverage** for binding create (`OPERATION_OUTCOME` only). Full typed evidence for **WorkItem ↔ DecisionProposalRef** is **not** in frozen Evidence Plane v2 — **deferred platform decision**; no string/artifact workaround (`CollaborativeDecisionBindingAssociationNotRepresentable`). Application wiring: `CollaborativeDecisionBindingApplicationService` + `decision_binding_composition` (contracts injectable at composition root). Primary operation failure remains authoritative when failed-operation-outcome evidence emission fails (best-effort secondary reporting per hosted bootstrap reporter semantics; secondary failure is logged, not propagated over the domain error).

---

### MP-5 - Principal-scoped ContextView

**Intent:** A principal-scoped view over what context is visible and composable for a collaborative actor, built on existing UCL, Context Engineering, Memory, and Knowledge - without relabeling TOKEN-10E or UCL implementation rows as Multiplayer.

**Owning domain:** [`COLLABORATIVE_WORK`](../../architecture/COLLABORATIVE_WORK.md) — **MP-5 ownership — FROZEN** ([ADR-MP-006](../../technical/adr/entries/2026-09-17/ADR-MP-006.md) **Accepted**).

**MP-5A — APPROVED / CLOSED** (architecture / ownership / contract gate only). **MP-5B — APPROVED / CLOSED** (`intergrax/contracts/context_view.py`). **MP-5C — APPROVED / CLOSED** (`intergrax/contracts/context_view_visibility_policy.py`). **MP-5D — APPROVED / CLOSED** — after `ContextViewPolicyDecision`, **source composition ports** (`intergrax/contracts/context_view_source_ports.py`). **MP-5E — APPROVED / CLOSED** — `ContextViewComposer` + `DefaultContextViewComposer` (`intergrax/contracts/context_view_composition.py`, `intergrax/collaborative_work/context_view_composition.py`). **MP-5F — ENTERPRISE SOURCE INTEGRATION CERTIFIED / CLOSED** (B5 adapters: `context_view_source_adapters.py`). **MP-5 — ENTERPRISE CERTIFIED / CLOSED**.

**Reused (not owners):** MP-1 `EffectiveAuthorityRequest` / membership / delegation; UCL lifecycle ports; CE model-facing assembly; Memory recall; Knowledge/RAG retrieval; Token Optimization executors; CE / Evidence provenance for admission audit.

**New required (MP-5B+):** Principal-scoped ContextView contracts, visibility policy, replaceable composition policy and composer ports, reference-first entries, external-consumer least-context projection seam.

**Hard invariants:** `ContextView ≠ storage`; authority before retrieval; fail-closed on unresolved principal/membership/delegation/scope; least-context by design; no Nexus or application ownership of public ContextView contracts.

```text
Principal + Membership + Delegation / Effective Authority (MP-1)
  ↓
ContextView policy (MP-5 — Collaborative Work)
  ↓
ContextView composition (replaceable strategy)
  ├── UCL (lifecycle read — consume)
  ├── Memory (eligible recall — consume)
  ├── Knowledge / RAG (eligible retrieve — consume)
  └── Context Engineering (optional downstream assembly — consume)
  ↓
Principal-scoped ContextView (read projection)
  ↓
consumer (runtime, agent, MP-7 LKW, future MP-8 external projection)
```

| Slice | Purpose | Status |
|-------|---------|--------|
| MP-5A | Ownership, contracts architecture, ADR, docs sync | **APPROVED / CLOSED** |
| MP-5B | Core typed ContextView contracts | **APPROVED / CLOSED** |
| MP-5C | Principal-scope visibility policy | **APPROVED / CLOSED** |
| MP-5D | Source composition ports | **APPROVED / CLOSED** |
| MP-5E | Default composition implementation | **CLOSED** |
| MP-5F | Source adapters / integration | **MP-5F — ENTERPRISE SOURCE INTEGRATION CERTIFIED / CLOSED** |
| MP-5G | E2E / isolation qualification | **CLOSED** (MP-5G-C1 Model B + four-source E2E; MP-5G-C1-R1 runtime `ContextViewScopeCompatibilityPolicy` DI on composer) |
| MP-5H | Final MP-5 enterprise certification | **CLOSED / FINAL CERTIFICATION PASSED** |
| MP-5 | Principal-scoped ContextView capability | **ENTERPRISE CERTIFIED / CLOSED** |
| MP-6 | Collaborative Activity + provenance | **ENTERPRISE CERTIFIED / CLOSED** |

**Threat model (fail-closed):** cross-tenant leak → deny/omit; cross-workspace leak → deny/omit; delegation amplification → deny; private memory leak → omit without explicit promotion; external agent over-sharing → least-context projection; unscoped RAG → scope gate before retrieve; application bypass → contracts only via Tier-0/Tier-1; policy missing → deny/omit.

---

### MP-6 - Collaborative Activity + provenance / evidence linkage

**Intent:** Observable collaborative activity stream linked to provenance and evidence for audit, debugging, and governance.

**Owner:** **COLLABORATIVE_WORK** (MP-6) — **MP-6 ownership — FROZEN** ([ADR-MP-007](../../technical/adr/entries/2026-09-18/ADR-MP-007.md) **Accepted**). **MP-6 — ENTERPRISE CERTIFIED / CLOSED** (**MP-6H — CLOSED / CERTIFIED**). **MP-6A — CLOSED / RECERTIFIED** (**MP-6A-C1** identity/extensibility/timeline hardening). **MP-6B — CLOSED / RECERTIFIED** (**MP-6B-C1** / **MP-6B-C1-R1**). **MP-6C — CLOSED / RECERTIFIED** (`CollaborativeActivityIngestionService`, trusted publisher context, injectable ingestion policy). **MP-6D — CLOSED / RECERTIFIED** (atomic append store). **MP-6E — CLOSED / RECERTIFIED** (scoped read; authorization before provider). **MP-6F — CLOSED / RECERTIFIED** (source integrations). **MP-6G — CLOSED / CERTIFIED** (E2E qualification).

**Reused (not owners):** `RuntimeEvent` / `AgentRunTrace` (OBSERVABILITY), `ProofReceipt` (PROOF_RECEIPTS), `ExecutionProvenanceRef`, `GovernanceEvidenceRef`, Decision/Approval IDs (MP-4 / governance).

**New required:** Typed `CollaborativeActivity`, `CollaborativeActivityTypeId`, `CollaborativeActivitySourceId`, and publication/read/store ports — [`intergrax/contracts/collaborative_activity.py`](../../../../intergrax/contracts/collaborative_activity.py).

**Anti-substitution:** `Collaborative Activity != Runtime Trace`; Activity ≠ observability telemetry; Activity ≠ proof receipt storage.

**MP-6A-C1:** scoped idempotency identity; namespaced plugin activity types and source producers; opaque pagination cursor (append continuation) vs `occurred_at` event-time presentation.

**MP-6A-C1-R1:** `append_position` and `recorded_at` are assigned only at the atomic `CollaborativeActivityAppendStore.append_idempotent(intent)` boundary; duplicate idempotency keys return the original materialized activity without a new position (per tenant/workspace monotonic uniqueness).

**MP-6B-C1:** `CollaborativeActivityAppendIntent` separates producer `requested_durability_class` from policy-resolved `effective_durability_class`; the append store materializes `durability_class` from the intent only; replay with a different effective durability does not mutate the original record.

**MP-6B-C1-R1:** pluginability proof corrected to verify the current AppendIntent contract (`CollaborativeActivityAppendStore.append_idempotent(intent)`).

| Slice | Purpose | Status |
|-------|---------|--------|
| MP-6A | Ownership, contracts architecture, ADR, docs sync | **CLOSED / RECERTIFIED** |
| MP-6A-C1 | Identity, extensibility, timeline semantics | **CLOSED** |
| MP-6A-C1-R1 | Atomic append position / materialization ownership | **CLOSED** |
| MP-6B | Core activity/provenance contracts (runtime hardening) | **CLOSED / RECERTIFIED** |
| MP-6B-C1 | Policy-resolved append intent boundary | **CLOSED / RECERTIFIED** |
| MP-6B-C1-R1 | AppendIntent pluginability / append-store proof | **CLOSED** |
| MP-6C | Publication / ingestion boundary | **CLOSED** |
| MP-6D | Persistence / store | **CLOSED / RECERTIFIED** |
| MP-6E | Scoped read / query | **CLOSED / RECERTIFIED** |
| MP-6F | Source integrations | **CLOSED** (typed adapters → `CollaborativeActivityPublicationPort`; subject to independent audit) |
| MP-6G | E2E / isolation / idempotency qualification | **CLOSED / CERTIFIED** |
| MP-6H | Final enterprise certification | **CLOSED / CERTIFIED** |

---

### MP-7 - LKW reference-product adoption

**Status:** **MP-7A — CLOSED / CERTIFIED** · **MP-7B — TIER-3 MULTIPLAYER CONSUMER BOUNDARY QUALIFIED / CLOSED** · **MP-7C-C1-R1 — CLOSED / CERTIFIED** · **MP-7C-C1 — CLOSED / RECERTIFIED** · **MP-7C — CLOSED / RECERTIFIED** (TIER-3 HOST COMPOSITION & BOUNDARY E2E) · **MP-7D — CLOSED / ENTERPRISE CERTIFIED** · **MP-7 — ENTERPRISE BOUNDARY CERTIFIED / CLOSED**

**Intent:** Prove Tier-3 consumability of Multiplayer via public contracts (reference consumer = LKW-shaped host), then adopt product primitives only through explicit MP-owned integration rows — without transferring ownership to LKW.

**Owning domains:** Tier-3 LKW application (consumer only); platform primitives remain in Collaborative Work / Tier-0 contracts (**MP-INV-30**).

**Architecture gate:** [`MP-7A_LKW_MULTIPLAYER_ADOPTION_ARCHITECTURE_GATE.md`](../../maintainers/qualification/MP-7A_LKW_MULTIPLAYER_ADOPTION_ARCHITECTURE_GATE.md) · [`MP-7B_TIER3_MULTIPLAYER_CONSUMER_BOUNDARY_QUALIFICATION.md`](../../maintainers/qualification/MP-7B_TIER3_MULTIPLAYER_CONSUMER_BOUNDARY_QUALIFICATION.md) · [`MP-7C_TIER3_HOST_COMPOSITION_BOUNDARY_E2E_QUALIFICATION.md`](../../maintainers/qualification/MP-7C_TIER3_HOST_COMPOSITION_BOUNDARY_E2E_QUALIFICATION.md) · [`MP-7D_FINAL_REFERENCE_CONSUMER_BOUNDARY_ENTERPRISE_CERTIFICATION.md`](../../maintainers/qualification/MP-7D_FINAL_REFERENCE_CONSUMER_BOUNDARY_ENTERPRISE_CERTIFICATION.md) · [ADR-MP-008](../../technical/adr/entries/2026-09-19/ADR-MP-008.md) **Accepted** — LKW product workspace **Option B** (`collaborative_workspace_ref`); MP-7B qualifies **boundary consumability**; MP-7C qualifies **Tier-3 host composition boundary E2E**; MP-7D certifies **final Tier-3 consumability boundary** — not Principal/workspace product binding.

**Reused (not owners):** all prior LKW conversation, Ask, and channel capabilities until explicitly integrated.

**New required:** LKW integration contract per adopted primitive; no ownership transfer to LKW.

| Slice | Status |
|-------|--------|
| MP-7A | **CLOSED / CERTIFIED** |
| MP-7B | **TIER-3 MULTIPLAYER CONSUMER BOUNDARY QUALIFIED / CLOSED** |
| MP-7C | **CLOSED / RECERTIFIED** (MP-7C-C1-R1 evaluator contract ownership relocation) |
| MP-7C-C1 | **CLOSED / RECERTIFIED** |
| MP-7C-C1-R1 | **CLOSED / CERTIFIED** |
| MP-7D | **CLOSED / ENTERPRISE CERTIFIED** — Multiplayer Tier-3 consumability boundary |
| MP-7 (program) | **ENTERPRISE BOUNDARY CERTIFIED / CLOSED** (not full LKW product adoption) |
| Deferred product adoption | WorkItem / Assignment / WorkArtifact / Decision / ContextView / Activity / Principal·workspace persistence — outside closed MP-7 boundary |
| MP-8+ | FUTURE — AgentDirectory / advanced collaborative UX |

---

### MP-8 - AgentDirectory / external-agent interoperability

**Intent:** Discover and bind internal and external agents; reuse governed ExternalWork host patterns; place future A2A (or similar) adapters at the integration boundary without transport in core contracts.

**Likely owning domains:** `AGENT_CONTRACTS_AND_ASSEMBLY`, `INTEGRATIONS`, `UNIFIED_EXECUTION_RUNTIME` - **`OWNERSHIP_TO_CONFIRM_BEFORE_IMPLEMENTATION`**

**Reused (not owners):** `ExternalWorkIntegration`, governed external work orchestration, agent assembly contracts.

**New required:** AgentDirectory, interoperability policy, adapter boundary for external agents.

---

### MP-9 - Advanced collaborative UX, notifications, subscriptions, optional realtime

**Intent:** Product-facing collaboration UX, notification/subscription surfaces, and optional realtime or generative UI **only when justified** by MP-1…MP-8 primitives - not as a substitute for them.

**Likely owning domains:** `APPLICATION_HOSTING`, `INTEGRATIONS` - **`OWNERSHIP_TO_CONFIRM_BEFORE_IMPLEMENTATION`**

**Reused (not owners):** `notification_channel`, `conversation_channel`, hosting/runtime presentation layers.

**New required:** subscription model tied to Activity/WorkItem/Decision events where not covered by generic notifications.

---

## Canonical invariants

The following numbered invariants are normative for Multiplayer architecture
and implementation planning.

| ID | Invariant |
|----|-----------|
| **MP-INV-01** | Every meaningful collaborative mutation has an effective Principal. |
| **MP-INV-02** | Agent Principal remains distinct from the delegating human Principal. |
| **MP-INV-03** | Delegation never amplifies authority. |
| **MP-INV-04** | Tenant/workspace identifiers are not authorization proof. |
| **MP-INV-05** | Explicit workspace membership is required where policy requires membership. |
| **MP-INV-06** | Durable workspace-owned Multiplayer state carries `tenant_id + workspace_id` where applicable. |
| **MP-INV-07** | WorkItem != Nexus Task. |
| **MP-INV-08** | WorkItemState != TaskState. |
| **MP-INV-09** | Decision != HITL. |
| **MP-INV-10** | WorkArtifact != UCL OptimizationArtifact. |
| **MP-INV-11** | Principal != AgentDefinition / AgentRun. |
| **MP-INV-12** | AgentDirectory != AgentRegistry. |
| **MP-INV-13** | Nexus does not own membership. |
| **MP-INV-14** | Nexus does not own collaborative WorkItem lifecycle. |
| **MP-INV-15** | Memory is not collaborative source of truth. |
| **MP-INV-16** | Private user memory is never automatically shared. |
| **MP-INV-17** | Context is principal-specific. |
| **MP-INV-18** | External agents receive least context and least delegated authority. |
| **MP-INV-19** | Shared mutable authoritative state uses explicit concurrency control. |
| **MP-INV-20** | Stale writes never silently win. |
| **MP-INV-21** | Meaningful side-effecting commands are idempotent. |
| **MP-INV-22** | Meaningful external side effects remain policy-gated. |
| **MP-INV-23** | Approval/evidence does not itself authorize execution. |
| **MP-INV-24** | `TaskId`/`RunId`/`AttemptId`/`ExecutionId` remain real execution identities; WorkItem links use full four-part `ExecutionProvenanceRef`. |
| **MP-INV-25** | Collaborative Activity != Runtime Trace. |
| **MP-INV-26** | Projections/indexes/activity feeds never become authority sources. |
| **MP-INV-27** | A2A/provider transports do not leak into canonical Multiplayer contracts. |
| **MP-INV-28** | Existing reusable Intergrax mechanisms must be reused before new mechanisms are introduced. |
| **MP-INV-29** | Missing reusable capability requires explicit architecture decision, never silent local workaround. |
| **MP-INV-30** | LKW remains consumer, not owner, of platform Multiplayer primitives. |

### Required ADR decision register

Each decision is required before the relevant implementation:

| ADR | Decision |
|-----|----------|
| **ADR-MP-001** | Collaborative Work Plane ownership |
| **ADR-MP-002** | Principal / Membership / Delegation |
| **ADR-MP-003** | WorkItem vs Nexus Task — Shared Work ownership |
| **ADR-MP-004** | WorkArtifact collaborative ownership and version authority |
| **ADR-MP-005** | MP-4A collaborative ownership (historical; superseded by ADR-MP-009 for lifecycle ownership) |
| **ADR-MP-009** | MP-4 core rebase on canonical enterprise core (MP-4R0) |
| **ADR-MP-006** | Principal-scoped ContextView |
| **ADR-MP-007** | AgentDirectory / external interoperability boundary |
| **ADR-MP-008** | Workspace platformization / LKW migration |

**Status:** ADR-MP-001 and ADR-MP-002 **Accepted**; MP-1 **CLOSED**. **ADR-MP-003 Accepted; implementation COMPLETE** — MP-2 **APPROVED / CLOSED**. **ADR-MP-004 Accepted** — MP-3 **ENTERPRISE CERTIFIED / CLOSED** (**MP-3H — APPROVED / CLOSED**). **ADR-MP-009 Accepted** — **MP-4R0…MP-4R8 CLOSED**; **MP-4 FORMALLY CLOSED**; **MP-4D** documentation certification **CLOSED** (MP-4D1–D8). **ADR-MP-006 Accepted** — **MP-5A — APPROVED / CLOSED**; **MP-5 ownership — FROZEN**; **MP-5B — APPROVED / CLOSED**; **MP-5C — APPROVED / CLOSED**; **MP-5D — APPROVED / CLOSED**. **ADR-MP-008 Accepted** — **MP-7A CLOSED / CERTIFIED**; **MP-7B — TIER-3 MULTIPLAYER CONSUMER BOUNDARY QUALIFIED / CLOSED**; **MP-7C-C1-R1 — CLOSED / CERTIFIED**; **MP-7C-C1 — CLOSED / RECERTIFIED**; **MP-7C — CLOSED / RECERTIFIED**; **MP-7D — CLOSED / ENTERPRISE CERTIFIED**; **MP-7 — ENTERPRISE BOUNDARY CERTIFIED / CLOSED**. ADR-MP-007 remains REQUIRED BEFORE MP-8 RELEVANT IMPLEMENTATION.

---

## Integration boundaries (conceptual)

```text
Principal + Membership + Delegation (MP-1)
  → scopes Shared Work (MP-2) and ContextView (MP-5)

WorkItem + Assignment (MP-2)
  → may produce WorkArtifact versions (MP-3)
  → may bind to canonical Decision (MP-4R4+)
  → emits Activity + evidence (MP-6)

Canonical Decision + Governance/HITL
  → Execution via ExecutionContinuationPort
  → Multiplayer holds references/bindings only (MP-4R)

ContextView (MP-5)
  → UCL + CE + Memory + Knowledge + Token Optimization (reuse)

AgentDirectory (MP-8)
  → ExternalWork reuse
  → future A2A adapter at INTEGRATIONS boundary

LKW (MP-7)
  → consumes MP-1…MP-6 (+ MP-8/9 as needed)
```

---

## Authoring and sync procedure

```text
MP-0 docs (this file + plan hub + README)
  → MP-1+ bounded ownership check per phase
  → update affected docs/project/architecture/<DOMAIN>.md
  → add concrete rows to docs/project/maintainers/plans/<DOMAIN>.md
  → implement smallest domain-owned slice
  → gate + journal
```

**MP-0 explicitly does not edit domain plans.**

---

## Cross-cutting ownership (EQO-W4, `EDER-F-0239`)

One line per area (as of 2026-11-26 @ `646e63953`); "not applicable" lines state the reason.

| Area | Statement |
| --- | --- |
| Tenant & Security | Principal, WorkspaceMembership, Delegation, and `MeaningfulSideEffectAuthorizationPort` fail closed on missing authority or policy (Diagram 3, MP-1/MP-4R); tenant isolation authority is owned by `TENANT-X` and governance seam enforcement by `GOV-X2` (see scope label above; Multiplayer never mints execution or decision authority). |
| Configuration | Composed through application composition roots (`intergrax/applications/_shared/` and Tier-3 consumer wiring such as LKW MP-7) over replaceable public contracts and `CONFIG-X` profiles; repository/provider adapters are not platform ABI. |
| Observability | Collaborative Activity (MP-6) is distinct from technical runtime traces (`MP-INV-25`); technical events, diagnostics, and evidence planes remain owned by [`OBSERVABILITY.md`](../../architecture/OBSERVABILITY.md) and [`DIAGNOSTICS.md`](../../architecture/DIAGNOSTICS.md). |
| Failure & Recovery | Authoritative mutation paths fail closed (`DENY`) when authorization or policy is missing; execution pause/resume, retries, and durable recovery remain owned by canonical Governance/HITL, `ExecutionContinuationPort`, and [`RELIABILITY_FAILURE_AND_HITL.md`](../../architecture/RELIABILITY_FAILURE_AND_HITL.md) (MP-4R). |
| Tests | Slice qualification suites and dossiers cover MP-1..MP-7 certified scopes (`MP-5H`, `MP-6`, `MP-7D`, `MP-FINAL-2`, `MP-FINAL-3`), with unit/qualification tests under `tests/` for `collaborative_work`; MP-8 and MP-9 remain planned/unimplemented. |
