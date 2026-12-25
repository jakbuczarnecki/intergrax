# Capability Marketplace Engine

**Status:** ARCHITECTURE FROZEN (ME-RB1)  
**Audience:** Principal/staff engineers, platform architects  
**Authority:** Current production code, contracts, and architecture gates — not historical audit prose alone.

The **Capability Marketplace Engine** is the single enterprise **discovery / product / acquisition plane** for Agent, Tool, and Skill capabilities. It composes **Capability Catalog** (federated read, query, rank, govern) with **Marketplace** (product listing, publisher/commercial presentation, availability projection). It is **not** lifecycle authority, **not** execution, and **not** a Decision System.

```text
ONE COMMON CAPABILITY MARKETPLACE ENGINE
                │
       ┌────────┼────────┐
       ↓        ↓        ↓
     AGENT     TOOL     SKILL
    vertical  vertical  vertical
       │          │          │
 Agent Dist.  Tool domain  Skill domain
```

**Related canon:** [`CAPABILITY_CATALOG_AND_DISCOVERY.md`](CAPABILITY_CATALOG_AND_DISCOVERY.md) · [`AGENT_DISTRIBUTION.md`](AGENT_DISTRIBUTION.md) · [`TOOLS.md`](TOOLS.md) · [`SKILLS.md`](SKILLS.md) · [ME-RB1 gap register](../maintainers/audits/COMMON_MARKETPLACE_ENGINE_RB1.md)

---

## 1. Purpose

Provide one reusable plane for:

- Federated capability catalog read and discovery (Agent + Tool + Skill).
- Marketplace product surface (listings, publisher/commercial metadata, visibility).
- Governed candidate narrowing (via Capability Catalog governance — not marketplace billing).
- Typed handoff **intent** to domain lifecycle authorities (`intergrax.contracts.marketplace` lifecycle handoff contracts, ME-RB4).

Support **human** consumers (browse, search, inspect) and **machine** consumers (capability need → discover → rank → govern → recommend → handoff) without duplicating engines per vertical.

---

## 2. Non-goals

The Common Marketplace Engine does **not**:

- Install, activate, enable, or mutate runtime registries.
- Materialize agents, invoke tools, or execute skills.
- Act as trust authority, permission grant, billing settlement, or governance engine of record.
- Import or expose **Nexus** or Execution Engine private orchestration.
- Implement AC-4 dynamic agent acquisition lifecycle (Agent Distribution owns that path).
- Replace Integration registry semantics (see IntegrationMarketplaceCatalog classification in RB1 audit).

---

## 3. Common Marketplace Core

Normative composition (implemented slices in parentheses):

| Concern | Owner module | Notes |
| -------- | ------------- | ----- |
| Catalog federation | `intergrax.capability_catalog.federation` | `FederatedCapabilityCatalog`, `CapabilityCatalogSource` |
| Discovery query | `intergrax.capability_catalog.discovery` | `CapabilityDiscoveryQuery` |
| Filtering | Discovery + query contracts | Typed filters, not ad-hoc dict bags |
| Ranking strategy host | `intergrax.capability_catalog.ranking` | `CapabilityRanker` protocol |
| Governed narrowing | `intergrax.capability_catalog.governance` | `CapabilityGovernanceEvaluator` |
| Product listing | `intergrax.marketplace.listing` | Wraps canonical `CapabilityCatalogEntry` |
| Publisher metadata | `intergrax.contracts.marketplace.publisher` | Display-only |
| Commercial metadata | `intergrax.contracts.marketplace.commercial` | Display-only; must not affect rank/govern |
| Provenance | `intergrax.contracts.capability_catalog.provenance` | On catalog entries |
| Availability projection | Discovery evidence + listing views | Not install/enable authority |
| Marketplace visibility | Listing + source identity | Stage 7 private sources |
| Recommendation host | `intergrax.capability_catalog.recommendation` | `CapabilityRecommendationStrategy` (ME-5; governed input only) |
| Lifecycle handoff contracts | `intergrax.contracts.marketplace` + `intergrax.marketplace.handoff` (ME-RB4) |
| Discovery → selection → handoff traceability | `intergrax.contracts.marketplace.handoff_traceability` + `intergrax.marketplace.handoff_traceability` (ME-10) |
| Usage attribution handoff | `intergrax.contracts.capability_metering` | Events ≠ billing |

**Join surface:** `MarketplaceCatalogService` joins Stage-3 discovery candidates with marketplace product metadata keyed by canonical identity.

### 3.1 Canonical end-to-end architecture (visual)

Normative responsibility boundary: Marketplace discovers, narrows, recommends, and hands off **intent**; domain authorities own install/activate/trust/execution. `selection ≠ authorization`, `recommendation ≠ authorization`, `handoff accepted ≠ installed ≠ active ≠ execution`.

```mermaid
flowchart TB
  subgraph providers["Catalog providers (domain + external)"]
    AGP["Agent vertical adapter"]
    TOP["Tool vertical adapter"]
    SKP["Skill vertical adapter"]
    CUS["Custom CapabilityCatalogSource"]
  end

  subgraph ports["Public replaceable contracts"]
    CCS["CapabilityCatalogSource"]
    META["MarketplaceMetadataSource"]
    PROJ["MarketplaceListingProjection"]
  end

  providers --> CCS
  CCS --> FED["FederatedCapabilityCatalog"]
  META --> MCS["MarketplaceCatalogService"]
  PROJ --> MCS
  FED --> MCS

  MCS --> VIS["Visibility filtering"]
  VIS --> SEA["CapabilitySearchStrategy"]
  SEA --> RNK["CapabilityRanker"]
  RNK --> GOV["CapabilityGovernanceEvaluator"]
  GOV --> REC["CapabilityRecommendationStrategy"]
  REC --> SEL["Explicit selection"]
  SEL --> HO["Typed lifecycle handoff"]

  subgraph lifecycle_auth["Lifecycle authority (not Marketplace)"]
    AD["Agent Distribution"]
    TD["Tool domain"]
    SD["Skill domain"]
  end

  HO --> AD
  HO --> TD
  HO --> SD

  EE["Execution Engine — execution authority"]
  AD --> EE
  TD --> EE
  SD --> EE

  subgraph support["Parallel planes (non-authoritative)"]
    OBS["MarketplaceDiagnosticObserver"]
    CAC["CapabilityCatalogSnapshotCache"]
    MAPI["MachineCapabilityAcquisition API"]
    USG["Usage attribution / commercial display"]
  end

  FED -.-> CAC
  MCS -.-> OBS
  MCS -.-> MAPI
  MCS -.-> USG
```

Canonical logical pipeline (same story as the diagram):

```text
Domain / external catalog providers
        ↓
public CapabilityCatalogSource contracts
        ↓
Federated Capability Catalog
        ↓
Marketplace catalog/listing projection
        ↓
visibility filtering
        ↓
search → ranking → governance narrowing → recommendation
        ↓
explicit selection
        ↓
typed lifecycle handoff
        ↓
domain-owned lifecycle authority (Agent / Tool / Skill)
        ↓
Execution Engine (execution only — outside Marketplace)
```

**Not Marketplace:** trust authority, governance engine of record, billing/settlement, Nexus orchestration, or runtime registry mutation.

---

## 4. Agent vertical

**Target model (ME-RB3 aligned):** Agent Marketplace = **Agent vertical over Capability Marketplace**, not a separate marketplace engine.

```text
Agent Distribution catalog (CatalogSourceProvider)
        ↓
AgentCatalogCapabilitySource (read-only adapter)
        ↓
CapabilityCatalogSource → FederatedCapabilityCatalog → MarketplaceCatalogService
```

| Semantics | Classification |
| --------- | -------------- |
| Federated catalog row / discovery identity | **COMMON** (`CapabilityCatalogEntry`, agent adapter) |
| Listing, publisher presentation, commercial display | **COMMON** (marketplace metadata on shared listing) |
| Categories / marketplace browse UX | **COMMON** product (future UI) |
| Trust labels for **execution** | **AGENT DISTRIBUTION** (qualification, attestation) |
| Package/version resolution, install, bind, activate | **AGENT DISTRIBUTION** (AC-3 / AC-4) |
| Dynamic acquisition orchestration | **AGENT DISTRIBUTION** (`dynamic_acquisition.py`) — separate from catalog core |

Adapter: `intergrax.capability_catalog.adapters.agent` maps `CatalogSourceProvider` → `CapabilityCatalogSource` (read-only).

Public product concept: [`AGENT_MARKETPLACE.md`](../overview/AGENT_MARKETPLACE.md) (vertical concept document).

---

## 5. Tool vertical

**Target model (ME-RB3 aligned):** Tool Marketplace = **Tool vertical over Capability Marketplace**.

```text
Tool registry/catalog read (iter_bundles)
        ↓
ToolBundleCatalogSource
        ↓
CapabilityCatalogSource → common engine
```

| Semantics | Classification |
| --------- | -------------- |
| Tool identity in federated catalog | **COMMON** + tool adapter (`tools.registry.catalog` read) |
| Listing / publisher / commercial | **COMMON** |
| Tool profile, registry, runtime, invocation | **TOOL DOMAIN** / **EXECUTION** |
| Permissions, enablement, installation | **TOOL DOMAIN** — not marketplace |

Adapter: `intergrax.capability_catalog.adapters.tool` (+ private enterprise source Stage 7).

**Capability acquisition plane (UCA) is not the Agent Distribution plane.** Dynamic acquisition of agents is Agent Distribution (§4, `dynamic_acquisition.py`). Governed acquisition of tool/capability grants and the qualified marketplace tool hand-off are owned by UCA (roadmap UCA table, row S24-GAP-02). Code at baseline: `intergrax/capability_acquisition/` (10 py, 966 lines), `intergrax/capability_qualification/` (7 py, 765 lines) and 16 marketplace tool modules in `intergrax/tools/` (`marketplace_*.py`, `qualified_marketplace_*.py`; 2,627 lines). Decision and certification records: [`S24_GAP_02_QUALIFIED_MARKETPLACE_TOOL_HANDOFF.md`](../maintainers/architecture/S24_GAP_02_QUALIFIED_MARKETPLACE_TOOL_HANDOFF.md) and [`S24_GAP_02_QUALIFIED_MARKETPLACE_TOOL_CERTIFICATION.md`](../maintainers/qualification/S24_GAP_02_QUALIFIED_MARKETPLACE_TOOL_CERTIFICATION.md). The composition module `intergrax/applications/_shared/uca6c_marketplace_qualified_execution_composition.py` is not referenced outside tests and docs at baseline; this section makes no claim about shipped-host wiring and does not restate the certification status of S24-GAP-02.

Owner paths: `intergrax/capability_acquisition/` and `intergrax/capability_qualification/` (UCA, row S24-GAP-02). Tier boundary (BND-03): this package is Tier-0/Tier-1 code under `intergrax/` and must not import `agents/` or `applications/`; gate tests: `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py`; companion script: `scripts/maintenance/check_agents_no_tier3_imports.py` (Tier-2 agents must not import Tier-3 applications).

---

## 6. Skill vertical

**Target model (ME-RB3 aligned):** Skill Marketplace = **Skill vertical over Capability Marketplace**.

```text
Skill registry/catalog read (iter_bundles + catalog manifests)
        ↓
SkillBundleCatalogSource
        ↓
CapabilityCatalogSource → common engine
```

| Semantics | Classification |
| --------- | -------------- |
| Skill identity, manifest digest in catalog | **COMMON** + skill adapter |
| Composition metadata (required tools/agents) | **SKILL DOMAIN** contracts on entries; listing is **COMMON** |
| SkillResolver, composition, runtime | **SKILL DOMAIN** — no `execute_skill` in marketplace |
| Listing must not imply direct execution | **Normative** — discovery only |

Adapter: `intergrax.capability_catalog.adapters.skill` (+ private skill source).

---

## 6.1 ME-RB3 — Domain vertical alignment (closed)

| Vertical | Domain read surface | Adapter | Common contract | Status |
| -------- | ------------------- | ------- | --------------- | ------ |
| Agent | `CatalogSourceProvider` / `AgentCatalogEntry` | `AgentCatalogCapabilitySource` | `CapabilityCatalogSource` | **aligned** |
| Tool | `tools.registry.catalog` (`iter_bundles`) | `ToolBundleCatalogSource` | `CapabilityCatalogSource` | **aligned** |
| Skill | `skills.registry.catalog` + catalog manifests | `SkillBundleCatalogSource` | `CapabilityCatalogSource` | **aligned** |

Normative stack (all verticals):

```text
domain read surface
        ↓
vertical adapter (capability_catalog.adapters.*)
        ↓
CapabilityCatalogSource
        ↓
FederatedCapabilityCatalog
        ↓
Capability Marketplace Engine (discovery + MarketplaceCatalogService)
```

Proof tests: `tests/unit/marketplace/test_me_rb3_domain_vertical_alignment.py`, adapter tests under `tests/unit/capability_catalog/adapters/`, ME-RB2 plugin proof for custom `CapabilityCatalogSource` without core changes.

**External/custom vertical provider proof:** third-party `CapabilityCatalogSource` + matching `MarketplaceMetadataSource` (no default adapter subclasses) federate with Agent/Tool/Skill builtins and surface as `MarketplaceCapabilityListing` via `MarketplaceCatalogService` — **PASSED** (`test_custom_vertical_provider_appears_in_common_marketplace`).

---

## 7. Human consumers

Supported today via:

- `MarketplaceCatalogService.list_listings` / `get_listing` with optional `query_text` (substring filter on listing fields).
- Federated catalog snapshots for inspect/browse composition in Tier-3 wiring.

**Gap:** No dedicated human-facing API contract bundle (ME-RB1-007) — behavior exists as library surface only.

---

## 8. Machine consumers

**ME-12 (closed):** `MachineCapabilityAcquisitionService` exposes a contract-driven, pluginable acquisition boundary for any machine consumer (Worker, Agent, automation). It orchestrates the **same** marketplace engine as human surfaces — never a parallel machine marketplace.

```text
Machine Consumer
      ↓
MachineCapabilityAcquisitionRequest (CapabilityNeed + CapabilityDiscoveryQuery + MarketplaceQueryContext)
      ↓
MachineCapabilityAcquisitionService
      ↓
Marketplace Engine (visibility → search → ranking → governance → recommendation)
      ↓
MachineCapabilityAcquisitionResponse (governed CapabilityRecommendation only)
      ↓
MachineCapabilityAcquisitionSelection (explicit)
      ↓
MarketplaceDiscoveryHandoffOrchestrator → MarketplaceLifecycleHandoffService (RB4)
      ↓
Domain lifecycle ports (Agent / Tool / Skill)
```

**Hard invariants:**

```text
Machine API != Marketplace Engine implementation surface
Machine API cannot access Marketplace private state (catalog cache/provider internals)
One acquisition response == one coherent catalog view (recommendations + federation completeness)
Selection revalidation may use newer marketplace state but must preserve acquisition correlation
Correlation generated by the platform is the root correlation for acquire → revalidate → selection → handoff
Correlation != authorization
Schema identifiers are unique per public contract
Machine API != Execution Engine / Nexus / Worker orchestration
Recommendation != authorization != installation != activation != execution
Handoff accepted != installed != active != executed
```

**ME-12-C1:** Machine acquisition response metadata (including `catalog_federation_completeness`) is built from the same `MarketplaceIntelligencePipelineResult` view as governed recommendations — never a second catalog snapshot read for the same acquire call.

Contracts: `intergrax.contracts.capability_catalog.CapabilityNeed`, `intergrax.contracts.marketplace.acquisition.*`. Implementation: `intergrax.marketplace.acquisition`.

**Legacy / specialized:** `WorkStageCapabilityNeed` + `work_stage_discovery` remain for Autonomous Work staged loops; AW types are not the canonical machine marketplace API.

---

## 9. Contract architecture

Platform operates on **contracts**, not hardcoded consumers → implementations.

| Layer | Packages |
| ----- | -------- |
| Discovery / identity / query / governance / ranking | `intergrax.contracts.capability_catalog` |
| Catalog source port | `CapabilityCatalogSource` in `intergrax.contracts.capability_catalog` |
| Product metadata | `intergrax.contracts.marketplace` |
| Listing projection SPI | `MarketplaceListingProjection` in `intergrax.contracts.marketplace` |
| Marketplace metadata SPI | `MarketplaceMetadataSource` in `intergrax.contracts.marketplace` |
| Usage attribution | `intergrax.contracts.capability_metering` |
| Default implementations | `intergrax.capability_catalog`, `intergrax.marketplace`, `intergrax.capability_metering` |

**ME-RB2 (closed):** `CapabilityCatalogSource`, `MarketplaceListingProjection`, and `MarketplaceMetadataSource` are public replaceable ports; default implementations remain in implementation packages only.

---

## 10. Plugin architecture

Replaceable variation points (contract-first; defaults are **not** the platform contract):

| Mechanism | Public contract | Default implementation | Custom implementation |
| --------- | --------------- | ---------------------- | --------------------- |
| Catalog source | `CapabilityCatalogSource` (`intergrax.contracts.capability_catalog`) | Domain adapters + `FederatedCapabilityCatalog` | Yes (ME-RB2 custom source proofs) |
| Metadata source | `MarketplaceMetadataSource` | `InMemoryMarketplaceMetadataSource` / federated wiring | Yes |
| Listing projection | `MarketplaceListingProjection` | `DefaultMarketplaceListingProjection` | Yes |
| Search | `CapabilitySearchStrategy` | `DefaultMarketplaceListingTextSearchStrategy` | Yes (ME-5) |
| Ranking | `CapabilityRanker` | Stable identity / keyword rankers | Yes |
| Governance | `CapabilityGovernanceEvaluator` + evidence DTOs | Vertical adapter evaluators | Yes |
| Recommendation | `CapabilityRecommendationStrategy` | `DefaultTopRankedCapabilityRecommendationStrategy` | Yes (ME-5; governed candidates only) |
| Diagnostics observer | `MarketplaceDiagnosticObserver` | `NoOpMarketplaceDiagnosticObserver` | Yes (ME-10) |
| Snapshot / cache | `CapabilityCatalogSnapshotCache` (+ observer ports) | `BoundedInMemoryCapabilityCatalogSnapshotCache` / NoOp | Yes (ME-11) |
| Lifecycle handoff handler | `MarketplaceLifecycleHandoffHandler` + typed payloads | Vertical handlers + `CapabilityHandoffDeliveryService` | Yes (ME-RB4) |
| Availability evidence | typed evidence contracts on catalog entries | baseline availability-preserving evaluator | PARTIAL (evidence depth; not lifecycle authority) |

Do **not** add empty Protocols without semantics (ME-RB2 scope).

**ME-RB1 gaps:** ME-RB1-002, ME-RB1-003, ME-RB1-004 — **closed in ME-RB2**.

---

## 11. Lifecycle handoff (ME-RB4)

Marketplace/catalog discovery **ends** at governed, ranked **candidates** and **selection**; lifecycle mutation remains domain-owned.

**Canonical flow:**

```text
DISCOVERY
  ↓
RANKING
  ↓
GOVERNANCE NARROWING
  ↓
SELECTION (MarketplaceCapabilitySelection)
  ↓
LIFECYCLE HANDOFF (MarketplaceLifecycleHandoffRequest)
  ↓
MarketplaceLifecycleHandoffService → MarketplaceLifecycleHandoffHandler
  ↓
vertical handoff adapter (Agent / Tool / Skill)
  ↓
DOMAIN AUTHORITY (Agent Distribution, Tool domain, Skill domain)
```

**Invariant:** `HANDOFF_ACCEPTED` ≠ installed ≠ active ≠ routable ≠ executed. Handoff outcome describes delegation to domain authority only.

**Contracts:** generic envelope + typed vertical payloads (`AgentLifecycleHandoffPayload`, `ToolLifecycleHandoffPayload`, `SkillLifecycleHandoffPayload`); plugin `MarketplaceLifecycleHandoffHandler`; explicit `LifecycleHandoffResolver` mapping — no global registry, no `dict[str, Any]` bags.

**Agent path:** `AgentMarketplaceLifecycleHandoffHandler` → `AgentMarketplaceLifecycleHandoffPort` (`intergrax.contracts.agent_distribution`) with optional `AgentDistributionAcquisitionBridge` → `DynamicAgentAcquisitionPort`. Typed `DynamicAgentAcquisitionError` maps to `DOMAIN_UNAVAILABLE`; unexpected errors propagate.

**Tool path:** `ToolMarketplaceLifecycleHandoffHandler` → `ToolMarketplaceLifecycleHandoffPort` (`intergrax.contracts.tools`). `ToolLifecycleHandoffUnavailableError` → `DOMAIN_UNAVAILABLE`.

**Skill path:** `SkillMarketplaceLifecycleHandoffHandler` → `SkillMarketplaceLifecycleHandoffPort` (`intergrax.contracts.skills`). `SkillLifecycleHandoffUnavailableError` → `DOMAIN_UNAVAILABLE`.

**Neutral ack:** `DomainLifecycleHandoffAck` / `DomainLifecycleHandoffDisposition` live in `intergrax.contracts.lifecycle_handoff` (handoff ack ≠ lifecycle state). Marketplace service maps only `MarketplaceLifecycleHandlerError` to `HANDLER_FAILED`; programming defects propagate.

Proof: `tests/unit/marketplace/test_me_rb4_lifecycle_handoff.py`, `tests/unit/marketplace/test_me_rb4_handoff_architecture_gates.py`.

---

## 12. Governance boundary

- **Governance narrowing** during discovery: Capability Catalog `CapabilityGovernanceEvaluator` + vertical adapter evaluators.
- **Governance engine of record:** platform Governance contracts — marketplace does not adjudicate enterprise policy alone.
- Marketplace commercial metadata **must not** influence governance or ranking (enforced by separation of imports in architecture gates).

**Ownership (ME-6):** Marketplace **consumes** governed results (`GovernedCapabilityCandidate`). Capability Catalog governance **composes** decision evidence from independent inputs. Trust and availability **authorities remain domain-owned** — catalog governance consumes read-only projections (`CapabilityAgentGovernanceEvidence`, `CapabilityToolGovernanceEvidence`, `CapabilitySkillGovernanceEvidence`, Stage-3 `AvailabilityDisposition`), never Agent Distribution verification, tool runtime state, or skill runtime activation.

**Invariant:** `ranked != admissible`; `trusted != available != policy allowed`. Trust and availability are evidence dimensions — not automatic allow shortcuts.

**Evaluator failure semantics (ME-6-C1):** Fail-closed applies to known contractual evaluator unavailability (`CapabilityGovernanceEvaluatorUnavailableError` → `BLOCKED` + `EVALUATOR_FAILURE` in `STRICT`). Unexpected programming defects remain visible and propagate. Malformed evaluator output remains `CapabilityGovernanceError` (integrity), not `EVALUATOR_FAILURE`.

---

## 13. Decision boundary

```text
Discovery facts
    ↓
Search (CapabilitySearchStrategy)
    ↓
Ranking (CapabilityRanker)
    ↓
Governance narrowing
    ├── policy evidence (tool projection evaluator)
    ├── trust evidence (agent projection evaluator)
    └── availability evidence (baseline availability-preserving evaluator)
    ↓
Allowed / Blocked partition (GovernedCapabilityCandidate | BlockedCapabilityCandidate)
    ↓
Recommendation (CapabilityRecommendationStrategy)
    ↓
Selection → consumer choice / orchestration policy (not marketplace core)
Decision System → semantic decision when required (separate subsystem)
```

`MarketplaceDiscoveryService` orchestrates search → rank via contracts only (no embedded algorithms). Governance narrowing remains a separate Capability Catalog boundary; recommendation consumes only governance-admissible `GovernedCapabilityCandidate` input via `MarketplaceRecommendationService` (never raw ranked candidates).

**Invariant:** Recommendation cannot consume raw discovery or raw ranked candidates.

`MarketplaceCatalogService.list_listings` delegates optional `query_text` to an injected search strategy (default preserves legacy substring semantics).

Marketplace **must not** embed a mini Decision System or a governance engine.

---

## 14. Execution boundary

```text
Marketplace / Catalog
    ↓ CapabilityHandoffEnvelope (ME-10) + lifecycle handoff request (ME-RB4)
Execution public contracts
    ↓
Execution Engine
    ↓ private orchestration
Nexus
```

No catalog/marketplace imports of execution runtime or Nexus (P0 gates).

---

## 15. Nexus boundary

**P0:** Marketplace core and Capability Catalog core **MUST NOT** import `intergrax.nexus` or `intergrax.runtime.nexus` or reference Nexus as lifecycle authority. Enforced by AST gates (`test_marketplace_architecture_gates`, program boundary tests).

Product docs that name Nexus as public runtime must defer to Execution Engine public boundary (see TOOL-MARKETPLACE-RB0 remediations).

---

## 16. Observability and traceability boundary

**ME-10 (implemented):** Marketplace pipeline observability is **contractual, pluginable, and non-authoritative**. Business flow:

```text
Marketplace operation
    ↓ Visibility
    ↓ Search
    ↓ Ranking
    ↓ Governance
    ↓ Recommendation
    ↓ Selection
    ↓ Handoff
    │
    └──→ MarketplaceDiagnosticEvent (typed, immutable)
             ↓
        MarketplaceDiagnosticObserver / sink (pluggable)
             ↓
        external telemetry adapters (out of core scope)
```

Correlation reuses marketplace-scoped `discovery_correlation_id` (and optional `query_correlation_id`) via `MarketplaceObservationContext` — **not** execution `run_id` / Nexus IDs.

Stage diagnostics emit counts, strategy/ranker/evaluator IDs, and evidence **references** only. Handoff traceability additionally binds `CapabilityHandoffEnvelope`, `CapabilityMarketplaceExplicitSelection`, optional `CapabilityHandoffTraceEvidenceConsumer` (observational only), and mandatory `CapabilityHandoffDeliveryAdmission` (delivery idempotency authority).

**ME-10-R1 (implemented):** Canonical handoff integrity hardening:

```text
validate envelope
    → consumer identity (actual delivery consumer is authoritative for downstream_consumer_id)
    → tenant correlation (envelope.tenant_id exactly equals discovery query tenant, including None)
    → delivery admission (provider-neutral; duplicate identical handoff_id suppressed without trace storage)
    → downstream consumer delivery
    → observational trace evidence (best-effort; does not gate business delivery)
```

Delivery idempotency is **provider-scoped idempotent delivery lifecycle** within the configured admission provider (reference in-memory provider is process-local only). **ME-10 does NOT guarantee distributed exactly-once delivery.**

**ME-10-R2 (implemented):** Delivery lifecycle separates reservation from successful delivery:

```text
ABSENT
  → reserve → IN_PROGRESS (RESERVED_NEW)
      ├─ consumer failure → mark_delivery_failed → retry allowed (reservation released)
      └─ consumer success → mark_delivered → DELIVERED
DELIVERED + identical envelope → DUPLICATE_SKIPPED (no consumer)
IN_PROGRESS + concurrent identical → IN_PROGRESS_SKIPPED (no consumer)
consumer success + mark_delivered failure → CapabilityHandoffDeliveryOutcomeUncertainError
```

`CapabilityHandoffDeliveryAdmission` owns `reserve` / `mark_delivered` / `mark_delivery_failed`. `CapabilityHandoffTraceEvidenceConsumer` remains observational only and does not control whether the business consumer runs.

**ME-10-R2-Q1 (reference provider):** Illegal lifecycle transitions raise `CapabilityHandoffDeliveryLifecycleTransitionError` without mutating state. `mark_delivered` is legal only from `IN_PROGRESS` → `DELIVERED`; `mark_delivery_failed` is legal only from `IN_PROGRESS` → `FAILED_RETRYABLE`.

Hard invariants:

```text
Observability != Decision Authority
Diagnostics != Governance
Diagnostics != Metering
Diagnostic sink != Persistence authority
Observer cannot widen visibility
Observer cannot alter recommendation
discovery facts ≠ selection ≠ handoff ≠ execution ≠ usage
handoff ≠ installation ≠ entitlement ≠ billing
HANDOFF_ACCEPTED != INSTALLED != ACTIVE != EXECUTED
```

Default composition uses `NoOpMarketplaceDiagnosticObserver`. Observer failure policy is explicit (`BEST_EFFORT` default; `STRICT` optional). **Not** `RuntimeEvent`, **not** execution lineage, **not** `CapabilityUsageEvent`.

V1 usage events remain at execution/domain boundaries via Capability Metering — not inside marketplace listing or handoff delivery code.

---

## 17. Metering boundary

**Capability Metering** owns usage event shape and consumer ports. Marketplace may attach **display-only** commercial metadata; settlement and billing remain external.

Hard invariants:

```text
usage != pricing
usage != billing
commercial metadata != charge authority
Marketplace != Billing
```

Canonical flow:

```text
Exact capability release (provenance on usage event)
        ↓
authoritative usage producer (domain / execution boundary — not listing views)
        ↓
CapabilityUsageEvent (immutable factual measurement)
        ↓
CapabilityUsageRecorder → CapabilityUsageConsumer (pluggable sink)
        ↓
external metering / billing consumer
```

Marketplace listing/search/recommendation **must not** emit capability usage events (product analytics is a separate concern).

---

## 18. Commercial boundary

Publisher and commercial metadata are **presentation** contracts only (`MarketplaceCommercialMetadata`: labels, display price text, opaque `pricing_reference` — not charge authority). No checkout, purchase, or grant APIs in marketplace package (forbidden API names gated by tests). No `calculate_price`, invoicing, or settlement in marketplace core.

---

## 19. Forbidden flows

1. Marketplace → pip / subprocess / tool runtime registry mutation.  
2. Marketplace → agent install/activate/register.  
3. Catalog core → domain runtime registries (adapters read catalog surfaces only).  
4. Ranking/governance modules → marketplace product contracts (authority separation gate).  
5. Capability Marketplace Engine → Nexus as discovery or lifecycle dependency.

---

## 20. Future Virtual Worker usage

The engine must remain reusable for typed **capability need** requests (required capability, tenant, constraints, risk envelope) **without** importing Autonomous Work implementation. Today `WorkStageCapabilityNeed` proves staged discovery; a marketplace-neutral `CapabilityNeed` contract is **ME-RB12** scope.

---

## 21. E2E target scenarios (roadmap)

| ID | Scenario | Status |
| -- | -------- | ------ |
| **ME-13** | **Marketplace → Agent Distribution → Execution** | **reference production E2E proven** (`testing_support/marketplace_agent_distribution_execution_composition.py`, `tests/integration/marketplace/test_me13_marketplace_agent_distribution_execution_e2e.py`) |
| **ME-14** | **Marketplace → Tool domain → Execution** | **ME-14-C1:** production `DynamicToolAcquisitionService` + `HarnessHostRuntime.execution` E2E (`tests/integration/marketplace/test_me14_c1_tool_acquisition_execution.py`) |
| **ME-15** | **Marketplace → Skill domain → Composition** | **production E2E proven** (`DynamicSkillAcquisitionService`, `tests/integration/marketplace/test_me15_marketplace_skill_composition_e2e.py`) |
| **ME-16** | **Mixed Agent + Tool + Skill acquisition** | **reference production E2E proven** (`testing_support/marketplace_mixed_capability_execution_composition.py`, `tests/integration/marketplace/test_me16_mixed_capability_e2e.py`) |
| ME-17 | Virtual Worker machine consumer | planned |
| ME-18 | Dynamic Organization resource composition | planned |

**ME-13 canonical flow (reference single-process composition):**

```text
Marketplace listing / discovery / governance / explicit selection
    ↓ CapabilityHandoffEnvelope (ME-10)
    ↓ MarketplaceLifecycleHandoffRequest + AgentLifecycleHandoffPayload (ME-RB4)
AgentDistributionAcquisitionBridge → DynamicAgentAcquisitionService (exact release)
    ↓ install → bind → effective roster → materialization → activation (+ registry projection)
AgentRegistryRead (derived projection)
    ↓ public Execution Engine boundary (harness host runtime)
deterministic agent output
```

Reference proof **≠** distributed production HA. Marketplace core still does not install, activate, or execute.

**ME-14 canonical flow (ME-14-C2 execution wiring):**

```text
Marketplace listing / discovery / governance / explicit selection (TOOL vertical)
    ↓ CapabilityHandoffEnvelope (ME-10)
    ↓ MarketplaceLifecycleHandoffRequest + ToolLifecycleHandoffPayload (ME-RB4)
ToolMarketplaceAcquisitionBridge → DynamicToolAcquisitionService (exact release)
    ↓ ToolCatalogProvider SPI + ToolHostLifecycleService activation
ToolRegistry (activation registry + release-aware activation metadata)
    ↓ public application composition (`application_tool_registry` → host environment wiring)
HarnessHostRuntime.execution.execute(Task)
    ↓ canonical Execution Engine orchestration (declarative tool invoker injection owned by runtime)
deterministic tool output
```

**ME-14 invariants:** Tool acquisition is domain-owned; Marketplace never mutates `ToolRegistry`; selected release is exact and fail-closed; registry read retains release identity for audit; execution resolves activated tools through the public host execution boundary — reference fixtures are not lifecycle authority.

**ME-14-C2 hard invariants:** Execution fixtures must not access private Execution Engine internals; tool invoker wiring is owned by canonical runtime composition; activated tool registry enters execution only via public application composition (`application_tool_registry`); proof agents do not own or replace runtime tool invokers.

**ME-15 canonical flow (Skill vertical composition):**

```text
Marketplace listing / discovery / governance / explicit selection (SKILL vertical)
    ↓ CapabilityHandoffEnvelope (ME-10)
    ↓ MarketplaceLifecycleHandoffRequest + SkillLifecycleHandoffPayload (ME-RB4)
SkillMarketplaceAcquisitionBridge → DynamicSkillAcquisitionService (exact release)
    ↓ SkillCatalogProvider SPI + SkillHostLifecycleService binding
SkillRegistry + SkillProfile (binding metadata + enabled skill ids)
    ↓ SkillResolver / resolve_skill_composition_from_profile / SkillExecutionBinding pin
immutable resolved skill pack (snapshot_digest + contribution provenance)
```

**ME-15 hard invariants:** Skill ≠ executable unit; Marketplace never executes Skills; Marketplace never mutates Skill registry authority directly; Skill exact release is preserved through binding; Skill lifecycle/composition is domain-owned; execution may consume Skill-bound context (`SkillExecutionBinding`) but does not execute the Skill itself.

**ME-16 canonical flow (mixed capability composition):**

```text
Common Marketplace (federated catalog: Agent + Tool + Skill listings)
    ↓ explicit governed selections (three CapabilityHandoffEnvelopes)
Agent Distribution  │  Tool acquisition  │  Skill acquisition
    (independent lifecycle authorities — no universal mixed engine)
    ↓ MixedCapabilityCompositionReadiness (read-only gate)
application composition (registry projection + application_tool_registry + application_skill_registry)
    ↓ canonical runtime-owned HostSkillCatalogWiring + Tool invoker injection
HarnessHostRuntime.execution.execute(Task)   ← Task callers never inject infrastructure Skill wiring manually
Agent principal consumes bound Skill context + invokes Tool → deterministic mixed output
```

**ME-16-C1 (canonical skill wiring):** `application_skill_registry` is sufficient public composition input (parity with `application_tool_registry`). Execution injects `HostSkillCatalogWiring` into runtime request metadata; tests must not attach skill wiring on `Task.metadata`.

**ME-16 hard invariants:** Mixed composition does not collapse lifecycle authorities; Agent, Tool and Skill preserve independent identities; execution begins only after all required capabilities are ready; Skill remains non-executable; Marketplace remains discovery/handoff plane only.

Remaining V1 gaps: canonical Tool trust authority (ME-14-C1 uses generic qualification only where applicable), distributed Skill/Tool lifecycle productization, remote marketplace productization.

---

## IntegrationMarketplaceCatalog (classification)

**Answer A:** `IntegrationMarketplaceCatalog` is a **separate bounded-context catalog** (integrations registry + trust score projection). It is **not** a fourth Capability Marketplace vertical. Naming is historical/product. **Do not migrate** in ME-RB1; optional future bridge is a design proposal only.

---

## ME-7 — Publisher / version / provenance (closed)

Canonical identity layers (do not collapse):

```text
Logical capability identity     → CapabilityLogicalIdentity.logical_id (+ kind)
Publisher identity (claim)      → CapabilityProvenance.publisher (not source_id)
Version / release label         → CapabilityProvenance.version_label (opaque; no auto-normalize)
Source identity                 → CapabilitySourceIdentity (catalog/discovery origin)
Integrity reference             → CapabilityProvenance.content_digest (opaque; compare exact)
Trust verdict                   → governance evidence (ME-6; not provenance)
```

Stage-3 discovery key (`CapabilityIdentityKey`) is **source-qualified logical identity** — it intentionally excludes version and publisher. Exact released artifact addressing uses `CapabilityReleaseIdentity` (parallel contract) built from `CapabilityCatalogEntry` provenance facts.

```text
Domain/source authority
      ↓
publisher + version + provenance (CapabilityProvenance on CapabilityCatalogEntry)
      ↓
FederatedCapabilityCatalog (merge fail-closed on discovery-key conflicts)
      ↓
Marketplace listing projection (preserve; never rewrite canonical facts)
      ↓
search / rank / governance / recommendation (validators preserve catalog_entry)
      ↓
selection / lifecycle handoff (MarketplaceCapabilitySelection.capability)

facts preserved unchanged end-to-end
```

**Release multiplicity (Model A — one canonical release per snapshot row):**

```text
DISCOVERY IDENTITY (Stage-3 / federation merge key)
  kind + source_id + source_kind + logical_id
        ↓
  exactly one canonical CapabilityCatalogEntry per federated snapshot row
        ↓
RELEASE FACTS (audit / handoff — not merge key)
  publisher + version_label + content_digest + package_reference
        ↓
CapabilityReleaseIdentity (parallel exact-release contract)
```

Capability Catalog stores **one canonical discoverable release** per source-qualified logical identity in a snapshot. It is **not** a multi-version release history registry, artifact registry, or package repository.

- Same discovery identity with differing catalog facts → `CapabilityCatalogIdentityConflict` (fail-closed; no silent last/first wins).
- Publisher identity does not partition discovery identity. Conflicting publisher claims for the same discovery identity fail closed.
- Version identity does not partition discovery identity. Conflicting release facts for the same discovery identity fail closed.
- `CapabilityReleaseIdentity` provides exact release audit identity, not discovery multiplicity.
- Multiple releases may appear as distinct catalog rows **only** when discovery identity differs (e.g. different `source_id`, or intentionally distinct `logical_id` rows — not semver coexistence under one logical id).
- A newer snapshot/read cycle may replace the surfaced release (v1 → v2) without both coexisting in one snapshot.

Proofs: `tests/unit/marketplace/test_me7_publisher_version_provenance.py`.

**Gap (out of scope):** historical / simultaneous multi-version release registry under one source-qualified logical identity → future design if product requires Model B.

---

## ME-8 — Commercial & metering boundary (closed)

| Concern | Contract / port | Marketplace role |
| ------- | ----------------- | ------------------ |
| Usage fact | `CapabilityUsageEvent` | None (no emission on discovery) |
| Metering sink | `CapabilityUsageConsumer` / `CapabilityUsageRecorder` | Handoff only via external adapters |
| Commercial display | `MarketplaceCommercialMetadata` | Presentation on listings |
| Pricing / invoice / settlement | External billing domain | **Forbidden** in marketplace core |

`CapabilityUsageEvent` carries source-qualified identity, frozen provenance (release facts), tenant, optional run/task correlation, and integer `quantity` — never monetary authority fields.

Proofs: `tests/unit/marketplace/test_me8_commercial_metering_boundary.py`, `tests/unit/contracts/capability_metering/test_capability_metering_contract_import_gates.py`, Stage-13 metering tests.

**Gap register (out of scope):** full billing consumer SPI and financial ledger integration remain outside Capability Marketplace Engine.

---

## ME-9 — Multi-Tenant / Private Marketplace (ME-9-C1 correction)

Marketplace visibility is **explicit**, **typed**, and **fail-closed**. It is not IAM, not organization directory, not execution entitlement, not governance, and not commercial classification.

**Invariants:**

- **Tenant scope ≠ organization scope** — no inference between them.
- **Visible ≠ authorized** to install, activate, or execute.
- **Visibility narrowing ≠ governance admissibility** — independent layers.
- **Private Marketplace** = same Marketplace Engine + authorized `MarketplaceQueryContext` + visibility narrowing (not a second engine).

```text
Federated catalog (single federated truth)
      ↓
Marketplace query + MarketplaceQueryContext (caller-authorized tenant_id / organization_id)
      ↓
Marketplace visibility narrowing
      ↓ hard scope isolation (non-disableable)
      ↓ optional MarketplaceVisibilityPolicyExtension (restrict only; never widen)
Search (CapabilitySearchStrategy / listing text search)
      ↓
Ranking (CapabilityRanker — only visible candidates)
      ↓
Governance narrowing (CapabilityGovernanceEvaluator)
      ↓
Recommendation (CapabilityRecommendationStrategy)
      ↓
Selection / lifecycle handoff
```

| Scope | Semantics |
| ----- | --------- |
| `PUBLIC` | Discoverable by any marketplace caller (still subject to governance) |
| `TENANT_PRIVATE` | Discoverable only when `MarketplaceQueryContext.tenant_id` matches listing `tenant_id` |
| `ORGANIZATION_PRIVATE` | Discoverable only when `MarketplaceQueryContext.organization_id` matches listing `organization_id` |

Listings without `visibility` metadata default to **PUBLIC** (backward compatible). Missing tenant context excludes `TENANT_PRIVATE`; missing organization context excludes `ORGANIZATION_PRIVATE` — **PUBLIC only** when both scope ids are absent.

Platform tenant identity for discovery scope reuse: `CapabilityDiscoveryScope.tenant_id` (catalog) remains separate from `MarketplaceQueryContext` (marketplace product visibility).

Proofs: `tests/unit/marketplace/test_me9_multi_tenant_private_marketplace.py`, `tests/unit/contracts/marketplace/test_marketplace_visibility_contracts.py`.

---

## ME-11-C1 — Cache observability and metadata freshness (correction)

Snapshot cache materializes **canonical capability snapshots only** (pre-visibility). External cache plugins are untrusted infrastructure: cached values must pass integrity validation (`COMPLETE` federation, `source_ids` match cache key) before a HIT is observed or returned; invalid entries fall back to authority under `FALLBACK_TO_AUTHORITY` or raise `CapabilityCatalogSnapshotCacheIntegrityError` under `PROPAGATE`.

Cache lifecycle observers are **non-authoritative** (`CapabilityCatalogSnapshotCacheObserverFailurePolicy.BEST_EFFORT` default): observer failure must not change hit/miss/write/invalidate outcomes or the returned snapshot.

`MarketplaceCatalogService` reconciles marketplace product metadata to the **same** canonical snapshot used for each request (list/detail/search join) — construction-time metadata indexes are forbidden; stale metadata must never widen access.

Default generation tokens `()` mean cache identity changes when federation source composition changes or on explicit `invalidate_cached_snapshot()` / custom generation policy — **not** automatic detection of arbitrary in-source content changes without generation or invalidation.

Proofs: `tests/unit/marketplace/test_me11_c1_cache_observability_metadata_freshness.py`, `tests/unit/marketplace/test_me11_scale_resilience_caching.py`.

---

## ME-11 — Scale / resilience / caching (closed)

Canonical read path with optional materialized snapshot cache **before** visibility narrowing:

```text
CapabilityCatalogSource contracts
      ↓
optional source-resilience policy (STRICT_COMPLETE default; ALLOW_PARTIAL explicit)
      ↓
FederatedCapabilityCatalog → validated immutable CapabilityCatalogSnapshot
      ↓
optional pluginable CapabilityCatalogSnapshotCache (NoOp default)
      ↓
MarketplaceCatalogService
      ↓
visibility → search → ranking → governance → recommendation
```

**Hard invariants:**

```text
Cache != Authority
Cache != Governance
Cache != Visibility policy
Partial availability != implicit success
Resilience != error swallowing
Stale data must not widen access
Cache failure must not redefine business result
```

Snapshot cache keys are federation-scoped (`source_ids` + optional generation tokens) — never tenant/org post-visibility results. Cache write occurs only after a **complete** validated snapshot is produced. Partial snapshots are not cached and are not accepted as valid cache hits. Programming defects from sources or cache plugins propagate; expected source outages use `CapabilityCatalogSourceFailure` and federation policy. Fresh canonical snapshot + stale marketplace metadata is forbidden.

Proofs: `tests/unit/marketplace/test_me11_scale_resilience_caching.py`, federation updates in `tests/unit/capability_catalog/test_federation.py`.

**Gap register (future):** distributed cache adapter, distributed invalidation, single-flight refresh, circuit breaker, adaptive retry, large-scale benchmark, multi-region consistency.

---

## Architecture gates (ME-RB1)

Enforced in tests:

- `tests/unit/docs/test_capability_marketplace_canonical_documentation_gates.py` (ME-18-DOC-Q1 canonical doc invariants)
- `tests/unit/marketplace/test_marketplace_architecture_gates.py`
- `tests/unit/marketplace/test_common_marketplace_engine_rb1_gates.py`
- `tests/unit/capability_catalog/test_architecture_gates.py`
- `tests/unit/marketplace/test_me_rb3_domain_vertical_alignment.py`
- `tests/unit/marketplace/test_me_rb2_plugin_architecture.py`
- `tests/unit/marketplace/test_me7_publisher_version_provenance.py`
- `tests/unit/marketplace/test_me8_commercial_metering_boundary.py`
- `tests/unit/marketplace/test_me9_multi_tenant_private_marketplace.py`
- `tests/unit/marketplace/test_me11_scale_resilience_caching.py`
- `tests/unit/contracts/capability_metering/test_capability_metering_contract_import_gates.py`
- `tests/unit/architecture/test_capability_catalog_v1_program_boundaries.py`

Program packages must not import `intergrax.runtime`, applications, or Nexus; marketplace must not import Agent Distribution implementation.
