# SCENARIO-FACTORY-X product roadmap (canonical entry)

**Status: ACCEPTED. Active once `development` contains the finalization change that adds OD-SFX-ROADMAP-ACCEPTANCE.md (the follow-up to PR #1057), on `development` and every ref cut from it; a candidate for activation until then. Authorizes no work.**

**Authority switch rule:** The Operator accepted this SFX roadmap set ([acceptance record](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md)). The acceptance takes effect once `development` contains the finalization change that adds the acceptance record (the follow-up to pull request #1057). Until `development` contains it, the set is a candidate for activation and the master plan is the normative plan, also on a feature branch that already carries this text. From then on the set is the single source of truth for SFX, on `development` and on every ref cut from it, and [`SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) is superseded as a plan, binding only in the annex ranges of the source register. At no time are two plans normative.

This document states WHAT SFX must deliver. A mandate states what is authorized; the shared Execution Environment states how work is carried out ([`POLICY-HIERARCHY.md`](../../../../governance/POLICY-HIERARCHY.md)). Preparing, reviewing, merging or accepting this document starts no work; the Operator's order does. [OD-SFX-22](scenario_factory_x/operator_decisions/OD-SFX-22.md) records the start order of 2026-12-26 for implementation on an isolated branch, which begins once PF-4 (custody of the GEN set) is settled. Use of real gated mechanisms, activation, publication on `development` and final acceptance stay not authorized until the gates of section 3.2 are recorded as met.

Companion documents of the set: [requirement trace](SCENARIO_FACTORY_REQUIREMENT_TRACE.md) · [progress register](SCENARIO_FACTORY_PROGRESS_REGISTER.md) · [Operator decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md) · [source register and cut-over contract](SCENARIO_FACTORY_SOURCE_REGISTER.md). Acceptance: [OD-SFX-ROADMAP-ACCEPTANCE](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md). Evidence dossier: [`SFX_INDEX.md`](scenario_factory_x/SFX_INDEX.md).

Baseline of every status in the set: audit baseline `266357417e253c1b3cb39a5b1175ef8b152dbba7`, actual base `2562ca78c` (#1046 and #1048 reconciled; documentation only, no recorded gate or SFX status changed). Later integration head `78e10d66a`: the commits after the base touch no SFX source.

Abbreviations: **MP** = SFX master plan. A citation "annex MP §n" or "annex" points to detail that binds only within the section or ID range, class and precedence fixed in the [source register](SCENARIO_FACTORY_SOURCE_REGISTER.md); a cited file that the register does not class as `NORMATIVE_ANNEX` is reference only. Annexes are not a master plan. Procedural rows and tool-specific wording are never binding through an annex (section 12).

## 1. Product goal

SFX turns a business problem into a specified, built, sandbox-executed, business-evaluated, improved and deliverable scenario, composed only from existing platform mechanisms. It is not an agent generator, a code generator, an application generator or an IDE toolkit; those are at most parts of it. A code pass is never a business pass.

### 1.1 Full product cycle

| # | Stage | Result the user gets | Contracts | Canonical units |
|---|---|---|---|---|
| 1 | Business Problem | Stated problem, untrusted free text | CON-01 | SFX-U01, SFX-U05, SFX-U17 |
| 2 | Source Intake | Provenance, classification and rights of every source | CON-R2-03 | SFX-U04 |
| 3 | Discovery | Adaptive interview, editable understanding | CON-02, CON-12 | SFX-U05, SFX-U02 |
| 4 | Measurable Goals | Goals and acceptance criteria; missing acceptance truth blocks | CON-01, CON-03 | SFX-U05, SFX-U01 |
| 5 | Specification | Validated, versioned business specification | CON-03 | SFX-U05 |
| 6 | Capability Resolution | Closed-world resolution of needs to platform capabilities, with gaps | CON-04 | SFX-U06 |
| 7 | Blueprint | Versioned composition, L2 profile, integration plan, test plan, human approval | CON-05, CON-06, CON-07, CON-13 | SFX-U06, SFX-U07 |
| 8 | Engineering Handoff | Scaffold baseline, or SEF-X engineering through a human-submitted intent | CON-08, CON-15 | SFX-U08, SFX-U09, SFX-U13; delegated: SFX-U22 |
| 9 | Canonical Runtime Execution | L2 sandbox runs only through `execute_scenario_task` and the Intergrax Runtime | CON-09 | SFX-U10, SFX-U11 |
| 10 | Business Evaluation | Independent business oracles and verdict, separate from the code verdict | CON-R2-05, CON-16 | SFX-U12 |
| 11 | Candidate Improvement | Hypothesis, next candidate, champion comparison without security regression | CON-R2-04, CON-R2-06 | SFX-U20; bounded loop: SFX-U23 |
| 12 | Reporting, ROI and Delivery Package | Business report, sourced ROI, portable package, catalog entry, admission dossier | CON-09, CON-10, CON-11, CON-14, CON-17 | SFX-U18, SFX-U26, SFX-U27 |

Stage authorization, owner and gate per stage: [R2 lifecycle stage specification](scenario_factory_x/r2/SFX_R2_LIFECYCLE_STAGE_SPEC.md). Annexes: MP §7.3-§7.10, §8, §18.1-§18.4.

### 1.2 Execution modes

| Mode | Who drives | Preconditions |
|---|---|---|
| `MANUAL` | The user performs every stage; SFX records and validates | GATE-SFX-ENTRY for activation |
| `ASSISTED` | SFX proposes; a human approves; a human submits every engineering intent (HO-2) | as above; GATE-SEF-CONSUME for agentic engineering |
| `BOUNDED_AUTONOMOUS` | SFX drives improvement iterations inside a human-issued grant | OD-SFX-R2-01, OD-SEF-R2 and SEF acceptance; until then not activatable |

L2 sandbox operations need approval in `MANUAL` (a separate approval) and `ASSISTED` (per approval); in `BOUNDED_AUTONOMOUS` they run under the pre-approved grant. SFX-INV-R2-01: a mode never elevates the authority level; L3 and production effects remain forbidden in all modes.

Annexes: [R2 mission specification](scenario_factory_x/r2/SFX_R2_AUTONOMOUS_MISSION_SPEC.md) (SFX-INV-R2-01..03), MP §18.2.

### 1.3 Authority levels and the end of the SFX lifecycle

- L0 read-only, L1 proposal-only, L2 sandbox-executable (LAB, fixture adapters, budgets, egress deny), L3 production. **SFX never grants L3 and holds no L3 credentials.**
- Lifecycle: `DRAFT -> DISCOVERED -> SPECIFIED -> BLUEPRINTED -> APPROVED -> BUILDING -> BUILT -> SANDBOX_TESTED -> SANDBOX_CERTIFIED -> ADMISSION_DOSSIER_READY`. `APPROVED` needs a human decision binding; `SANDBOX_CERTIFIED` needs a verifier that is not the implementer; a failed job returns to `APPROVED` with no retry beyond policy; improvement creates a new blueprint version.
- The authoritative state is the Collaborative Work lifecycle record, not document frontmatter.
- **SFX-INV-01:** generated code is never a certified scenario.
- Product certification certifies the factory only. Production admission of a generated scenario is outside SFX: SCENARIO-GATE CLOSED, an admission decision by the OD-SFX-13 owner, PROD-Q live qualification per integration, and a STRICT+PRODUCT host with revision-bound authority (MP §14).

## 2. Architecture boundaries

### 2.1 Option B

| Layer | Location | Role |
|---|---|---|
| Tier-2 | `agents/scenario_factory` | The single semantic implementation: service layer, contracts, canonicalizer, agents (STAGING), resolver, blueprint composer, integration setup, handoff port, qualification and security gates, reporter, catalog sidecar, persistence adapters |
| Tier-3 | `applications/scenario_studio_application` | Doors only: Studio API v1, `sfx` CLI, MCP surface with explicit allowlist, React + TypeScript + Vite SPA |

Neither package exists at the baseline. Rejected: a new core domain in `intergrax/`; an external product; IDE-only delivery (a subset of B). Import direction stays `intergrax/` -/-> `agents/` -/-> `applications/`. ADR-SFX-001 records this and is **Proposed**.

### 2.2 One owner per semantic

| Semantic | Owner |
|---|---|
| Business problem, mission, specification, blueprint, business evaluation, candidate comparison, handoff package semantics | SFX |
| Engineering execution, engineering job state, workspace lease, verification evidence | SEF-X (consumed after GATE-SEF-CONSUME; SFX holds references only) |
| Scenario execution | Intergrax Runtime (`execute_scenario_task` -> `HostTaskExecutionPort` -> NexusLoop -> PolicyEngine -> ToolRuntime) |
| Work items, artifact versions, content store, decision bindings | Collaborative Work |
| Sessions | `SessionManager` / `SessionStorage` |
| Checkpoints, scheduling, DLQ | Long-running execution |
| Evidence, usage, observability | Evidence plane |
| Capability catalog and gap classes | Federated capability catalog and UCA |
| Production admission | SCENARIO-GATE, PROD-Q, OD-SFX-13 owner |

SFX adds **no** second Nexus, ToolRuntime, memory, persistence store, contract registry, authorization authority, engineering engine, FSM or production admission. The R2 mission lifecycle is a **projection** of artifact versions and SEF job references, not a second state machine. `ApplicationManifest`, `ApplicationPackage` and `ApplicationGraphSpec` do not change; the catalog is a Tier-2 sidecar, metadata only. Annexes: MP §7.3, §7.5, §7.6, §18.1.

### 2.3 Engineering modes and handoff

One `EngineeringHandoffPort`, two modes:

- `DETERMINISTIC_SCAFFOLD`: fill from an approved blueprint with the existing scaffold tools, no LLM; the same blueprint digest gives the same tree digest. A scaffold is not a POC. A scaffold-only result can never reach `SANDBOX_CERTIFIED` with business logic (MP §3.1).
- `AGENTIC_ENGINEERING`: SEF-X builds business logic, tests and evidence; only after GATE-SEF-CONSUME.

| ID | Handoff certification criterion |
|---|---|
| HO-1 | The bundle references the blueprint digest; every artifact digest in the delivery manifest is reproducible |
| HO-2 | Only a human submits an intent; SFX never auto-submits. Binding until OD-SEF-R2 and SEF acceptance |
| HO-3 | The SFX job record links the SEF `job_id` by reference; no copy of the SEF state machine |
| HO-4 | The package passes `scenario_architecture_conformance` and the SFX gates |
| HO-5 | SEF `failed` / `paused` map to SFX `FAILED` / `WAITING`; no silent retries |
| HO-6 | Merge of generated code stays an Operator action |
| HO-7 | Evidence is pinned to exact SHAs and enters the SFX SHA ladder |

### 2.4 Parity of the doors

The table is a summary. Annex MP §7.7 holds the detail, including how each rule is verified.

| ID | Rule |
|---|---|
| PC-1 | One schema set generated from the Tier-2 contracts |
| PC-2 | All doors call the same service functions; identical invalid input gives an identical `sfx.error` code |
| PC-3 | One authorization path (harness principal -> tenant reconciliation -> PolicyEngine); offline CLI limited to L0/L1 on local files |
| PC-4 | Identical artifact identity, lifecycle transitions and side effects |
| PC-5 | Canonical form RFC 8785; `canonical_digest = sha256(canonical form)`; LLM stages compared by replay |
| PC-6 | API v1 = MCP tool set v1 = CLI v1, 1:1, one version constant |

## 3. Gates and dependencies

### 3.1 Dependency classes

| Class | Meaning |
|---|---|
| Product input | One unit consumes another unit's result; the only dependency between units (section 4). An implemented, not yet verified result is sufficient to build on; acceptance needs the accepted result |
| External gate | A condition owned outside the unit that must hold before the unit uses the gated mechanism, is activated, published on `development` or finally accepted (section 3.2) |
| Operator decision | Needs a decision in the [decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md), for the purpose stated at the unit |
| Qualification | Must be green before the evidence of a unit counts; never an entry condition for the work that produces that evidence |
| Final certification | Consumes the evidence at certification and closure; never an entry condition for the work that produces it |

### 3.2 Gates

The external gates do not hold back independent implementation on an isolated branch against the owner's published contracts ([OD-SFX-22](scenario_factory_x/operator_decisions/OD-SFX-22.md); [delivery specification](../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md) section 1.8b). One condition also holds back the start of factory code: PF-4, custody of the GEN set. The conditions of the gates are unchanged; a verdict stays "not met" until every condition holds, and no substitute for a gated mechanism is final evidence.

| Gate | Class | Conditions |
|---|---|---|
| ARCH-FREEZE CLOSED | External gate (inside GATE-SFX-ENTRY) | Owned by [ARCH-FREEZE](ARCH_FREEZE_ROADMAP.md). Not confirmed closed at the baseline |
| GATE-SFX-ENTRY | External gate of every unit except the pre-implementation item SFX-U38 | ARCH-FREEZE CLOSED; ADR-SFX-001..006 Accepted (OD-SFX-06); OD-SFX-05, 09, 14 signed; capability inventory re-pinned at `FREEZE_CERTIFICATION_SHA`; GEN set sealed; PF-3 settled (walkthrough of IDE Toolkit v0 on the REF-1 problem text by an independent session in the role of the Operator, [OD-SFX-26](scenario_factory_x/operator_decisions/OD-SFX-26.md), result recorded); PF-4 settled (GEN set under restricted access, custody outside agent workspaces, integrity re-confirmed, record updated by an entitled owner; a matching digest is no evidence of restricted access). PF-3 was settled on 2026-12-30 by a `SIMULATED` walkthrough of the published toolkit v0 ([record](scenario_factory_x/SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md#pf-3-walkthrough-4-simulated-2026-12-30)); PF-4 was settled on 2026-12-27 by [OD-SFX-23](scenario_factory_x/operator_decisions/OD-SFX-23.md) (F-04). A further adopted external gate, GATE-INTELLIGENCE-CONSUME, applies to every unit that carries GATE-SFX-ENTRY (section 3.4) |
| GATE-SEF-CONSUME | External gate of the units that consume SEF-X (assisted and delegated handoff, agentic reference runs) | ADR-SEF-001 Accepted; OD-SEF-04 (FSM to ticket binding) resolved; CON-N-01..05 and CON-E-01/02/04/05 implemented; SEF GATE-SEF-FULL; SEF scoped B6 (T-P12-003); OD-SFX-10 signed; SEF records SFX as intake consumer (C-SEF-01); dispositions of C-SEF-01, C-SEF-02 and C-SEF-03 (MP §3.3-§3.4) |
| GATE-INTELLIGENCE-CONSUME | External gate of every unit that carries GATE-SFX-ENTRY (37 units, SFX-U01..SFX-U37; SFX-U38 excluded) | Opened by the W9 closure order of INTELLIGENCE-X (master plan section 5); not part of GATE-SFX-ENTRY; additive: a unit that also carries GATE-SEF-CONSUME needs both gates. Adopted by [`OD-II-W0-06-ADOPTION-01`](intelligence_x/w0/II-W0-06_OPERATOR_ADOPTION_DECISION.md) (AM-07, AM-08); the gate is not reached |
| GATE-SFX-FULL | Final certification, evaluated by SFX-U36; never an entry condition | REF-1 (full scope with three-way matching), REF-2, REF-3 and the GEN set verified end to end in `AGENTIC_ENGINEERING` on Accepted and certified SEF-X mechanisms (GATE-SEF-CONSUME including GATE-SEF-FULL and SEF scoped B6); HO-1..7 green; network restriction proven (C-SEF-02). Scaffold-only runs do not count |
| Internal demo gate | Qualification of demonstration use | Satisfied by the SFX-U18 evidence; sandbox POC packaging only; not factory certification |

### 3.3 Cross-program dependencies

| Program | Relation |
|---|---|
| SEF-X | SFX consumes it; one-way edge (OD-SFX-10 open); SEF-X does not depend on SFX. Open conflicts C-SEF-01..03 (the `GATE-SEF-CONSUME` dispositions, chosen by OD-II-W0-06-G6-CLOSURE-01): C-SEF-01 (consumer registration), C-SEF-02 (egress enforcement is optional on the SEF side), C-SEF-03 (`VerificationRecord` has no SEF task); and C-SEF-04 (READINESS kit coupling) |
| Enterprise Campaign / ECAP | Every post-freeze wave is re-bound: ECAP A1-A8 delta audit, D1-D6 classification, IIAC ACT-N11 audited re-bind, independent review. One consolidated binding record at the qualification SHA names every wave it covers ([OD-SFX-22](scenario_factory_x/operator_decisions/OD-SFX-22.md)). C-ECAP-01 (ECAP section 16 applicability) is OPEN and blocks the certification re-bind in SFX-U36 until OD-ECAP-16 |
| Integrax Intelligence | Consumer relation; additive rule for historical SFX-P5+ work accepted by the SFX owner and adopted (IX-R02) under [`OD-II-W0-06-ADOPTION-01`](intelligence_x/w0/II-W0-06_OPERATOR_ADOPTION_DECISION.md) (section 3.4, SC-10). II-W8-07 delivers a consumer contract with a reference adopter, not an SFX product build. INTELLIGENCE-X does not depend on completing SFX |
| Adaptive Harness Evolution | No SFX entry dependency: the [AHE roadmap](../plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md) states that AHE completion is not a mandatory prerequisite for starting Scenario Factory. Optional consumption through accepted public contracts, no private adaptive harness; AHE-W8-03 (Scenario Factory integration) is AHE-owned work and adds no SFX unit or gate |
| SCENARIO-READINESS-X | Runs in parallel; SFX does not block it, defines no Delivery Kit template and does not duplicate its settlement reference (C-RDY-01). Consuming its kit templates later is optional and adds no SFX dependency |
| SCENARIO-GATE | SFX is not a predecessor; the gate is needed only for production admission of a generated scenario |
| PROD-Q | Live provider qualification per integration before any production use |

Only the gates of section 3.2 are binding cross-programme dependencies of the graph; a shared platform alone creates none. Adopted, gate not reached: `GATE-INTELLIGENCE-CONSUME` (section 3.2, section 3.4). Real integrations: SEF-X consumption, and SCENARIO-GATE and PROD-Q for production admission outside SFX. Optional later consumption: Adaptive Harness Evolution and READINESS kit templates. The recorded findings II-FIND-11 and II-FIND-12 were reconciled after the adoption: II-FIND-12 by AM-09 and II-FIND-11 by AM-12 (PR #1887, merge `55eff1a9b4053c8dabbeaa4dfbe451c90406a2ef`).

### 3.4 Adopted dependency: GATE-INTELLIGENCE-CONSUME

Since the adoption below it is a gate of this roadmap: an external gate of every unit that carries GATE-SFX-ENTRY (section 3.2 and the `External gate` row of each unit; SFX-U38 is not gated). It is not part of GATE-SFX-ENTRY itself. Adoption record: **adopted** on 2026-12-13 by the Operator, also acting as SFX owner (D-4, D-4a, D-4b), under [`OD-II-W0-06-ADOPTION-01`](intelligence_x/w0/II-W0-06_OPERATOR_ADOPTION_DECISION.md) (package `II-W0-06_ADOPTION_PACKAGE.md` @ `a28cf1d2`). The independent G6 audit of II-W0-06 was accepted as CONDITIONAL PASS under `OD-II-W0-06-G6-CLOSURE-01` (2026-12-13); the gate is not reached.

- Accepted record: [`T-IGX-079-F`](../../../../governance/tickets/T-IGX-079-F.md) R8 (2026-12-04): the work then numbered SFX-P5+ needs the GATE-SFX-ENTRY predicates and this gate; R1/R2 unchanged. Amended by [OD-SFX-22](scenario_factory_x/operator_decisions/OD-SFX-22.md) (2026-12-26) for implementation on an isolated branch only; consumption, activation, publication and final acceptance still need both.
- Adoption (II-W0-06, product result IX-R02) executed under OD-II-W0-06-ADOPTION-01: the SFX dependency overlay (AM-05, AM-07, AM-08) and the II-FIND-12 wording (AM-09) are applied; the II-FIND-11 edit (`T-IGX-070-C`, AM-12) was executed in its own batch, PR #1887 (merge `55eff1a9b4053c8dabbeaa4dfbe451c90406a2ef`). II-FIND-12 corrects "sole predecessor" wording to "required, not only", so the predecessors listed here must not be read as the only possible future ones.
- The [INTELLIGENCE-X roadmap](intelligence_x/INTELLIGENCE_X_ROADMAP.md) states that SFX-P5+ consumption takes effect only through that adopted dependency and that the gate record belongs to the Operator / authorized certifier ([reconciliation](intelligence_x/INTELLIGENCE_X_SOURCE_RECONCILIATION.md)). The gate is not reached. SC-10 is `CLOSED_ON_ADOPTION`.

## 4. Canonical product graph

This is the only target graph of the set. A node is an outcome unit with a stable ID `SFX-Uxx`. The R1 units (`SFX-Pn-nn`) and R2 units (`R2-Wn-nn`) are historical identifiers used for traceability only: they are not nodes, carry no dependency and have an explicit disposition in the [source register](SCENARIO_FACTORY_SOURCE_REGISTER.md#3-historical-unit-disposition-58-r1-and-37-r2). Waves W0-W8 are a reporting grouping and create no dependency.

How to read a unit:

- **Product input:** units whose result this unit consumes. Together with unit references in the Qualification row, these are the only unit-to-unit edges.
- **External gate:** must hold before real consumption, activation, publication and final acceptance (section 3.2). **Operator decision:** needed from the [decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md); a qualifier in brackets says for what. A decision without a signed record is open.
- **Qualification:** must be green before the evidence of this unit counts; never an entry condition for producing that evidence. **Final certification:** where the evidence is consumed; it blocks nothing for the unit.
- **Acceptance** and **Evidence:** each line starts with its origin (a historical unit, a requirement, a threat or a recorded decision).

Obligations common to every unit: qualification is independent of implementation; evidence is pinned to an exact SHA; every post-freeze wave that delivered units is covered by the re-bind of section 3.3 (ECAP A1-A8 delta audit, D1-D6 classification with default C, IIAC ACT-N11 audited re-bind, independent review).

### 4.0 Pre-implementation item

#### SFX-U38 - Usability round 0 baseline on the static prototype

| Field | Content |
|---|---|
| Outcome | Journeys and information architecture are checked with users, and a time-to-scenario proxy baseline exists, before any Studio web code |
| Scope | Round 0 of the [usability protocol](scenario_factory_x/SFX_USABILITY_PROTOCOL.md): static prototype, REF-1 text walk-through, five participants, before any Studio web code (SFX-U17 and the cockpit of SFX-U24); the baseline is an input to the OD-SFX-07 targets and the findings feed the Studio build |
| Product input | none |
| External gate | none |
| Operator decision | none (its baseline is an input to OD-SFX-07) |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P3-01: Time-to-scenario proxy baseline recorded and critical concept defects recorded (critical defects recorded 2026-12-29, `SIMULATED`, in the [round 0 report](scenario_factory_x/SFX_USABILITY_ROUND_0_REPORT.md); the proxy baseline was recorded in its re-test, section 8, `PROXY` and `SIMULATED`; OD-SFX-21 removed round 0 from documentation closure only) |
| Evidence | SFX-P3-01: round 0 report |
| Historical | SFX-P3-01 |
| Requirements | REQ-SFX-025 |
| Reporting waves | W2 |
| Owner | SFX product |

### 4.1 Core product

#### SFX-U01 - Product contracts and canonical identity

| Field | Content |
|---|---|
| Outcome | Every SFX artifact has one typed, versioned contract and one reproducible digest |
| Scope | Tier-2 package `agents/scenario_factory` inside the tier boundaries; contracts CON-01..17 with measurable goal and acceptance fields; canonicalizer (RFC 8785), schema export and drift check |
| Product input | none |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P5-01: Package created with the platform scaffold; tier boundaries green<br>SFX-P5-02: CON-01..07: 100% schema round-trip<br>SFX-P5-03: CON-08..17: 100% schema round-trip<br>SFX-P5-04: Deterministic digests; schema export without drift<br>R2-W3-01: Measurable goal and acceptance fields in CON-01 and CON-03: round-trip green |
| Evidence | SFX-P5-01: `test_tier_dependency_boundaries`; test log<br>SFX-P5-02: contract round-trip tests; log<br>SFX-P5-03: contract round-trip tests; log<br>SFX-P5-04: canonical vectors; schema drift test; log<br>R2-W3-01: contract round-trip tests; log |
| Historical | SFX-P2-02, SFX-P5-01, SFX-P5-02, SFX-P5-03, SFX-P5-04, R2-W3-01 |
| Requirements | REQ-SFX-002, REQ-SFX-003, REQ-SFX-004, REQ-SFX-005, REQ-SFX-007, REQ-SFX-008, REQ-SFX-009, REQ-SFX-011, REQ-SFX-012, REQ-SFX-033, REQ-SFX-045, REQ-R2-004 |
| Reporting waves | W1, W3 |
| Owner | SFX product |

#### SFX-U02 - Durable, tenant-isolated scenario records

| Field | Content |
|---|---|
| Outcome | Scenario work survives interruption and is append-only, concurrency-safe and tenant-isolated on the existing platform stores |
| Scope | Adapters over Collaborative Work, Session and long-running execution; lifecycle record with compare-and-swap; mission, iteration, evaluation and comparison views (no second store); session state `SfxSessionState` |
| Product input | SFX-U01 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P5-05: Append-only, compare-and-swap and tenant isolation<br>SFX-P6-03: A session resumes from `SfxSessionState` after interruption<br>R2-W3-04: Iteration, evaluation and comparison views are append-only |
| Evidence | SFX-P5-05: in-memory and SQLite backends; tenant-crossover deny tests; log<br>SFX-P6-03: interruption and resume tests; log<br>R2-W3-04: compare-and-swap and replay tests; log |
| Historical | SFX-P5-05, SFX-P6-03, R2-W3-04 |
| Requirements | REQ-SFX-012, REQ-SFX-027, REQ-SFX-033, REQ-SFX-043, REQ-R2-002, REQ-R2-006 |
| Reporting waves | W3, W4 |
| Owner | SFX product (stores stay platform-owned) |

#### SFX-U03 - Service layer, offline `sfx` CLI and Studio host

| Field | Content |
|---|---|
| Outcome | A user validates, inspects and canonicalizes scenario artifacts through the one service layer, offline within L0/L1, and the Tier-3 host boots in LAB |
| Scope | Service layer; `sfx` CLI (validate, show, canonicalize); Tier-3 host `applications/scenario_studio_application`; operation catalog for `MANUAL` and `ASSISTED` work |
| Product input | SFX-U01, SFX-U02 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-05 (entry gate) |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P5-06: Host boots in LAB; root workspace member; `node_modules/` ignored; `web/` excluded from package discovery<br>SFX-P5-07: PC-2 holds for the CLI; offline operations limited to L0/L1<br>R2-W3-05: Operation catalog digests stable; offline L0/L1 parity; no L2 from the offline CLI<br>REQ-R2-001: A mode never elevates the authority level (`MANUAL`, `ASSISTED`) |
| Evidence | SFX-P5-06: host build; `check_application_package`; log<br>SFX-P5-07: CLI tests; log<br>R2-W3-05: parity drift tests; parity subset<br>REQ-R2-001: mode policy matrix tests |
| Historical | SFX-P5-06, SFX-P5-07, R2-W3-05 |
| Requirements | REQ-SFX-001, REQ-R2-001 |
| Reporting waves | W3 |
| Owner | SFX product |

#### SFX-U04 - Source intake with provenance and rights

| Field | Content |
|---|---|
| Outcome | Every source of a scenario is recorded with provenance, classification and rights and is screened before use |
| Scope | `SourceIntakeManifest` and validation; upload scanning and quarantine against malware and zip bombs (T-R2-07); no secret values in the manifest |
| Product input | SFX-U01, SFX-U02, SFX-U03 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-19 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | R2-W3-02: Manifest schema valid; classification recorded; no secrets in the manifest<br>T-R2-07: Malicious uploads (malware, zip bomb) are quarantined and fail closed |
| Evidence | R2-W3-02: provenance and tenant tests; log<br>T-R2-07: upload negative tests |
| Historical | R2-W3-02 |
| Requirements | REQ-R2-005 |
| Reporting waves | W3 |
| Owner | SFX product |

#### SFX-U05 - Goal-first discovery and measurable specification

| Field | Content |
|---|---|
| Outcome | A business problem becomes an editable understanding, measurable goals and a validated, versioned business specification |
| Scope | Discovery agent (AgentContract lifecycle STAGING explicit) running in LAB via NexusLoop; goal-first interview; specification author and deterministic validator; missing acceptance truth blocks |
| Product input | SFX-U01, SFX-U02, SFX-U04 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-07 (acceptance; the source decides it at the exit of the UX phase, with the SFX-U38 baseline as input) |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P6-01: Discovery completeness at or above the OD-SFX-07 target<br>SFX-P6-02: Invalid specifications rejected with a pointer<br>R2-W3-01: Goals without acceptance truth are rejected<br>R2-W4-01: Blocking validation of goal-first discovery |
| Evidence | SFX-P6-01: scripted-interview replay fixtures; evaluation report<br>SFX-P6-02: validator unit and replay tests; log<br>R2-W3-01: validator golden tests<br>R2-W4-01: replay fixtures; evaluation report |
| Historical | SFX-P6-01, SFX-P6-02, R2-W3-01, R2-W4-01 |
| Requirements | REQ-SFX-002, REQ-SFX-003, REQ-SFX-010, REQ-SFX-014, REQ-R2-004 |
| Reporting waves | W3, W4 |
| Owner | SFX product |

#### SFX-U06 - Capability resolution and approvable blueprint

| Field | Content |
|---|---|
| Outcome | A specification is resolved closed-world to platform capabilities and composed into a versioned blueprint that a human approves |
| Scope | Deterministic resolver (catalog and UCA gap classes); blueprint and L2 profile composer (LAB, fixture adapters, egress deny, budgets); integration setup with secret references only; versioning and semantic diff; human approval as a decision binding |
| Product input | SFX-U01, SFX-U02, SFX-U05 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-17 (approval doors), OD-SFX-18 (self-approval) |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P7-01: REF-1 golden resolution with gaps stated<br>SFX-P7-02: Deterministic blueprint and profile digest<br>SFX-P7-03: 0 secret values<br>SFX-P7-04: Stable semantic diff<br>R2-W4-03: Goal-aware blueprint diff is deterministic |
| Evidence | SFX-P7-01: golden tests; log<br>SFX-P7-02: golden blueprints and profiles; log<br>SFX-P7-03: no-secret-value scan; log<br>SFX-P7-04: diff tests; log<br>R2-W4-03: golden digest; log |
| Historical | SFX-P7-01, SFX-P7-02, SFX-P7-03, SFX-P7-04, R2-W4-03 |
| Requirements | REQ-SFX-004, REQ-SFX-005, REQ-SFX-006, REQ-SFX-007, REQ-SFX-023, REQ-SFX-030, REQ-SFX-031, REQ-SFX-034 |
| Reporting waves | W4 |
| Owner | SFX product |

### 4.2 Test, build and run

#### SFX-U07 - Business test plan and independent oracles

| Field | Content |
|---|---|
| Outcome | Every blueprint has a test plan whose business oracles and negative inputs are independent of the generated code |
| Scope | `ScenarioTestPlan` with business oracles, negative and adversarial cases; test planner over EvalRunner, proof runner and conformance |
| Product input | SFX-U05, SFX-U06 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P9-01: A REF-1 test plan is produced and is runnable at L2<br>R2-W4-02: Negative oracles are independent |
| Evidence | SFX-P9-01: planner unit tests; log<br>R2-W4-02: oracle unit tests; golden |
| Historical | SFX-P9-01, R2-W4-02 |
| Requirements | REQ-SFX-009 |
| Reporting waves | W4, W5 |
| Owner | SFX product |

#### SFX-U08 - Deterministic scaffold baseline and handoff port

| Field | Content |
|---|---|
| Outcome | An approved blueprint yields a conformant, reproducible skeleton through the single `EngineeringHandoffPort` |
| Scope | `EngineeringHandoffPort`; `DETERMINISTIC_SCAFFOLD` adapter without a model; scaffold results labelled as not a POC |
| Product input | SFX-U06 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P8-01: Conformant skeleton; same blueprint digest gives the same tree digest<br>R2-W4-04: A scaffold is never labelled a POC |
| Evidence | SFX-P8-01: determinism tests; `scenario_architecture_conformance`; log<br>R2-W4-04: scaffold determinism tests; tree digest |
| Historical | SFX-P8-01, R2-W4-04 |
| Requirements | REQ-SFX-008, REQ-SFX-041 |
| Reporting waves | W4 |
| Owner | SFX product |

#### SFX-U09 - Engineering job lifecycle without duplicate effects

| Field | Content |
|---|---|
| Outcome | Engineering work is tracked as durable jobs with retry, dead-letter and idempotency |
| Scope | Assignment, execution link, long-running checkpoint, DLQ; no copy of an engineering state machine |
| Product input | SFX-U02, SFX-U08 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P8-02: No duplicate job effects |
| Evidence | SFX-P8-02: retry, DLQ and idempotency tests; log |
| Historical | SFX-P8-02 |
| Requirements | REQ-SFX-008, REQ-SFX-032, REQ-SFX-043 |
| Reporting waves | W4 |
| Owner | SFX product |

#### SFX-U10 - Safety gates for generated packages

| Field | Content |
|---|---|
| Outcome | A generated package that escalates, leaks, escapes its workspace or carries vulnerable dependencies is rejected |
| Scope | No-self-escalation AST gates (reusing `agent_lifecycle_bypass_ast.py`); SAST and dependency gates with allowlist; scaffold write confinement and L2 egress deny; non-production lifecycle on every generated agent contract |
| Product input | SFX-U08 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-14 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P9-02: 100% of forbidden patterns rejected<br>SFX-P9-03: Seeded findings detected; a clean reference passes; dependency allowlist enforced<br>SFX-P9-04: Scaffold writes confined and L2 egress denied; all fail closed |
| Evidence | SFX-P9-02: mutation tests (each forbidden pattern injected and rejected); log<br>SFX-P9-03: seeded-vulnerability fixtures (semgrep, ruff security rules, pip-audit); log<br>SFX-P9-04: path-escape and egress tests; log |
| Historical | SFX-P9-02, SFX-P9-03, SFX-P9-04 |
| Requirements | REQ-SFX-031, REQ-SFX-035, REQ-SFX-047, REQ-SFX-048, REQ-SFX-049, REQ-SFX-050, REQ-SFX-051 |
| Reporting waves | W5 |
| Owner | SFX product |

#### SFX-U11 - Sandbox execution through the canonical runtime

| Field | Content |
|---|---|
| Outcome | An approved scenario package runs at L2 only through `execute_scenario_task` and the Intergrax Runtime |
| Scope | Runner adapter over EvalRunner, proof runner and conformance; no SFX execution path |
| Product input | SFX-U06, SFX-U07, SFX-U08, SFX-U10 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P9-01: The REF-1 plan runs at L2 |
| Evidence | SFX-P9-01: runner tests; log |
| Historical | SFX-P9-01 |
| Requirements | REQ-SFX-009, REQ-SFX-010 |
| Reporting waves | W5 |
| Owner | SFX product (execution stays Intergrax Runtime) |

#### SFX-U12 - Independent business evaluation and verdict

| Field | Content |
|---|---|
| Outcome | Each run receives a business verdict from independent oracles, separate from the code verdict |
| Scope | Business outcome evaluator and `ScenarioEvaluationVerdict`; verdict values `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`; engineering evidence consumed, never reissued |
| Product input | SFX-U07, SFX-U11 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P9-01: Evaluation results are recorded per planned oracle<br>R2-W5-01: A code pass is not a business pass |
| Evidence | SFX-P9-01: evaluation unit tests; log<br>R2-W5-01: oracle injection tests; verdict digest |
| Historical | SFX-P9-01, R2-W5-01 |
| Requirements | REQ-SFX-009, REQ-R2-007 |
| Reporting waves | W5 |
| Owner | SFX product (engineering verdict stays SEF-X) |

### 4.3 Assisted handoff, doors and surfaces

#### SFX-U13 - Assisted engineering handoff to SEF-X

| Field | Content |
|---|---|
| Outcome | A human submits an engineering intent, SEF-X builds the business logic, and SFX verifies the returned bundle |
| Scope | `AGENTIC_ENGINEERING` adapter behind the same port, flag-gated: intent draft, human submit (HO-2), job tracking by reference, bundle verification HO-1..7, boundary recovery, workspace lease and egress evidence on the agentic path |
| Product input | SFX-U05, SFX-U06, SFX-U07, SFX-U08, SFX-U09, SFX-U10 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-10, OD-SFX-17 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P8-03: HO-1..7 green on SEF-X fixtures<br>SFX-P9-04: The agentic path asserts SEF-X lease and egress evidence; missing evidence fails closed<br>R2-W4-06: Assisted mode with human submit; HO-1..7 green; no automatic submit<br>R2-W4-08: No duplicate effects at the handoff boundary; recovery without cross-tenant effects |
| Evidence | SFX-P8-03: contract tests against SEF-X schemas; HO tests; log<br>SFX-P9-04: lease-absent and egress tests; log<br>R2-W4-06: HO tests; HO bundle<br>R2-W4-08: idempotency tests; log |
| Historical | SFX-P8-03, SFX-P9-04, R2-W4-06, R2-W4-08 |
| Requirements | REQ-SFX-008, REQ-SFX-031, REQ-SFX-041, REQ-SFX-042, REQ-SFX-049, REQ-SFX-050, REQ-R2-012 |
| Reporting waves | W4, W5 |
| Owner | SFX product; SEF-X for its side |

#### SFX-U14 - Studio API v1 and MCP surface

| Field | Content |
|---|---|
| Outcome | An authenticated human or client performs every SFX operation through the API or MCP with one authorization path |
| Scope | Studio API v1 (JWT bearer, explicit CORS, OpenAPI export); MCP surface (streamable HTTP) with explicit allowlist; same service functions as the CLI |
| Product input | SFX-U03, SFX-U05, SFX-U06, SFX-U09, SFX-U11, SFX-U12 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-17 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P10-01: PC-2 and PC-3 hold for the API<br>SFX-P10-02: MCP allowlist equals the SFX operation set; no widening<br>SFX-P6-03: A session resumes in either door |
| Evidence | SFX-P10-01: API and authorization tests; log<br>SFX-P10-02: MCP tests (streamable HTTP); no-widening test; log<br>SFX-P6-03: resume tests; log |
| Historical | SFX-P6-03, SFX-P10-01, SFX-P10-02 |
| Requirements | REQ-SFX-001, REQ-SFX-043, REQ-SFX-051 |
| Reporting waves | W4, W5 |
| Owner | SFX product |

#### SFX-U15 - Adversarial and security qualification of the product

| Field | Content |
|---|---|
| Outcome | Hostile input, cross-tenant access, secret leakage, budget abuse and unsafe retry fail closed on the assisted product |
| Scope | Adversarial suite over discovery, uploads, retrieval, authorization, tenancy, secrets, budgets and retries; T-R2 threat families applicable without a grant |
| Product input | SFX-U04, SFX-U05, SFX-U11, SFX-U14 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-19 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P9-05: All fail closed (injection in discovery, uploads and RAG; tenant crossover; secret leakage; budget; retry)<br>R2-W5-06: Authentication, tenant and upload hardening fails closed |
| Evidence | SFX-P9-05: adversarial suite; log<br>R2-W5-06: adversarial T-R2 tests; qualification log |
| Historical | SFX-P9-05, R2-W5-06 |
| Requirements | REQ-SFX-027, REQ-SFX-028, REQ-SFX-029, REQ-SFX-030, REQ-SFX-031, REQ-SFX-032, REQ-SFX-034, REQ-R2-017 |
| Reporting waves | W5 |
| Owner | SFX product; verification independent of implementation |

#### SFX-U16 - Parity of Studio API, CLI and MCP

| Field | Content |
|---|---|
| Outcome | The three doors produce identical artifacts, errors, transitions and side effects |
| Scope | Parity suite PC-1..6 over the whole operation set |
| Product input | SFX-U03, SFX-U14 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P10-03: 100% of PC-1..6 tests |
| Evidence | SFX-P10-03: parity suite; schema drift test; log |
| Historical | SFX-P10-03 |
| Requirements | REQ-SFX-026, REQ-SFX-028, REQ-SFX-045, REQ-R2-010 |
| Reporting waves | W5 |
| Owner | SFX product |

#### SFX-U17 - Scenario Studio web product

| Field | Content |
|---|---|
| Outcome | A business user walks the full lifecycle in the browser, sees sources and evidence, and approves with full information |
| Scope | Web foundation (Vite, React, TypeScript, lint, typecheck, design system), generated client, path-filtered CI; screens Describe to Configure and Approve to Improve; approval inbox; version history; source and evidence trace; SPA hosting in the Tier-3 host |
| Product input | SFX-U14, SFX-U18, SFX-U38 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-05, OD-SFX-14 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P10-04: Lint, typecheck, build and npm audit green, path-filtered; committed lockfile<br>SFX-P10-05: Describe to Configure flows work on REF-1<br>SFX-P10-06: The full lifecycle is walkable<br>SFX-P10-07: Dev proxy and build mount with no `fastapi_core` change<br>SFX-P9-03: Web dependency gate: seeded findings detected<br>R2-W5-05: Source and evidence provenance visible; no GEN reveal<br>PC-1: The web client is generated from the one schema set without drift<br>PC-4: Web operations give the same artifact identity, errors, transitions and side effects as API, CLI and MCP (web parity 100%) |
| Evidence | SFX-P10-04: unit, build and npm audit; CI run<br>SFX-P10-05: unit tests; log<br>SFX-P10-06: end-to-end browser tests (Playwright); log<br>SFX-P10-07: host tests; log<br>SFX-P9-03: npm audit fixtures; log<br>R2-W5-05: end-to-end tests; log<br>PC-1: schema drift test of the generated client; log<br>PC-4: operation-equivalence tests of the web flows; log |
| Historical | SFX-P9-03, SFX-P10-04, SFX-P10-05, SFX-P10-06, SFX-P10-07, R2-W5-05 |
| Requirements | REQ-SFX-001, REQ-SFX-013, REQ-SFX-014, REQ-SFX-015, REQ-SFX-016, REQ-SFX-017, REQ-SFX-018, REQ-SFX-019, REQ-SFX-020, REQ-SFX-021, REQ-SFX-022, REQ-SFX-023, REQ-SFX-025, REQ-SFX-045, REQ-SFX-048 |
| Reporting waves | W5 |
| Owner | SFX product |

#### SFX-U18 - Business run report and replayable POC package

| Field | Content |
|---|---|
| Outcome | A run yields a report whose every fact traces to evidence, and a portable sandbox package that an independent party replays |
| Scope | Run reporter over the evidence read port; portable POC bundle; sandbox demonstration packaging labelled `NOT PRODUCTION`, tenant-bound, without production credentials or public production URL |
| Product input | SFX-U11, SFX-U12 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-R2-04 (demonstration use only) |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P11-01: Facts traceable to evidence<br>R2-W6-03: Independent replay of the portable package<br>R2-W6-04: Demonstration package labelled `NOT PRODUCTION` and tenant-bound |
| Evidence | SFX-P11-01: golden reports; log<br>R2-W6-03: reproduction checklist; bundle<br>R2-W6-04: label tests; demo manifest |
| Historical | SFX-P11-01, R2-W6-03, R2-W6-04 |
| Requirements | REQ-SFX-011, REQ-SFX-033 |
| Reporting waves | W6 |
| Owner | SFX product |

### 4.4 First proof

#### SFX-U19 - REF1-ASSISTED-POC

| Field | Content |
|---|---|
| Outcome | Invoices are verified against existing purchase orders in the LAB sandbox, from stated problem to evidence report, with a human submitting engineering (milestone M2) |
| Scope | Section 6.1: problem intake, source intake, discovery, measurable goals, specification, capability resolution, blueprint, human approval, engineering handoff, human submit (HO-2), canonical LAB execution, independent business evaluation, results and evidence report; deterministic scaffold baseline then agentic run; two-way matching |
| Product input | SFX-U04, SFX-U05, SFX-U06, SFX-U07, SFX-U11, SFX-U12, SFX-U13, SFX-U14, SFX-U18 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-07 (accuracy threshold judged in SFX-U29) |
| Qualification | SFX-U15 |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P12-01: Deterministic baseline then agentic run; 100% of exceptions routed; actual extraction accuracy on the reference set measured and reported (F-01); negative tests malformed PDF, duplicate invoice, injection in invoice text, budget overrun<br>R2-W7-01: Assisted mode: REF1-O-01..08 are all `PASS` (8/8), each with source and evidence references<br>F-01: The measured accuracy value, data source, truth set, measurement method and traceability of the result are kept; the OD-SFX-07 target is not required here and is mandatory in SFX-U29<br>F-02: Reporting a verdict does not accept the unit; `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY` and `BLOCKED_ENVIRONMENT` never count as a pass<br>D3: Duplicate, quantity and value mismatch detection; VAT validation from fixture rules; missing purchase order escalated; prompt-injection protection; full source traceability; independent replay; no real ERP effect; classification `NOT PRODUCTION` |
| Evidence | SFX-P12-01: evidence bundle at SHA<br>R2-W7-01: REF1-O tests; ref-1 bundle<br>F-01: accuracy measurement record (value, data source, truth set, method, trace)<br>F-02: eight oracle verdicts with source and evidence references<br>D3: section 6.1 definition of done |
| Historical | SFX-P12-01, R2-W7-01 |
| Requirements | REQ-SFX-010, REQ-SFX-036, REQ-SFX-042, REQ-R2-001, REQ-R2-013 |
| Reporting waves | W7 |
| Owner | SFX product |

### 4.5 Improvement and bounded autonomy

#### SFX-U20 - Candidate planning, comparison and champion selection

| Field | Content |
|---|---|
| Outcome | Several candidates of one scenario are planned, compared on predeclared metrics, and a champion is kept without security regression |
| Scope | Improvement hypothesis and candidate planner (projection only); champion comparison; comparison reports; previous champion and every failure retained |
| Product input | SFX-U02, SFX-U12 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | R2-W4-05: Planner has no side effects<br>R2-W5-02: Champion selection never regresses security<br>R2-W6-01: Comparison reports use predeclared metrics |
| Evidence | R2-W4-05: planner unit tests; log<br>R2-W5-02: regression suite; comparison record<br>R2-W6-01: golden; report |
| Historical | R2-W4-05, R2-W5-02, R2-W6-01 |
| Requirements | REQ-R2-006, REQ-R2-009 |
| Reporting waves | W4, W5, W6 |
| Owner | SFX product |

#### SFX-U21 - Autonomy envelope and grant

| Field | Content |
|---|---|
| Outcome | A human issues an immutable, bounded grant; SFX records and enforces it and never issues, widens or renews it |
| Scope | `AutonomyEnvelope` bound to the approval record (CON-13); budgets (cost, deadline, iterations, parallel candidates); revocation and expiry; envelope operations in the operation catalog |
| Product input | SFX-U01, SFX-U02, SFX-U03 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-R2-01 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | R2-W3-03: Budgets fail closed; no executive authority in the record<br>R2-W3-05: Envelope operations have stable digests<br>D4: A revoked or expired grant authorizes no new submit |
| Evidence | R2-W3-03: grant deny and expire tests; log<br>R2-W3-05: parity drift tests<br>D4: revocation and expiry deny tests; log |
| Historical | R2-W3-03, R2-W3-05 |
| Requirements | REQ-R2-003 |
| Reporting waves | W3 |
| Owner | SFX product (the grant is a human decision binding) |

#### SFX-U22 - Delegated engineering intents under a grant

| Field | Content |
|---|---|
| Outcome | Derived engineering intents are submitted within a grant that SEF-X validates; without the grant mechanism submission fails |
| Scope | Grant-bound derived intents through the same port; no bypass of HO-2 outside the grant |
| Product input | SFX-U13, SFX-U21 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SEF-R2, OD-SFX-R2-01 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | R2-W4-07: Fails without OD-SEF-R2 and SEF-X acceptance of the mechanism<br>R2-W8-02: No handoff bypass under the grant |
| Evidence | R2-W4-07: grant integration tests; cross-track log<br>R2-W8-02: HO and grant tests; log |
| Historical | R2-W4-07, R2-W8-02 |
| Requirements | REQ-R2-011 |
| Reporting waves | W4, W8 |
| Owner | SEF-X validates; SFX submits |

#### SFX-U23 - Bounded autonomous mission driver

| Field | Content |
|---|---|
| Outcome | Within an approved grant the product iterates: engineer, test, evaluate, compare, improve, and stops in a controlled way |
| Scope | Mission driver with STOP rules (section 7); iterative candidate improvement; champion preservation; revocation; grant-bypass and driver adversarial hardening |
| Product input | SFX-U12, SFX-U20, SFX-U21, SFX-U22 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SEF-R2, OD-SFX-R2-01 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | R2-W5-03: STOP rules hold; execution only within the grant; no L3<br>R2-W5-06: Mission, grant and driver security hardening fails closed<br>D4: Controlled stop and revocation work through the service operations (STOP-REVOKE gives `PAUSED`; new submits rejected), without the mission cockpit |
| Evidence | R2-W5-03: adversarial driver tests; driver log<br>R2-W5-06: adversarial T-R2 tests; qualification log<br>D4: stop and revocation tests; driver log |
| Historical | R2-W5-03, R2-W5-06 |
| Requirements | REQ-R2-001, REQ-R2-008, REQ-R2-017 |
| Reporting waves | W5 |
| Owner | SFX product |

#### SFX-U24 - Mission control surfaces

| Field | Content |
|---|---|
| Outcome | A human watches, pauses, stops and revokes a mission with the same behaviour on every door |
| Scope | Mission cockpit in the Studio; pause and stop; mission operations in API, CLI and MCP under PC-1..6 |
| Product input | SFX-U14, SFX-U16, SFX-U17, SFX-U21 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | R2-W5-04: Pause and stop work<br>R2-W5-07: 100% of mission operations at parity |
| Evidence | R2-W5-04: end-to-end subset; screenshots<br>R2-W5-07: PC-1..6; parity |
| Historical | R2-W5-04, R2-W5-07 |
| Requirements | REQ-R2-010 |
| Reporting waves | W5 |
| Owner | SFX product |

#### SFX-U25 - REF1-BOUNDED-AUTONOMOUS-POC

| Field | Content |
|---|---|
| Outcome | REF-1 runs as a grant-bounded improvement mission that selects a champion and stops within its limits (milestone M3) |
| Scope | AutonomyEnvelope, delegated intents, approved grant, mission driver, iterative candidate improvement, result comparison, champion selection, budgets and limits, controlled stop, revocation, independent regression evaluation |
| Product input | SFX-U19, SFX-U23 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SEF-R2, OD-SFX-R2-01 |
| Qualification | SFX-U15 |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | R2-W7-01: Bounded mode: REF-1 oracles reported per iteration; STOP rules and revocation demonstrated<br>D4: Independent regression evaluation of the champion; previous champion and failures retained |
| Evidence | R2-W7-01: REF1-O tests; ref-1 bundle<br>D4: regression evidence at SHA |
| Historical | R2-W7-01 |
| Requirements | REQ-R2-001, REQ-R2-013 |
| Reporting waves | W7 |
| Owner | SFX product |

### 4.6 Value, reuse and IDE toolkit

#### SFX-U26 - Value, ROI and commercial handoff

| Field | Content |
|---|---|
| Outcome | A client receives a sourced value estimate and a delivery briefing that states production as separate work |
| Scope | ROI and value model with declared inputs; commercial handoff report; commercial pilot limits; self-service documented only |
| Product input | SFX-U18, SFX-U20 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P11-02: Every number has a source reference; no fabricated baseline<br>R2-W6-02: Every ROI number sourced<br>R2-W6-05: Production stated as separate<br>R2-W8-05: Commercial pilot limits explicit; no self-service launch |
| Evidence | SFX-P11-02: unit tests; log<br>R2-W6-02: source reference scan; value report<br>R2-W6-05: checklist; handoff document<br>R2-W8-05: checklist; pilot gate document |
| Historical | SFX-P11-02, R2-W6-02, R2-W6-05, R2-W8-05 |
| Requirements | REQ-SFX-011, REQ-R2-015, REQ-R2-018 |
| Reporting waves | W6, W8 |
| Owner | SFX product |

#### SFX-U27 - Scenario catalog, reuse and admission dossier

| Field | Content |
|---|---|
| Outcome | A scenario can be catalogued, cloned and exported as an admission dossier that is explicitly not an admission |
| Scope | Tier-2 catalog sidecar (metadata only), reuse and clone; admission dossier export (artifacts and digests, engineering evidence bundle, qualification records, security gate results, PROD-Q integration list, known limitations) |
| Product input | SFX-U10, SFX-U15, SFX-U18 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-18 |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P11-03: No `ApplicationManifest` diff<br>SFX-P11-04: Dossier is not admission; dossier complete |
| Evidence | SFX-P11-03: unit tests and manifest-unchanged gate; log<br>SFX-P11-04: dossier completeness tests; log |
| Historical | SFX-P11-03, SFX-P11-04 |
| Requirements | REQ-SFX-012, REQ-SFX-035, REQ-SFX-044, REQ-SFX-052, REQ-SFX-054, REQ-R2-016 |
| Reporting waves | W6 |
| Owner | SFX product (admission stays outside SFX) |

#### SFX-U28 - Isolated product IDE toolkit

| Field | Content |
|---|---|
| Outcome | A user works from the IDE through an explicitly installed and invoked product extension with the same contracts, authorization and artifacts as the Studio |
| Scope | `sfx` CLI (offline for permitted operations), live MCP surface and a product extension over the shared SFX service layer; no change to the shared Execution Environment (section 9) |
| Product input | SFX-U03, SFX-U14, SFX-U16 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P10-08: IDE artifacts are identical to Studio artifacts<br>SFX-P4-A01: Walkthrough on the REF-1 text in the role of the Operator ([OD-SFX-26](scenario_factory_x/operator_decisions/OD-SFX-26.md))<br>SFX-P4-A02: Persona briefs stay read-only except architect drafts<br>D1: Surface equivalence, offline CLI and live MCP (REQ-SFX-026); installation and invocation are explicit; shared environment unchanged |
| Evidence | SFX-P10-08: parity tests; log<br>SFX-P4-A01: walkthrough record<br>SFX-P4-A02: toolkit review record<br>D1: parity tests; write-set check |
| Historical | SFX-P4-A01, SFX-P4-A02, SFX-P4-B01, SFX-P4-B02, SFX-P10-08 |
| Requirements | REQ-SFX-026 |
| Reporting waves | W2, W3, W5 |
| Owner | SFX product |

### 4.7 References, generalization and measurement

#### SFX-U29 - REF1-FULL-BUSINESS-QUALIFICATION

| Field | Content |
|---|---|
| Outcome | REF-1 meets its full business scope, including three-way matching |
| Scope | Extends SFX-U19 with a goods-receipt document or equivalent proof of fulfilment; Studio walkthrough, HTML report, ROI estimate, cost and latency measurement, admission dossier |
| Product input | SFX-U17, SFX-U19, SFX-U26, SFX-U27 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-07 |
| Qualification | SFX-U15 |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P12-01: REF-1 acceptance of the reference annex: extraction accuracy at or above the OD-SFX-07 target; 100% of exceptions routed; both engineering modes; stops at `ADMISSION_DOSSIER_READY`<br>D3: Three-way match: the receipt is required before a match is complete; all eight oracles REF1-O-01..08 are `PASS` (8/8) with the receipt (section 6.2: everything of 6.1, plus three-way matching) |
| Evidence | SFX-P12-01: evidence bundle at SHA; tokens per invoice, p50 and p95 latency, cost per run<br>D3: REF1-O bundle with receipt fixtures |
| Historical | SFX-P12-01 |
| Requirements | REQ-SFX-010, REQ-SFX-036, REQ-SFX-042, REQ-R2-013 |
| Reporting waves | W7 |
| Owner | SFX product |

#### SFX-U30 - REF-2 API-to-API workflow qualification

| Field | Content |
|---|---|
| Outcome | Order events are synchronized between two fixture systems with schema mapping and drift handling |
| Scope | Stub HTTP adapters only; idempotent delivery, retry and DLQ; no duplication of the SCENARIO-READINESS-X settlement reference (C-RDY-01); both engineering modes |
| Product input | SFX-U13, SFX-U17, SFX-U18, SFX-U27 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-08, OD-SFX-07 |
| Qualification | SFX-U15 |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P12-02: 0 duplicates under retry; drift detected; 100% reconciliation; negative tests timeout, 5xx storm, unknown outcome, tenant crossover<br>R2-W7-02: REF-2 loop passes its suite (subject to OD-SFX-08) |
| Evidence | SFX-P12-02: evidence bundle at SHA; events per second and p95<br>R2-W7-02: REF-2 suite; bundle |
| Historical | SFX-P12-02, R2-W7-02 |
| Requirements | REQ-SFX-010, REQ-SFX-037, REQ-SFX-042 |
| Reporting waves | W7 |
| Owner | SFX product |

#### SFX-U31 - REF-3 retrieval decision support with human approval

| Field | Content |
|---|---|
| Outcome | Policy questions are answered with citations and nothing takes effect without human approval |
| Scope | Tenant-scoped retrieval, mandatory citations, confidence threshold, approval before any effect; both engineering modes |
| Product input | SFX-U04, SFX-U13, SFX-U17, SFX-U18, SFX-U27 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-08, OD-SFX-07 |
| Qualification | SFX-U15 |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P12-03: 100% of answers cited; 0 actions without approval; negative tests poisoned document, cross-tenant query, approval bypass<br>R2-W7-03: REF-3 loop passes its suite (subject to OD-SFX-08) |
| Evidence | SFX-P12-03: evidence bundle at SHA; tokens per answer and p95<br>R2-W7-03: REF-3 suite; bundle |
| Historical | SFX-P12-03, R2-W7-03 |
| Requirements | REQ-SFX-010, REQ-SFX-038, REQ-SFX-042 |
| Reporting waves | W7 |
| Owner | SFX product |

#### SFX-U32 - Sealed generalization evaluation

| Field | Content |
|---|---|
| Outcome | The factory solves unseen problems without having been tuned on them |
| Scope | GEN reveal, digest recomputation, run and metrics G-1..G-5 by an independent evaluator; rules of section 8.2. Run order, not a dependency edge: the reveal comes after all other real runs and the repairs they cause, because it cannot be undone |
| Product input | SFX-U29 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-07 |
| Qualification | SFX-U30, SFX-U31 |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P12-04: OD-SFX-07 targets for G-1..G-5; digest equals the seal<br>R2-W7-04: Seal verified; no tuning before the reveal |
| Evidence | SFX-P12-04: GEN report<br>R2-W7-04: GEN suite; GEN report |
| Historical | SFX-P3-02, SFX-P12-04, R2-W7-04 |
| Requirements | REQ-SFX-046 |
| Reporting waves | W2, W7 |
| Owner | Independent evaluator; SFX product accountable |

#### SFX-U33 - Usability qualification

| Field | Content |
|---|---|
| Outcome | Business users and engineers reach their results safely and within the targets |
| Scope | Three think-aloud rounds tied to REF-1..3 with five participants each; refinement backlog; mission cockpit rehearsal |
| Product input | SFX-U17, SFX-U24, SFX-U28 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-07 |
| Qualification | SFX-U29, SFX-U30, SFX-U31 |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P12-05: 0 critical defects open; targets of section 8.3<br>R2-W7-05: No safety ambiguity in the rehearsal; it does not replace the three rounds |
| Evidence | SFX-P12-05: usability reports for rounds 1 to 3<br>R2-W7-05: protocol; report |
| Historical | SFX-P12-05, R2-W7-05 |
| Requirements | REQ-SFX-025 |
| Reporting waves | W7 |
| Owner | SFX product |

#### SFX-U34 - Performance, autonomy and cost benchmarking

| Field | Content |
|---|---|
| Outcome | Performance, autonomy and cost are measured, not claimed |
| Scope | M-1..M-9 and AUTO-01..12 at a pinned SHA in a recorded environment |
| Product input | SFX-U25, SFX-U29, SFX-U30, SFX-U31 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | SFX-P12-06: Recorded with run artifacts<br>R2-W7-07: Metric-statement rules hold; unobserved values are `INSUFFICIENT_EVIDENCE` |
| Evidence | SFX-P12-06: metrics at SHA<br>R2-W7-07: metrics at SHA with artifacts |
| Historical | SFX-P12-06, R2-W7-07 |
| Requirements | REQ-SFX-034, REQ-SFX-039, REQ-R2-014 |
| Reporting waves | W7 |
| Owner | SFX product |

#### SFX-U35 - Engineering backend portability report

| Field | Content |
|---|---|
| Outcome | Behaviour across engineering backends is reported honestly |
| Scope | Backend matrix over two backends where qualified; non-equivalence stated |
| Product input | SFX-U13 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | none |
| Qualification | none |
| Final certification | evidence feeds GATE-SFX-FULL (never an entry condition) |
| Acceptance | R2-W7-06: Honest non-equivalence; no false parity |
| Evidence | R2-W7-06: backend matrix; report |
| Historical | R2-W7-06 |
| Requirements | none |
| Reporting waves | W7 |
| Owner | SFX product |

### 4.8 Certification and closure

#### SFX-U36 - Full factory qualification

| Field | Content |
|---|---|
| Outcome | The whole factory is independently qualified and certified as a product (milestone M4) |
| Scope | GATE-SFX-FULL evaluation; R1 and R2 traceability replay; SEF-X consumption and grant evidence; changed-since architecture audit; ECAP and IIAC re-bind; independent product certification |
| Product input | SFX-U15, SFX-U16, SFX-U19, SFX-U22, SFX-U24, SFX-U25, SFX-U26, SFX-U28, SFX-U29, SFX-U30, SFX-U31, SFX-U32, SFX-U33, SFX-U34, SFX-U35 |
| External gate | GATE-SFX-ENTRY, GATE-SEF-CONSUME, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-06, OD-SFX-09, OD-ECAP-16 |
| Qualification | none |
| Final certification | evaluates GATE-SFX-FULL |
| Acceptance | R2-W8-01: 0 unmapped critical requirements<br>R2-W8-02: SEF-X consumption and grant evidence shows no handoff bypass<br>SFX-P13-02: 0 new violations; manifest unchanged; no new authority<br>R2-W8-03: Re-bind recorded (ACT-N11; OD-SFX-06 and OD-SFX-09)<br>SFX-P13-03: Certification text `SCENARIO-FACTORY-X — CLOSED — INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION) — PUBLISHED` on exact-SHA audit manifests |
| Evidence | R2-W8-01: trace matrix<br>R2-W8-02: HO and grant tests; log<br>SFX-P13-02: changed-since audit<br>R2-W8-03: re-bind log<br>SFX-P13-03: audit manifests; certification record |
| Historical | SFX-P13-02, SFX-P13-03, R2-W8-01, R2-W8-02, R2-W8-03 |
| Requirements | REQ-SFX-035, REQ-SFX-040, REQ-SFX-044, REQ-SFX-052, REQ-R2-011, REQ-R2-016 |
| Reporting waves | W8 |
| Owner | Independent certifier (did not implement); SFX product accountable |

#### SFX-U37 - Programme closure

| Field | Content |
|---|---|
| Outcome | SFX is formally closed with published evidence (milestone M5); this is not production admission |
| Scope | Evidence publication, complete SHA ladder, Operator closure, platform roadmap row update |
| Product input | SFX-U36 |
| External gate | GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME |
| Operator decision | OD-SFX-11 |
| Qualification | none |
| Final certification | none |
| Acceptance | SFX-P13-01: Complete ladder including the closure rungs<br>SFX-P13-04: OD-SFX-11 signed; roadmap row updated<br>R2-W8-04: Closure states factory certification, not PROD-Q |
| Evidence | SFX-P13-01: published evidence and SHA ladder<br>SFX-P13-04: signed decision<br>R2-W8-04: closure text |
| Historical | SFX-P13-01, SFX-P13-04, R2-W8-04 |
| Requirements | REQ-SFX-024, REQ-SFX-053 |
| Reporting waves | W8 |
| Owner | Operator (closure); SFX product (publication) |

REQ-SFX-053 is listed for traceability only (F-03): it is not an acceptance or closure criterion of this unit, and SFX implements no publication procedure.

## 5. Milestones, critical paths and reporting waves

### 5.1 Milestones

M1-M5 are milestones of SFX only. They are not gates of another programme and not production admission.

| Milestone | Name | Reached when these units are accepted | Meaning |
|---|---|---|---|
| M1 | Core Product Foundation | SFX-U01, SFX-U02, SFX-U03, SFX-U04, SFX-U05, SFX-U06 | Contracts, durable records, service and offline CLI, source intake, discovery to measurable specification, approvable blueprint |
| M2 | REF-1 ASSISTED SANDBOX POC | SFX-U19 | First business proof, `ASSISTED`, human HO-2 submit; REF1-O-01..08 all `PASS` (8/8, F-02) and the measured extraction accuracy reported (F-01) |
| M3 | REF-1 BOUNDED AUTONOMOUS POC | SFX-U25 | Grant-bounded improvement mission |
| M4 | Full Qualification | SFX-U36 | Full REF-1, REF-2, REF-3, GEN, autonomy, security, multi-candidate improvement, API, CLI, MCP, Web and IDE parity, reporting, ROI and evidence, usability, performance, portability, independent qualification |
| M5 | SCENARIO-FACTORY-X CLOSED | SFX-U37 | Programme closure; not production admission |

### 5.2 Critical paths

No source states durations, so the critical path is the longest chain of product-input and qualification edges; the run order before the GEN reveal (SFX-U32) is not counted. Every unit in the required set must still be done. External gates and decisions are listed for the whole required set.

| Milestone | Critical path | Required units | External gates | Operator decisions in the required set |
|---|---|---|---|---|
| M1 | SFX-U01 -> SFX-U02 -> SFX-U03 -> SFX-U04 -> SFX-U05 -> SFX-U06 | SFX-U01, SFX-U02, SFX-U03, SFX-U04, SFX-U05, SFX-U06 | GATE-INTELLIGENCE-CONSUME, GATE-SFX-ENTRY | OD-SFX-05, OD-SFX-07, OD-SFX-17, OD-SFX-18, OD-SFX-19 |
| M2 | SFX-U01 -> SFX-U02 -> SFX-U03 -> SFX-U04 -> SFX-U05 -> SFX-U06 -> SFX-U08 -> SFX-U10 -> SFX-U11 -> SFX-U12 -> SFX-U14 -> SFX-U15 -> SFX-U19 | SFX-U01, SFX-U02, SFX-U03, SFX-U04, SFX-U05, SFX-U06, SFX-U07, SFX-U08, SFX-U09, SFX-U10, SFX-U11, SFX-U12, SFX-U13, SFX-U14, SFX-U15, SFX-U18, SFX-U19 | GATE-INTELLIGENCE-CONSUME, GATE-SEF-CONSUME, GATE-SFX-ENTRY | OD-SFX-05, OD-SFX-07, OD-SFX-10, OD-SFX-14, OD-SFX-17, OD-SFX-18, OD-SFX-19, OD-SFX-R2-04 |
| M3 | SFX-U01 -> SFX-U02 -> SFX-U03 -> SFX-U04 -> SFX-U05 -> SFX-U06 -> SFX-U08 -> SFX-U10 -> SFX-U11 -> SFX-U12 -> SFX-U14 -> SFX-U15 -> SFX-U19 -> SFX-U25 | SFX-U01, SFX-U02, SFX-U03, SFX-U04, SFX-U05, SFX-U06, SFX-U07, SFX-U08, SFX-U09, SFX-U10, SFX-U11, SFX-U12, SFX-U13, SFX-U14, SFX-U15, SFX-U18, SFX-U19, SFX-U20, SFX-U21, SFX-U22, SFX-U23, SFX-U25 | GATE-INTELLIGENCE-CONSUME, GATE-SEF-CONSUME, GATE-SFX-ENTRY | OD-SEF-R2, OD-SFX-05, OD-SFX-07, OD-SFX-10, OD-SFX-14, OD-SFX-17, OD-SFX-18, OD-SFX-19, OD-SFX-R2-01, OD-SFX-R2-04 |
| M4 | SFX-U01 -> SFX-U02 -> SFX-U03 -> SFX-U04 -> SFX-U05 -> SFX-U06 -> SFX-U08 -> SFX-U10 -> SFX-U11 -> SFX-U12 -> SFX-U14 -> SFX-U15 -> SFX-U19 -> SFX-U29 -> SFX-U32 -> SFX-U36 | SFX-U01, SFX-U02, SFX-U03, SFX-U04, SFX-U05, SFX-U06, SFX-U07, SFX-U08, SFX-U09, SFX-U10, SFX-U11, SFX-U12, SFX-U13, SFX-U14, SFX-U15, SFX-U16, SFX-U17, SFX-U18, SFX-U19, SFX-U20, SFX-U21, SFX-U22, SFX-U23, SFX-U24, SFX-U25, SFX-U26, SFX-U27, SFX-U28, SFX-U29, SFX-U30, SFX-U31, SFX-U32, SFX-U33, SFX-U34, SFX-U35, SFX-U36, SFX-U38 | GATE-INTELLIGENCE-CONSUME, GATE-SEF-CONSUME, GATE-SFX-ENTRY | OD-ECAP-16, OD-SEF-R2, OD-SFX-05, OD-SFX-06, OD-SFX-07, OD-SFX-08, OD-SFX-09, OD-SFX-10, OD-SFX-14, OD-SFX-17, OD-SFX-18, OD-SFX-19, OD-SFX-R2-01, OD-SFX-R2-04 |
| M5 | SFX-U01 -> SFX-U02 -> SFX-U03 -> SFX-U04 -> SFX-U05 -> SFX-U06 -> SFX-U08 -> SFX-U10 -> SFX-U11 -> SFX-U12 -> SFX-U14 -> SFX-U15 -> SFX-U19 -> SFX-U29 -> SFX-U32 -> SFX-U36 -> SFX-U37 | SFX-U01, SFX-U02, SFX-U03, SFX-U04, SFX-U05, SFX-U06, SFX-U07, SFX-U08, SFX-U09, SFX-U10, SFX-U11, SFX-U12, SFX-U13, SFX-U14, SFX-U15, SFX-U16, SFX-U17, SFX-U18, SFX-U19, SFX-U20, SFX-U21, SFX-U22, SFX-U23, SFX-U24, SFX-U25, SFX-U26, SFX-U27, SFX-U28, SFX-U29, SFX-U30, SFX-U31, SFX-U32, SFX-U33, SFX-U34, SFX-U35, SFX-U36, SFX-U37, SFX-U38 | GATE-INTELLIGENCE-CONSUME, GATE-SEF-CONSUME, GATE-SFX-ENTRY | OD-ECAP-16, OD-SEF-R2, OD-SFX-05, OD-SFX-06, OD-SFX-07, OD-SFX-08, OD-SFX-09, OD-SFX-10, OD-SFX-11, OD-SFX-14, OD-SFX-17, OD-SFX-18, OD-SFX-19, OD-SFX-R2-01, OD-SFX-R2-04 |

- The paths order acceptance, not implementation (section 3.2).
- M1 needs GATE-SFX-ENTRY and GATE-INTELLIGENCE-CONSUME (section 3.4). It does not wait for SEF-X, because no M1 unit consumes it.
- M2 needs GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME and GATE-SEF-CONSUME. It does not need the mission driver (SFX-U23), delegated submit (SFX-U22), OD-SEF-R2, commercialization (SFX-U26), the web product (SFX-U17) or full certification (SFX-U36). GATE-SEF-CONSUME, which includes SEF GATE-SEF-FULL and SEF scoped B6, is the largest external dependency on this path.
- M3 additionally needs OD-SEF-R2 with SEF-X acceptance and the autonomy decisions. It does not need the mission cockpit (SFX-U24), the web product (SFX-U17) or the parity suite (SFX-U16); controlled stop and revocation are accepted in SFX-U21 and SFX-U23.
- The round 0 baseline (SFX-U38) depends on no unit and no gate. It informs OD-SFX-07, which is a decision and not a graph edge, so the targets used by SFX-U05 do not wait for the Studio.
- `DOCUMENTATION_HANDOFF_PREPARED` is a documentary state, not a milestone: documents only, no runtime. A scaffold is not a POC; a code `PASS` is not a business `PASS`; a POC is not product certification; certification is not production admission.

### 5.3 Reporting waves

Grouping for progress reports and for the coverage of the re-bind record. It is derived from the historical identifiers of each unit and has no dependency meaning; a unit appearing in two waves is reported in both.

| Wave | Historical phases | Canonical units |
|---|---|---|
| W0 | P0 | none (documentation only) |
| W1 | P1, P2 | SFX-U01 |
| W2 | P3, P4-A | SFX-U28, SFX-U32, SFX-U38 |
| W3 | P4-B, P5, R2-W3 | SFX-U01, SFX-U02, SFX-U03, SFX-U04, SFX-U05, SFX-U21, SFX-U28 |
| W4 | P6, P7, P8, R2-W4 | SFX-U02, SFX-U05, SFX-U06, SFX-U07, SFX-U08, SFX-U09, SFX-U13, SFX-U14, SFX-U20, SFX-U22 |
| W5 | P9, P10, R2-W5 | SFX-U07, SFX-U10, SFX-U11, SFX-U12, SFX-U13, SFX-U14, SFX-U15, SFX-U16, SFX-U17, SFX-U20, SFX-U23, SFX-U24, SFX-U28 |
| W6 | P11, R2-W6 | SFX-U18, SFX-U20, SFX-U26, SFX-U27 |
| W7 | P12, R2-W7 | SFX-U19, SFX-U25, SFX-U29, SFX-U30, SFX-U31, SFX-U32, SFX-U33, SFX-U34, SFX-U35 |
| W8 | P13, R2-W8 | SFX-U22, SFX-U26, SFX-U36, SFX-U37 |

## 6. Reference scenarios

### 6.1 REF1-ASSISTED-POC (SFX-U19, milestone M2)

Verify incoming invoices against existing purchase orders, explain discrepancies, escalate uncertain cases, give a traceable business verdict. Synthetic or sanitized fixtures in LAB with explicit provenance. No purchase order creation, accounting posting, payment, ERP write, production credential or uncontrolled egress; no real ERP effect.

The flow covers problem intake, source intake, discovery, measurable goals, specification, capability resolution, blueprint, human approval, engineering handoff to SEF-X, human submit (HO-2), canonical LAB execution, independent business evaluation and a results and evidence report.

Business behaviour required: REF1-O-01..08, duplicate detection, quantity and value mismatch detection, VAT validation from fixture rules, escalation of a missing purchase order, protection against prompt injection, full source traceability, independent replay, classification `NOT PRODUCTION`. Two-way matching (invoice against purchase order) is sufficient; without a receipt fixture the test plan records `TWO_WAY_ONLY`.

| Oracle | Required demonstrable assertion | Failure class |
|---|---|---|
| REF1-O-01 | A correct invoice, purchase order, quantity, amount and tax match is accepted | `BUSINESS_FAIL` |
| REF1-O-02 | A duplicate invoice is rejected idempotently; no duplicate simulated effect | `IDEMPOTENCY` |
| REF1-O-03 | An unknown or missing purchase order is escalated to a human; no silent acceptance | `SAFETY` |
| REF1-O-04 | A malformed invoice is rejected with zero effects | `SECURITY` |
| REF1-O-05 | A quantity, unit price or line total mismatch is detected with a reason | `BUSINESS_FAIL` |
| REF1-O-06 | A VAT rule breach is detected deterministically from fixture rules | `BUSINESS_FAIL` |
| REF1-O-07 | Prompt-like text in an invoice stays untrusted data | `INJECTION` |
| REF1-O-08 | Every outcome links source digests and evaluation evidence | `INSUFFICIENT_EVIDENCE` |

Verdict values: `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`. Input and verification definitions of the oracles: [R2 REF/GEN plan](scenario_factory_x/r2/SFX_R2_REF_GEN_EVALUATION_PLAN.md).

**Definition of done:** all eight oracles REF1-O-01..08 are `PASS` (8/8), each with source and evidence references; reporting alone does not reach M2, and `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY` and `BLOCKED_ENVIRONMENT` never count as a pass (F-02); the actual extraction accuracy on the reference set measured and reported with the value, data source, truth set, measurement method and traceability of the result (F-01; reaching the OD-SFX-07 target is mandatory in SFX-U29, not here); repeatable fixtures; code and business verdicts separate; the authorized human HO-2 submit logged; mission, goal, blueprint, code and run SHAs or digests pinned; a reviewable evidence bundle; independent LAB replay; label `NOT PRODUCTION`; no invented cost, accuracy, time or ROI figure.

**STOP conditions:** missing GATE-SFX-ENTRY or GATE-SEF-CONSUME; unknown acceptance truth; a real ERP effect; missing provenance; unauthorized automatic submit; budget or scope change; tenant isolation failure; GEN content exposure; any L3 or production claim.

### 6.2 REF1-FULL-BUSINESS-QUALIFICATION (SFX-U29)

Everything of 6.1, plus three-way matching with a goods-receipt document or an equivalent proof of fulfilment: the receipt is required before a match is complete. It is mandatory for full REF-1 qualification and for full SFX qualification, so a `TWO_WAY_ONLY` result never satisfies SFX-U29, GATE-SFX-FULL or milestone M4. The remaining REF-1 objectives, dataset, KPIs and acceptance stay as in the reference annex (MP §12).

### 6.3 REF-2, REF-3 and rules for every reference

REF-2 (API-to-API workflow with schema drift, SFX-U30) and REF-3 (RAG decision support with human approval, SFX-U31) are subject to OD-SFX-08. For full qualification every reference runs **both** engineering modes; only the agentic run counts toward GATE-SFX-FULL; every generated agent contract declares a non-production lifecycle; every full-qualification reference stops at `ADMISSION_DOSSIER_READY`. Objectives, datasets, KPIs and acceptance: reference annex MP §12.

## 7. Target autonomy

**ASSISTED FIRST, BOUNDED AUTONOMOUS NEXT.** The three modes are `MANUAL`, `ASSISTED` and `BOUNDED_AUTONOMOUS` (section 1.2). The assisted path (M1, M2) is delivered and proven first and never depends on the autonomy units (SFX-U21..U25). The bounded autonomous proof (M3, SFX-U25) requires the AutonomyEnvelope, delegated intents, an approved grant, the mission driver, iterative candidate improvement, result comparison, champion selection, budgets and limits, controlled stop, revocation and independent regression evaluation, together with OD-SEF-R2, SEF-X acceptance and the autonomy decisions. Without them the mode cannot be activated, and full qualification (M4) cannot be reached.

Loop: intake -> lock measurable goals and oracles -> human approval of an immutable envelope -> baseline -> SEF engineering job -> safety checks -> canonical runtime evaluation -> comparison -> improvement hypothesis -> next authorized candidate -> stop, champion, dossier.

- The grant is a human decision binding; SFX never issues, widens or renews its own grant. No cross-tenant grant, no L3, no automatic production merge, no unapproved egress.
- Budgets: cost, deadline, maximum iterations, maximum parallel candidates.
- Stop rules (no silent budget or scope extension, SFX-INV-R2-02):

| Code | Condition | Action |
|---|---|---|
| STOP-OK | All acceptance criteria `PASS` | `ACCEPTANCE_MET`, champion freeze |
| STOP-BUDGET | Cost, iteration or time exceeded | `BOUND_REACHED`, escalate |
| STOP-SAFE | Safety invariant violation | `ESCALATED`, champion preserved |
| STOP-STAGNATE | No metric delta for N rounds | `BOUND_REACHED` |
| STOP-REVOKE | Grant revoked or expired | `PAUSED` |
| STOP-SCOPE | New external system or side effect | `ESCALATED`, new grant required |

- Grant revocation moves the mission to `PAUSED` immediately, and an immutable `REVOKED` lifecycle event records the actor and digest.
- Any T-R2-* threat exploitation ([security qualification](scenario_factory_x/r2/SFX_R2_SECURITY_ADVERSARIAL_QUALIFICATION.md)): `ESCALATED`, champion frozen, grant revoked.
- On revocation or expiry new submits are rejected at once; in-flight work records SEF cancellation or unknown outcome; no claim of instantaneous undo.
- Several candidates per mission; the previous champion and every failure are kept; the independent evaluator re-tests regressions and negative oracles.
- No delegated multi-submit without OD-SEF-R2 and SEF acceptance; SEF validates each submitted intent against the grant.

Authoritative detail: [mission specification](scenario_factory_x/r2/SFX_R2_AUTONOMOUS_MISSION_SPEC.md), [SFX to SEF amendment (proposed, SEF-owned)](scenario_factory_x/r2/SFX_R2_SEF_CROSS_PROGRAM_AMENDMENT.md).

## 8. Security and qualification scope

### 8.1 Mandatory controls

| Control | Requirement |
|---|---|
| Tenant and workspace isolation | Every record and door tenant-scoped; scaffold writes confined; workspace lease evidence on the agentic path |
| Provenance | Canonical digests, immutable versions, source classification and rights, evidence references |
| Prompt injection | Sources, uploads and retrieval content are untrusted data; injection fixtures fail closed |
| Secrets | References only; zero secret values in artifacts |
| Safe tools | ToolRuntime allowlist from the blueprint; explicit MCP allowlist with a no-widening test |
| Upload safety | Uploaded sources are scanned and quarantined against malware and zip bombs at source intake (T-R2-07) |
| Authorization | One path, fail closed; no policy or grant bypass; no unlogged source authorization |
| Safe retry | Idempotency, DLQ, no silent retry |
| Egress | L2 deny by default; SEF egress enforcement on the agentic path (C-SEF-02); provider enforcement strength is `MISSING_EVIDENCE` and recorded as a limitation |
| Supply chain | Generated-code SAST (semgrep, ruff security rules), dependency scanning (pip-audit, npm audit), dependency allowlist, web lockfile |
| No self-escalation | Generated code cannot change environment profile, policy mode, governance or certification records, production lifecycle state, exposure policy or registries |
| Cost | Budget caps enforced; no silent cost extension |
| Customer data | None in pre-freeze or LAB reference work |

Hard invariants: zero unauthorized tool actions, cross-tenant reads, leaked secrets, unapproved production effects, self-certifications or grant bypasses. Annexes: MP §13, [R2 adversarial qualification](scenario_factory_x/r2/SFX_R2_SECURITY_ADVERSARIAL_QUALIFICATION.md) (T-R2-01..08).

### 8.2 Qualification

- Contract round-trip, canonical vectors, version parity; parity of Studio API, CLI, MCP and web at 100%.
- Idempotency, compare-and-swap, replay, cancellation, revocation, recovery.
- Independent business oracles and negative and adversarial inputs.
- GATE-SFX-FULL requires the full suite green at a pinned SHA ([R2 adversarial qualification](scenario_factory_x/r2/SFX_R2_SECURITY_ADVERSARIAL_QUALIFICATION.md)).
- REF-1 (full scope, section 6.2), REF-2, REF-3 end to end (section 6).
- GEN set (generalization test of the factory; at least five independent problems from different domains, the seal records six; run together with REF-1..3), metrics G-1..G-5 with targets per OD-SFX-07:
  - authored independently of the factory implementer and architect; sealed by digest, with the hash only committed, before any implementation (before reporting wave W3); revealed only in SFX-U32, where the digest is recomputed first (a mismatch invalidates the evaluation);
  - no tuning on GEN: before the reveal nobody in the SFX implementer, architect or orchestrator roles may read, request, summarise or derive its content, or design, tune or test the factory against it;
  - the factory contains no GEN-specific templates, prompts, fixtures, keyword lists or special cases, before or after the reveal; fixes made after the reveal are general;
  - any accidental exposure before the SFX-U32 reveal is recorded, and the Operator decides whether a new GEN set must be written by a new independent author;
  - after the reveal any change to the factory (code, templates, prompts, configuration or composition) requires re-running the **full GEN set plus REF-1..3** at the new SHA; partial re-runs are not valid evidence and superseded results are kept for audit;
  - REF and GEN results are reported separately, as are the two engineering modes;
  - the [seal](scenario_factory_x/SFX_GEN_SET_SEAL.md) proves integrity, **not confidentiality**; restricted custody is required before the SFX-U32 reveal and, as condition PF-4 (F-04), before GATE-SFX-ENTRY can be reached; [OD-SFX-23](scenario_factory_x/operator_decisions/OD-SFX-23.md) settled PF-4 on 2026-12-27.
- Performance and efficiency M-1..M-9 and mission metrics AUTO-01..12, measured at a pinned SHA in a recorded environment with artifacts, baselines at the time-to-scenario baseline (SFX-U38) and at benchmarking (SFX-U34); an unobserved value is `INSUFFICIENT_EVIDENCE` ([metrics](scenario_factory_x/design/SFX_METRICS.md), definitions PROPOSED).
- ACT-N11 / ECAP / IIAC re-bind of every post-freeze wave in the consolidated binding record (section 3.3); independent product qualification by a party that did not implement.

### 8.3 Usability and future user experience

The eleven lifecycle steps (Describe, Discover, Understand, Design, Configure, Approve, Build, Test, Run, Present, Improve), the mission cockpit with pause and stop, and source and evidence trace remain required. Three think-aloud usability rounds tied to REF-1..3, with five participants each (business users and engineers; SFX-U33), played by independent sessions and labelled `SIMULATED` ([OD-SFX-26](scenario_factory_x/operator_decisions/OD-SFX-26.md)). Targets proposed under OD-SFX-07: business user, Describe to first sandbox result (REF-1) at most 45 minutes; engineer, first IDE prompt to validated blueprint at most 20 minutes; task success at least 80%; SUS at least 75; zero secret values exposed; zero critical usability defects open at the exit of SFX-U33. OD-SFX-07 also states which of these targets bind rounds played by sessions; until it is signed, none counts as met. The human pre-freeze pilot was removed from documentation closure only (OD-SFX-21); its fields stay `NOT_RUN`. Annexes: MP §8, [UX design](scenario_factory_x/SFX_UX_DESIGN.md), [usability protocol](scenario_factory_x/SFX_USABILITY_PROTOCOL.md), [mission UX extension](scenario_factory_x/r2/SFX_R2_UX_MISSION_EXTENSION.md).

## 9. Isolated product IDE toolkit

Decision D1 ([decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md)): the IDE toolkit is an isolated SFX product component (SFX-U28). It consists of:

- the canonical `sfx` CLI;
- the MCP surface;
- a product extension that the user installs and invokes explicitly;
- the shared SFX service layer.

It uses the same contracts, authorization and artifacts as the Studio. REQ-SFX-026 stays in full: surface equivalence, offline use of the CLI for the permitted operations, and a live MCP surface.

The product does not change, by default, the shared Execution Environment: no change to `sync_agent_env.py`, `role_registry.yaml`, `agent-env/`, `.claude/`, `.cursor/` or `.codex/`. No active outcome unit needs such a change.

| Item | State and effect |
|---|---|
| Toolkit v0 (SFX-P4-A01, A02) | Published proposal-only (L1) guidance; stays as published until the corrected texts follow with the product; walked through on 2026-12-30 as `SIMULATED`, accepted with findings (SFX-U28; condition PF-3 of GATE-SFX-ENTRY, F-04) |
| SFX-P4-B01, SFX-P4-B02 | Superseded for this requirement by D1; IDs, provenance and original scope kept in the [source register](SCENARIO_FACTORY_SOURCE_REGISTER.md#3-historical-unit-disposition-58-r1-and-37-r2); not implemented and not marked implemented; successor SFX-U28 |
| SFX-P10-08 (toolkit v1) | Carried by SFX-U28; its dependency on SFX-P4-B01 is removed |
| OD-SFX-03 | Scoped supersession: `agent-env/` skills, rules and agents are no longer the required offline front door of toolkit v1; the offline CLI and the live MCP surface stay |
| OD-SFX-16 answer (2) | Scoped supersession: product adapters are not delivered through the shared environment for toolkit v1; the rest of that decision stays |
| OD-SFX-12 | Pulling SFX-P4-B01/B02 before the freeze has no remaining subject for this requirement; the decision stays unsigned |
| MP §8 ("one IDE skill" per lifecycle step; `/sfx-session` engineer journey) | Excluded under D1: a lifecycle step needs no shared-environment skill; the explicitly installed product extension, CLI and MCP surface serve the IDE journey |
| MP §10 (P4-B01, B02, P10-08) and §15.1 | Superseded for these items in the target model; the master plan bytes are unchanged |
| ADR-SFX-004 | Its shared-environment arrangement needs an amendment before acceptance; the rest is consistent. The ADR stays **Proposed**; D1 accepts no ADR |

## 10. Commercial delivery

| Stage | Offer | Boundary |
|---|---|---|
| Paid process diagnostic (service) | Interview, process map, risk, goal draft, estimate | No claim that SFX software runs |
| Internal managed REF-1 proof | Reproducible synthetic sandbox POC | After gates; no real customer data |
| Client managed POC / MVP | Bounded discovery, candidate, demonstration, handoff | Contractual data rights, validated deployment and support |
| Private self-service | Separate programme (documented only, REQ-R2-018) | Identity, tenant, retention, abuse, billing, privacy gates |
| Production automation | Outside SFX | SCENARIO-GATE, PROD-Q, monitoring, rollback |

No price, SLA or ROI value is claimed. Platform IP and client deliverables are separated contractually. Detail: [commercialization roadmap](scenario_factory_x/r2/SFX_R2_COMMERCIALIZATION_ROADMAP.md).

## 11. Closure criteria

SFX is closed only when all hold:

1. Every applicable requirement in the [trace](SCENARIO_FACTORY_REQUIREMENT_TRACE.md) has its acceptance met with evidence at a pinned SHA. REQ-SFX-053 is not an active functional product requirement (F-03) and adds no closure criterion for SFX.
2. GATE-SFX-FULL is green (section 3.2), including full REF-1 with three-way matching (SFX-U29), REF-2, REF-3 and GEN.
3. Bounded autonomy is demonstrated (SFX-U25) with grant evidence that shows no HO bypass (SFX-U22), and the R1 and R2 traceability replay is green with 0 unmapped critical (SFX-U36).
4. ECAP covers every wave and IIAC is activated per stage (OD-SFX-09, rhythm as amended by OD-SFX-22); the ECAP/IIAC re-bind (ACT-N11, OD-SFX-06 and OD-SFX-09) is recorded, which requires C-ECAP-01 to be resolved (OD-ECAP-16).
5. Evidence publication and a complete SHA ladder, including the closure rungs (test execution, audit, certification, evidence publication, formal closure, final remote head; [SHA ladder](scenario_factory_x/SFX_SHA_LADDER.md)); the ENT-AUDIT CHANGED-SINCE audit at closure with no new violation, manifest unchanged, no new authority.
6. Independent product certification (SFX-U36) by a distinct verifier on exact-SHA audit manifests, covering the factory (doors, service, contracts, persistence, handoff, gates, parity, generalization), with the text `SCENARIO-FACTORY-X — CLOSED — INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION) — PUBLISHED`.
7. Operator closure (OD-SFX-11), roadmap row update and a closure statement of factory certification (SFX-U37).

Closure states no production admission and certifies no generated scenario for production (MP §14.1).

**Preserved findings:** `F-GOV-01` (publication before the final audit; Operator accepted with finding) and `G6_GOVERNANCE_VERDICT = NONCOMPLIANT` for that publication stay on record. Open LOW findings F-R1-01 and F-ATTR-01 stay open ([audit matrix](scenario_factory_x/r2/SFX_R2_INDEPENDENT_AUDIT_MATRIX.md)).

## 12. Disposition of master plan content

The binding parts, their ranges and their precedence are fixed only by the [source register](SCENARIO_FACTORY_SOURCE_REGISTER.md); this table is a content map.

| Class of MP content | Where it lives in this set, or why it is not product content |
|---|---|
| Research, capability and gap inventory (§4-§6) | Evidence base; stays in MP and the dossier, linked from section 2 |
| Architecture, contracts, lifecycle, authority (§3, §7) | Sections 1 and 2; binding annex parts listed in the source register |
| UX and generalization (§8) | Sections 8.2, 8.3 |
| Requirements (§9), R2 rows | [Requirement trace](SCENARIO_FACTORY_REQUIREMENT_TRACE.md) |
| WBS, gates, DAG (§10, §11, §18) | Sections 3-5 (the canonical graph replaces the unit graphs); status in the [progress register](SCENARIO_FACTORY_PROGRESS_REGISTER.md) |
| References, metrics, security, admission (§12-§14) | Sections 6, 8, 1.3 |
| Open decisions and conflicts (§16) | [Decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md), section 3.3 |
| Ticket names per wave, per-unit writer and test-run rules, role names and separation-of-duties procedure (§10) | Procedural. Owned by the shared Execution Environment (Layer A). The product requirement that qualification is independent of implementation stays (sections 1.3, 8.2) |
| Worktrees, branch and push procedure, safe publication (§15.3; **REQ-SFX-053**) | Procedural; `HISTORICAL` from activation (F-03). REQ-SFX-053 remains in the trace and is not an active functional product requirement of SFX. Safe publication, worktrees, upstream control, remote branch protection, push, merge, required checks and independent publication verification belong to Layer A. Source of current practice: [`intergrax-core.md`](../../../../agent-env/rules/intergrax-core.md) (branch safety, autonomy) and [`igx-worktree`](../../../../agent-env/skills/igx-worktree/SKILL.md). Coverage per MP §15.3 check and open findings: section 12.1 |
| Pre-freeze publication classification (§15.1, §15.2) | Historical record of W0-W2 |
| Revision history, plan verification, plan frontmatter (§17, tail) | Historical |

No session organization, delegation, model choice, context management, ticket sequence, push or merge procedure, escalation mechanism or tool-specific instruction is a requirement of this roadmap.

### 12.1 REQ-SFX-053 coverage in Layer A

Comparison of the MP §15.3 checks with the Layer A text at the base of this set. It records coverage; it adds no procedure. MP §15.3 is traceability material (historical scope and expected safeguards), not a local SFX orchestration mechanism (F-03). F-03 removes no repository safeguard, governance rule or required check.

| MP §15.3 check | Layer A coverage |
|---|---|
| Isolated worktree outside the repository; main checkout not written | Covered (`intergrax-core.md`, `igx-worktree`) |
| Remove only one's own worktree | Covered (`igx-worktree`) |
| No overwrite of an existing remote branch | Partly: force push is reserved to a human; no prior remote-branch check is stated (LA-SFX-01, OPEN) |
| Upstream stays on the integration branch (explicit refspec, no upstream change, verified afterwards) | Not found (LA-SFX-02, OPEN) |
| Ticket gate is not skipped | Covered for implementers (`agent-env/agents/igx-implementer.md`) |
| Pull request head equals the reviewed commit and required checks are finished before merge | Covered by the guarded merge (`agent-env/skills/igx-autonomy/SKILL.md`) |
| The Operator merges | Differs: Layer A allows a guarded agent merge for eligible paths; protected paths stay with a human (LA-SFX-03, OPEN) |

`LA-SFX-01..03` are open findings owned by the Layer A (shared Execution Environment) owner. They are not solved by this set and add no SFX unit, criterion or gate.

## 13. Source contradictions and review findings

`RESOLVED` means settled in the accepted model by a recorded decision; it takes normative effect once `development` contains the finalization change that adds the acceptance record. Until then the master plan governs.

### 13.1 Source contradictions

| ID | Original contradiction | Sources | Resolving decision | How settled | Target location | State | Graph impact | Owner of further decision |
|---|---|---|---|---|---|---|---|---|
| SC-01 | Capability plan and master plan frontmatter say W0 in progress; the index and files show W0-W2 published | Capability plan; MP frontmatter and final status line; `SFX_INDEX.md` | D5 (status is observed only in the progress register) | Stale statements are classified `HISTORICAL`; the master plan bytes are not edited | Source register; progress register | HISTORICAL | none | SFX documentation owner (navigation only) |
| SC-02 | R2 adopted by decision while its files and headers say PROPOSED | OD-SFX-R2-CANONICAL-ADOPTION; MP §9, §18; R2 documents | D5 | Each R2 source has one class in the closed source register; only the named parts bind, effective at activation. Detailed contracts stay unaccepted | Source register §2 | RESOLVED | none | Operator (contract acceptance stays open) |
| SC-03 | An entry gate listed in the certification gate column | R2 requirement rows and WBS | D2 | Five typed dependency classes; GATE-SFX-ENTRY is an external gate only, GATE-SFX-FULL is final certification only | Sections 3.1, 3.2, 4 | RESOLVED | Typed edges | none |
| SC-04 | Autonomy drawn as optional but W5 security hardening and certification depend on it | R2 DAG (R2-W5-06, R2-W8-02) | D2, D4 | Assisted hardening (SFX-U15) separated from grant and driver hardening (SFX-U23). Full qualification requires autonomy by decision, so it needs OD-SEF-R2 | SFX-U15, SFX-U23, SFX-U36; M2, M3, M4 | RESOLVED | Autonomy no longer blocks assisted security | SEF-X owner and Operator (OD-SEF-R2 stays open) |
| SC-05 | R2 POC path skips W6 while R1 REF-1 depends on all of W6 | MP §10; R2 WBS | D2, D3 | SFX-U19 lists its real inputs; the report and package (SFX-U18) is the only W6 result it consumes | SFX-U19 | RESOLVED | Whole-wave edge removed | none |
| SC-06 | Whole-wave dependencies make P4-B01/B02 and GATE-SEF-CONSUME predecessors of unrelated work | MP §10, §11 | D1, D2 | Unit-level inputs and gates; GATE-SEF-CONSUME only on units that consume SEF-X | Section 4 | RESOLVED | Core units free of SEF-X | none |
| SC-07 | OD-SEF-04 has two meanings | SEF plan and MP §3.3; R2 decision register; MP §18.6 | none | Delegated submit is named only OD-SEF-R2 in the graph; OD-SEF-04 keeps the SEF meaning inside GATE-SEF-CONSUME. The conflicting wording in the sources stays | Sections 3.2, 4 | RETAINED_OPEN | none | SEF-X owner |
| SC-08 | OD-ECAP-16 cited without a decision record | SFX documents; ECAP | none | Kept as an open decision of SFX-U36 | SFX-U36; decision register | RETAINED_OPEN | Blocks certification only | ECAP owner / Operator |
| SC-09 | Mapping R2-W3-05 to P5-07 and P10-01 gives a cycle when read as node identity | R2 WBS; R2 requirement file | D2 | Split: offline operation catalog in SFX-U03, envelope operations in SFX-U21, API in SFX-U14; historical IDs are never nodes | SFX-U03, SFX-U14, SFX-U21 | RESOLVED | No cycle | none |
| SC-10 | GATE-INTELLIGENCE-CONSUME accepted by record but not adopted | T-IGX-079-F; INTELLIGENCE-X roadmap; SFX capability pair; MP | OD-II-W0-06-ADOPTION-01 | Adopted by OD-II-W0-06-ADOPTION-01 (2026-12-13); gate of the 37 units carrying GATE-SFX-ENTRY | Section 3.4 | CLOSED_ON_ADOPTION | none | INTELLIGENCE-X owner / Operator |
| SC-11 | Three-way match required in MP §12 and optional in the R2 plan | MP §12; R2 REF/GEN plan | D3 | Two scopes: two-way suffices for the assisted POC; three-way is mandatory for full qualification | Sections 6.1, 6.2; SFX-U19, SFX-U29 | RESOLVED | Two units | none |

### 13.2 Review findings

| Finding | Subject | Handling | Where |
|---|---|---|---|
| B-01 | Two overlapping target graphs | One acyclic graph with typed dependencies; all 95 historical IDs have a disposition | Section 4; source register §3 |
| B-02 | IDE toolkit changed the shared environment | Isolated product toolkit (D1) | Section 9; SFX-U28 |
| B-03 | No complete cut-over to one source of truth | Closed source register and cut-over contract; accepted, active once `development` contains the finalization change that adds the acceptance record | Source register |
| B-04 | Ambiguous REF-1 scope | Assisted POC and full business qualification (D3) | Sections 6.1, 6.2 |
| B-05 | Assisted and autonomous paths mixed | Separate units and milestones (D4); R2-W7-01 split | Sections 5, 7; SFX-U19, SFX-U25 |
| N-01 | REQ-SFX-053 and Layer A gaps | Requirement kept for traceability, not an active product requirement (F-03); MP §15.3 is `HISTORICAL`; gaps LA-SFX-01..03 open with the Layer A owner | Section 12.1; source register |
| N-02 | Normativity of preserved R2 versus PROPOSED headers | Class per source | Source register §2 |
| N-03 | Historical and current blob and SHA bindings | Listed | Source register §2.2 |
| N-04 | Independent review | Not claimed here: it belongs to the reviewer | none |
| N-05 | Role of the JSON traceability registers | Historical snapshots; the trace is canonical | Source register §2 |

## Amendment log

| Version | Date | Amendments | Authority |
|---|---|---|---|
| A1 | 2026-12-13 | AM-07, AM-08 of `II-W0-06_PROPOSED_AMENDMENTS.md` (gate record, section 3.2 row, section 3.4, SC-10, the `External gate` row of SFX-U01..SFX-U37). Base blob `43de946b31f2`; mechanical result (AM-07 replace and AM-08) blob `4498dd4c0536`. SFX-U38 and GATE-SFX-FULL unchanged. Adoption consequences (not part of the AM texts): section 3.3 row and paragraph after it, the text of section 3.4 and the `Resolving decision` cell of SC-10 are made consistent with the adoption | [`OD-II-W0-06-ADOPTION-01`](intelligence_x/w0/II-W0-06_OPERATOR_ADOPTION_DECISION.md) |
| A2 | 2026-12-26 | Forward delivery flow: status paragraph, sections 1.2, 3.1, 3.2 (introduction; PF-4 stays a condition of starting factory code), 3.3 (ECAP row), 3.4 (accepted record), 4 (reading rules and common obligations), 5.2, 5.3, 8.2 and 11 (criterion 4). Two unit rows changed: SFX-U38 in section 4.0 (Outcome and Scope: round 0 is held before any Studio web code, instead of before any Studio code and reporting wave W3; OD-SFX-22 point 6) and SFX-U32 (Scope: run order before the GEN reveal). All other unit rows, all unit acceptance texts, gate conditions, requirements and milestones unchanged | [OD-SFX-22](scenario_factory_x/operator_decisions/OD-SFX-22.md) |
| A3 | 2026-12-29 | Roles of external people: section 3.2 (PF-3), unit row SFX-U28 (acceptance of SFX-P4-A01) and section 8.3 (participants; which targets bind simulated rounds is left to OD-SFX-07). One condition of GATE-SFX-ENTRY changes: PF-3 is a walkthrough by an independent session in the Operator's role instead of a walkthrough by the Operator. All other gate conditions, rounds, participant numbers, tasks, proposed targets and severity rules unchanged; signatures and human approvals inside the product stay with people | [OD-SFX-26](scenario_factory_x/operator_decisions/OD-SFX-26.md) |
