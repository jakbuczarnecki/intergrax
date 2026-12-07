# SCENARIO-FACTORY-X product roadmap (CANDIDATE canonical entry)

**Status: CANDIDATE. Not accepted. Authorizes nothing.**

**Authority switch rule:** This SFX roadmap set is a CANDIDATE and is not accepted. [`SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) (R1 with the section 18 R2 overlay) remains the only normative SFX master plan until this set has passed the required qualification and the Operator has explicitly accepted it. The acceptance record must, in the same change, mark the master plan as superseded, so that two normative master plans never exist. Until then, where the two differ, the master plan governs.

This document states WHAT SFX must deliver. A mandate states what is authorized; the shared Execution Environment states how work is carried out ([`POLICY-HIERARCHY.md`](../../../../governance/POLICY-HIERARCHY.md)). Preparing, reviewing, merging or accepting this document starts no work. `IMPLEMENTATION_AUTHORIZED = NO`.

Companion documents of the set: [requirement trace](SCENARIO_FACTORY_REQUIREMENT_TRACE.md) · [progress register](SCENARIO_FACTORY_PROGRESS_REGISTER.md) · [Operator decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md). Evidence dossier: [`SFX_INDEX.md`](scenario_factory_x/SFX_INDEX.md).

Baseline of every status in the set: audit baseline `266357417e253c1b3cb39a5b1175ef8b152dbba7`, actual base `2562ca78c` (#1046 and #1048 reconciled; documentation only, no recorded gate or SFX status changed).

Abbreviations: **MP** = SFX master plan. Where this document says "authoritative detail: MP §n", that section keeps authority over the detail. A switch of authority does not make master plan sections binding by itself: the acceptance record must list the sections that remain binding as referenced annexes and exclude their procedural rows and tool-specific wording (section 12). Annexes are not a master plan.

## 1. Product goal

SFX turns a business problem into a specified, built, sandbox-executed, business-evaluated, improved and deliverable scenario, composed only from existing platform mechanisms. It is not an agent generator, a code generator, an application generator or an IDE toolkit; those are at most parts of it. A code pass is never a business pass.

### 1.1 Full product cycle

| # | Stage | Result the user gets | Contracts | Units (R1 / R2) |
|---|---|---|---|---|
| 1 | Business Problem | Stated problem, untrusted free text | CON-01 | P5-02, P10-05 / R2-W3-01 |
| 2 | Source Intake | Provenance, classification and rights of every source | CON-R2-03 | P7-03 / R2-W3-02 |
| 3 | Discovery | Adaptive interview, editable understanding | CON-02, CON-12 | P6-01, P6-03 / R2-W4-01 |
| 4 | Measurable Goals | Goals and acceptance criteria; missing acceptance truth blocks | CON-01, CON-03 | P6-02 / R2-W3-01, R2-W4-01 |
| 5 | Specification | Validated, versioned business specification | CON-03 | P6-02 |
| 6 | Capability Resolution | Closed-world resolution of needs to platform capabilities, with gaps | CON-04 | P7-01 |
| 7 | Blueprint | Versioned composition, L2 profile, integration plan, test plan, human approval | CON-05, CON-06, CON-07, CON-13 | P7-02..04 / R2-W4-02, R2-W4-03 |
| 8 | Engineering Handoff | Scaffold baseline, or SEF-X engineering through a human-submitted intent | CON-08, CON-15 | P8-01..03 / R2-W4-04..08 |
| 9 | Canonical Runtime Execution | L2 sandbox runs only through `execute_scenario_task` and the Intergrax Runtime | CON-09 | P9-01 |
| 10 | Business Evaluation | Independent business oracles and verdict, separate from the code verdict | CON-R2-05, CON-16 | P9-01 / R2-W5-01 |
| 11 | Candidate Improvement | Hypothesis, next candidate, champion comparison without security regression | CON-R2-04, CON-R2-06 | P7-04 / R2-W4-05, R2-W5-02, R2-W5-03 |
| 12 | Reporting, ROI and Delivery Package | Business report, sourced ROI, portable package, catalog entry, admission dossier | CON-09, CON-10, CON-11, CON-14, CON-17 | P11-01..04 / R2-W6-01..05 |

Stage authorization, owner and gate per stage: [R2 lifecycle stage specification](scenario_factory_x/r2/SFX_R2_LIFECYCLE_STAGE_SPEC.md). Authoritative detail: MP §7, §8, §18.

### 1.2 Execution modes

| Mode | Who drives | Preconditions |
|---|---|---|
| `MANUAL` | The user performs every stage; SFX records and validates | GATE-SFX-ENTRY for the implementation |
| `ASSISTED` | SFX proposes; a human approves; a human submits every engineering intent (HO-2) | as above; GATE-SEF-CONSUME for agentic engineering |
| `BOUNDED_AUTONOMOUS` | SFX drives improvement iterations inside a human-issued grant | OD-SFX-R2-01, OD-SEF-R2 and SEF acceptance; until then not activatable |

L2 sandbox operations need approval in `MANUAL` (a separate approval) and `ASSISTED` (per approval); in `BOUNDED_AUTONOMOUS` they run under the pre-approved grant. SFX-INV-R2-01: a mode never elevates the authority level; L3 and production effects remain forbidden in all modes.

Authoritative detail: [R2 mission specification](scenario_factory_x/r2/SFX_R2_AUTONOMOUS_MISSION_SPEC.md) (SFX-INV-R2-01..03), MP §18.2.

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

SFX adds **no** second Nexus, ToolRuntime, memory, persistence store, contract registry, authorization authority, engineering engine, FSM or production admission. The R2 mission lifecycle is a **projection** of artifact versions and SEF job references, not a second state machine. `ApplicationManifest`, `ApplicationPackage` and `ApplicationGraphSpec` do not change; the catalog is a Tier-2 sidecar, metadata only. Authoritative detail: MP §5, §7.3, §7.5, §7.6, §18.1.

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

The table is a summary. MP §7.7 is the authoritative detail, including how each rule is verified.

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
| Formal entry gate | Must hold before the work starts |
| Real product dependency | One unit consumes another unit's result (sections 4 and 5) |
| Qualification gate | Must be green before evidence counts toward wave certification; never an entry condition for the work that produces that evidence |
| Proposed future dependency | Recorded, not adopted; not a gate |
| Operator-decision dependency | Needs a decision in the [decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md) |

### 3.2 Gates

| Gate | Class | Conditions |
|---|---|---|
| ARCH-FREEZE CLOSED | Formal entry (external) | Owned by [ARCH-FREEZE](ARCH_FREEZE_ROADMAP.md). Not confirmed closed at the baseline |
| GATE-SFX-ENTRY | Formal entry for SFX-P4-B and P5+ | ARCH-FREEZE CLOSED; ADR-SFX-001..006 Accepted (OD-SFX-06); OD-SFX-05, 09, 14 signed; capability inventory re-pinned at `FREEZE_CERTIFICATION_SHA`; GEN set sealed. A further accepted but not yet adopted dependency is recorded in section 3.4 |
| GATE-SEF-CONSUME | Formal entry for agentic engineering (SFX-P8-03, R2-W4-06..08, agentic REF runs) | ADR-SEF-001 Accepted; OD-SEF-04 (FSM to ticket binding) resolved; CON-N-01..05 and CON-E-01/02/04/05 implemented; SEF GATE-SEF-FULL; SEF scoped B6 (T-P12-003); OD-SFX-10 signed; SEF records SFX as intake consumer (C-SEF-01); dispositions of C-SEF-01, C-SEF-02 and C-SEF-03 (MP §11 gate summary) |
| GATE-SFX-FULL | Qualification | REF-1, REF-2, REF-3 and the GEN set verified end to end in `AGENTIC_ENGINEERING` on Accepted and certified SEF-X mechanisms (GATE-SEF-CONSUME including GATE-SEF-FULL and SEF scoped B6); HO-1..7 green; network restriction proven (C-SEF-02). Scaffold-only runs do not count |
| Internal demo gate | Exit evidence of R2-W6-03/04 | Sandbox POC packaging only; not factory certification |

### 3.3 Cross-program dependencies

| Program | Relation |
|---|---|
| SEF-X | SFX consumes it; one-way edge (OD-SFX-10 open); SEF-X does not depend on SFX. Open conflicts C-SEF-01 (consumer registration), C-SEF-02 (egress enforcement is optional on the SEF side), C-SEF-03 (`VerificationRecord` has no SEF task), C-SEF-04 (READINESS kit coupling) |
| Enterprise Campaign / ECAP | Every post-freeze wave ends with a re-bind: ECAP A1-A8 delta audit, D1-D6 classification, IIAC ACT-N11 audited re-bind, independent review. C-ECAP-01 (ECAP section 16 applicability) is OPEN and blocks R2-W8-03 until OD-ECAP-16 |
| Integrax Intelligence | Consumer relation; additive SFX-P5+ rule accepted by the SFX owner, adoption (IX-R02) not executed (section 3.4, SC-10). II-W8-07 delivers a consumer contract with a reference adopter, not an SFX product build. INTELLIGENCE-X does not depend on completing SFX |
| Adaptive Harness Evolution | No SFX entry dependency: the [AHE roadmap](../plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md) states that AHE completion is not a mandatory prerequisite for starting Scenario Factory. Optional consumption through accepted public contracts, no private adaptive harness; AHE-W8-03 (Scenario Factory integration) is AHE-owned work and adds no SFX unit or gate |
| SCENARIO-READINESS-X | Runs in parallel; SFX does not block it, defines no Delivery Kit template and does not duplicate its settlement reference (C-RDY-01) |
| SCENARIO-GATE | SFX is not a predecessor; the gate is needed only for production admission of a generated scenario |
| PROD-Q | Live provider qualification per integration before any production use |

### 3.4 Pending adoption note: `GATE-INTELLIGENCE-CONSUME`

This is not a gate of this roadmap today: it is not part of GATE-SFX-ENTRY, not a step of the critical path and not a wave blocker. Its status is **proposed, owner acceptance recorded, adoption not executed**.

- Accepted record: [`T-IGX-079-F`](../../../../governance/tickets/T-IGX-079-F.md) R8 (2026-12-04): SFX-P5+ needs the GATE-SFX-ENTRY predicates and this gate; R1/R2 unchanged.
- Unexecuted: the adoption (II-W0-06, product result IX-R02), including the SFX dependency overlay and the II-FIND-11 and II-FIND-12 edits. Approval of its plan is not execution. II-FIND-12 corrects "sole predecessor" wording to "required, not only", so the predecessors listed here must not be read as the only possible future ones.
- The [INTELLIGENCE-X roadmap](intelligence_x/INTELLIGENCE_X_ROADMAP.md) states that SFX-P5+ consumption takes effect only through that adopted dependency and that the gate record belongs to the Operator / authorized certifier ([reconciliation](intelligence_x/INTELLIGENCE_X_SOURCE_RECONCILIATION.md)). The gate is not reached. Open item: SC-10.

## 4. Waves and R1 work breakdown (P0-P13)

| Wave | Phases | Outcome | Class |
|---|---|---|---|
| W0 | P0 | Registration, master plan, capability pair, dossier | Pre-freeze documentation |
| W1 | P1, P2 | Research, inventory, ADR-SFX-001..006 Proposed, 17 contract designs | Pre-freeze documentation |
| W2 | P3, P4-A | UX design, GEN seal, proposal-only IDE toolkit v0 | Pre-freeze documentation and tooling |
| W3 | P4-B, P5 | Foundations: package, contracts, canonicalizer, persistence, host, CLI | After GATE-SFX-ENTRY |
| W4 | P6, P7, P8 | Discovery to blueprint, engineering handoff | After W3 |
| W5 | P9, P10 | Qualification and security gates, Studio API, MCP, web, parity | After W4 |
| W6 | P11 | Reporting, ROI, catalog, admission dossier | After W5 |
| W7 | P12 | REF-1..3, GEN, usability rounds, performance | After W6 |
| W8 | P13 | Closure and independent product certification | After W7 |

Dependencies and acceptance below are taken from MP §10 (the W7 to W8 edge from MP §11), which stays authoritative for files, tests and evidence per unit. `GATE` means GATE-SFX-ENTRY. A wave name as a dependency means every unit of that wave. Tool-, ticket- and session-specific wording of MP §10 is historical and is not a requirement of this roadmap; the unit identifiers stay for traceability.

| Unit | Wave | Result | Depends on | Acceptance | Requirements |
|---|---|---|---|---|---|
| SFX-P0-01 | W0 | Programme registration, plan and OD-SFX-01..04 records | — | Recorded approval by operator or delegate | SFX-024 |
| SFX-P0-02 | W0 | Roadmap A1–A10 | P0-01 | no new failures vs `eadb1c21` | SFX-024 |
| SFX-P0-03 | W0 | SSOT plan + capability pair + dossier skeleton | P0-01 | links valid | SFX-024, SFX-053 |
| SFX-P1-01 | W1 | Competitive evidence matrix | W0 | 100% cited/UNKNOWN | - |
| SFX-P1-02 | W1 | IDE + MCP client facts | W0 | resolves GAP-07/ME | - |
| SFX-P1-03 | W1 | Inventory re-pin incl. CW qualification status | W0 | every CAP classified | - |
| SFX-P2-01 | W1 | ADR-SFX-001..006 + ownership review (ToolRegistry, ECAP §16) | P1 | independent review (reviewer is not the author) | SFX-040, SFX-054 |
| SFX-P2-02 | W1 | Contract drafts as JSON Schema (docs) + canonicalization spec + metric definitions G-1..5 | P2-01 | review | SFX-039 |
| SFX-P3-01 | W2 | UX journeys, IA, static prototype (Artifact, outside the repo product paths), usability protocol, round 0 | P2-01 | TTFS baseline | SFX-013, SFX-014, SFX-015, SFX-016, SFX-017, SFX-018, SFX-019, SFX-020, SFX-021, SFX-022, SFX-023, SFX-025 |
| SFX-P3-02 | W2 | GEN set authored and sealed independently of the factory implementer and architect | P2-02 | sealed before W3 | SFX-046 |
| SFX-P4-A01 | W2 | IDE toolkit v0: declarative, proposal-only (L1) guidance covering discovery to test plan and presentation, output against the P2-02 schemas (historical W2 form: MP §10) | P2-02 | operator walkthrough on REF-1 text | SFX-026 |
| SFX-P4-A02 | W2 | IDE toolkit v0 persona briefs (declarative; historical W2 form: MP §10) | P4-A01 | personas read-only except architect drafts | SFX-026 |
| SFX-P4-B01 | W3 | Historical MP §10 unit, pending PROP-SFX-IDE-01 (section 9): generated IDE agent definitions for the toolkit | GATE | historical, as MP §10 | SFX-026 |
| SFX-P4-B02 | W3 | Historical MP §10 unit, pending PROP-SFX-IDE-01 (section 9): registration of those IDE agents | P4-B01 | historical, as MP §10 | SFX-026 |
| SFX-P5-01 | W3 | Tier-2 package via `intergrax.scaffold new-agent` | GATE | boundaries green | - |
| SFX-P5-02 | W3 | Contracts CON-01..07 | P5-01 | 100% schema round-trip | SFX-002, SFX-003, SFX-004, SFX-005, SFX-007, SFX-009 |
| SFX-P5-03 | W3 | Contracts CON-08..17 | P5-01 | same as SFX-P5-02: 100% schema round-trip | SFX-008, SFX-011, SFX-012 |
| SFX-P5-04 | W3 | Canonicalizer (RFC 8785) + schema export + drift test | P5-02/03 | deterministic digests | SFX-033, SFX-045 |
| SFX-P5-05 | W3 | Persistence adapters over CW, Session and LR (§7.5) incl. lifecycle-record CAS | P5-04 | append-only + CAS + tenant isolation | SFX-012, SFX-027, SFX-033, SFX-043 |
| SFX-P5-06 | W3 | Tier-3 host via `new-application`; root workspace member; `.gitignore` `node_modules/`; `web/` excluded from package discovery | P5-01 | host boots LAB | SFX-001 |
| SFX-P5-07 | W3 | Service layer + CLI v0 (validate/show/canonicalize; offline L0/L1) | P5-04, P5-06 | PC-2 for CLI | - |
| SFX-P6-01 | W4 | Discovery agent (AgentContract **lifecycle STAGING explicit**), LAB via NexusLoop | W3 | completeness ≥ OD-SFX-07 target | SFX-002, SFX-010, SFX-014 |
| SFX-P6-02 | W4 | Spec author (LLM) + deterministic validator | P6-01 | invalid specs rejected with pointer | SFX-003 |
| SFX-P6-03 | W4 | Session resume (SessionManager + `SfxSessionState` artifact) | P5-05 | resume in either door | SFX-043 |
| SFX-P7-01 | W4 | Capability resolver (catalog + UCA gap classes), deterministic | W3 | REF-1 golden | SFX-004 |
| SFX-P7-02 | W4 | Blueprint + profile composer (L2 profile: LAB, fixture adapters, egress deny) | P7-01 | deterministic digest | SFX-005, SFX-006, SFX-031, SFX-034 |
| SFX-P7-03 | W4 | Integration setup assistant (secret refs only) | P7-02 | 0 secret values | SFX-007, SFX-030 |
| SFX-P7-04 | W4 | Blueprint versioning + semantic diff | P7-02 | stable diff | SFX-005, SFX-023 |
| SFX-P8-01 | W4 | `EngineeringHandoffPort` + `DETERMINISTIC_SCAFFOLD` adapter | P7-02 | conformant skeleton | SFX-008, SFX-041 |
| SFX-P8-02 | W4 | Engineering job lifecycle (Assignment, ExecutionLink, LR checkpoint, DLQ) | P8-01, P5-05 | no duplicate job effects | SFX-008, SFX-032, SFX-043 |
| SFX-P8-03 | W4 | `AGENTIC_ENGINEERING` adapter: intent draft, human submit, SEF record tracking, bundle verification (HO-1..7); flag-gated | P8-02 + **GATE-SEF-CONSUME** | HO-1..7 green on SEF fixtures | SFX-008, SFX-041, SFX-042 |
| SFX-P9-01 | W5 | Test planner + runner adapter (EvalRunner, proof runner, conformance) | W4 | REF-1 plan runs L2 | SFX-009, SFX-010 |
| SFX-P9-02 | W5 | Generated-code no-self-escalation gates (AST; reuse `agent_lifecycle_bypass_ast.py`) | P8-01 | 100% patterns rejected | SFX-035, SFX-051 |
| SFX-P9-03 | W5 | SAST + dependency gates for generated packages and web (semgrep / ruff-S / pip-audit / npm audit per OD-SFX-14); dependency allowlist | P8-01 | seeded findings detected; clean REF passes | SFX-047, SFX-048 |
| SFX-P9-04 | W5 | Workspace + network qualification: scaffold writes confined; L2 egress deny; agentic path asserts SEF lease/egress evidence | P8-01/03 | all fail closed | SFX-031, SFX-049, SFX-050 |
| SFX-P9-05 | W5 | Adversarial suite (injection in discovery/uploads/RAG, tenant crossover, secret leakage, budget, retry) | P9-01 | all fail closed | SFX-027, SFX-028, SFX-029, SFX-030, SFX-031, SFX-032, SFX-034 |
| SFX-P10-01 | W5 | Studio API v1 (JWT bearer, explicit CORS, OpenAPI export) | W4 | PC-2/3 for API | SFX-001 |
| SFX-P10-02 | W5 | MCP surface, explicit allowlist, no-widening test | P10-01 | allowlist == SFX op set | SFX-051 |
| SFX-P10-03 | W5 | Parity suite PC-1..6 | P10-01/02, P5-07 | 100% PC tests | SFX-026, SFX-028, SFX-045 |
| SFX-P10-04 | W5 | Web foundation (Vite+React+TS, lint, typecheck, design system, generated client) + CI workflow | P10-01, OD-SFX-05 | green, path-filtered | SFX-001, SFX-025, SFX-048 |
| SFX-P10-05 | W5 | Screens Describe→Configure | P10-04 | flows on REF-1 | SFX-001, SFX-013, SFX-014, SFX-015, SFX-016, SFX-017, SFX-025 |
| SFX-P10-06 | W5 | Screens Approve→Improve + approval inbox + version history + e2e (Playwright) | P10-05 | full lifecycle walkable | SFX-001, SFX-018, SFX-019, SFX-020, SFX-021, SFX-022, SFX-023, SFX-025 |
| SFX-P10-07 | W5 | SPA hosting (dev proxy + build mount in Tier-3 host) | P10-04 | no `fastapi_core` change | SFX-001 |
| SFX-P10-08 | W5 | IDE toolkit v1: IDE front door over the CLI / MCP operations | P10-02, P4-B01 | IDE ≡ Studio artifacts | SFX-026 |
| SFX-P11-01 | W6 | Run reporter (evidence read port) | W5 | facts traceable to evidence | SFX-011, SFX-033 |
| SFX-P11-02 | W6 | ROI / value model (inputs declared, no fabricated baselines) | P11-01 | every number has a source ref | SFX-011 |
| SFX-P11-03 | W6 | Catalog sidecar + reuse/clone | W5 | no `ApplicationManifest` diff | SFX-012, SFX-044 |
| SFX-P11-04 | W6 | Admission dossier export (§14.3) | P9-*, P11-01 | dossier ≠ admission | SFX-035, SFX-052, SFX-054 |
| SFX-P12-01 | W7 | REF-1 end to end: deterministic baseline, then `AGENTIC_ENGINEERING` | W6 + GATE-SEF-CONSUME | §12 acceptance | SFX-010, SFX-036, SFX-042 |
| SFX-P12-02 | W7 | REF-2 end to end: deterministic baseline, then `AGENTIC_ENGINEERING` | W6 + GATE-SEF-CONSUME | §12 acceptance | SFX-010, SFX-037, SFX-042 |
| SFX-P12-03 | W7 | REF-3 end to end: deterministic baseline, then `AGENTIC_ENGINEERING` | W6 + GATE-SEF-CONSUME | §12 acceptance | SFX-010, SFX-038, SFX-042 |
| SFX-P12-04 | W7 | GEN set reveal, run, metrics G-1..5 (independent evaluator) | P12-01 | OD-SFX-07 targets | SFX-046 |
| SFX-P12-05 | W7 | Usability rounds 1–3 + refinement backlog burn-down | P10-06 | 0 critical defects | SFX-025 |
| SFX-P12-06 | W7 | Performance measurement §13 | P12-01..03 | recorded with artifacts | SFX-034, SFX-039 |
| SFX-P13-01 | W8 | Evidence publication + SHA ladder | W7 (wave graph, MP §11) | complete ladder | SFX-053 |
| SFX-P13-02 | W8 | ENT-AUDIT CHANGED-SINCE + "manifest unchanged" + no-new-authority checks | W7 (wave graph, MP §11) | 0 new violations | SFX-040, SFX-044 |
| SFX-P13-03 | W8 | IIAC independent **product** certification (by a party that did not implement) | W7 (wave graph, MP §11) | `SCENARIO-FACTORY-X — CLOSED — INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION) — PUBLISHED` | SFX-035, SFX-052 |
| SFX-P13-04 | W8 | Operator closure OD-SFX-11 + roadmap row update | P13-03 ([gap analysis](scenario_factory_x/SFX_GAP_ANALYSIS.md): OD-SFX-11 at W8 after P13-03) | signed | - |

## 5. R2 work breakdown (37 units)

R2 is a versioned extension of R1 (OD-SFX-R2-CANONICAL-ADOPTION; MP §18). Its units are a specification overlay on R1, mapped to R1 units for traceability; the mapping is not identity of nodes. Authoritative detail (scope, out of scope, tests, evidence): [R2 WBS and DAG](scenario_factory_x/r2/SFX_R2_WBS_DAG_AMENDMENT.md).

| Unit | Wave | Result | Depends on | Qualification gate (as written) | Acceptance | R1 mapping |
|---|---|---|---|---|---|---|
| R2-W3-01 | W3 | Measurable goals in CON-01/03 | GATE-SFX-ENTRY | GATE-SFX-ENTRY | round-trip green | SFX-P5-02 |
| R2-W3-02 | W3 | SourceIntakeManifest | R2-W3-01 | GATE-SFX-ENTRY | schema valid | SFX-P6 + P7-03 |
| R2-W3-03 | W3 | AutonomyEnvelope adapters | R2-W3-01 | GATE-SFX-ENTRY | fail-closed budgets | SFX-P5-03 |
| R2-W3-04 | W3 | Iteration/eval/compare views | R2-W3-01 | GATE-SFX-ENTRY | append-only | SFX-P5-05 |
| R2-W3-05 | W3 | Mission API op catalog | R2-W3-03 | GATE-SFX-ENTRY | digests stable | SFX-P5-07,P10-01 |
| R2-W4-01 | W4-CORE | Goal-first discovery | R2-W3-01 | GATE-SFX-ENTRY | blocking validation | SFX-P6-01/02 |
| R2-W4-02 | W4-CORE | Business oracles in test plan | R2-W4-01 | GATE-SFX-ENTRY | independent negatives | SFX-P9-01 |
| R2-W4-03 | W4-CORE | Goal-aware blueprint diff | R2-W3-01 | GATE-SFX-ENTRY | deterministic | SFX-P7-01..04 |
| R2-W4-04 | W4-CORE | Deterministic scaffold baseline | R2-W4-03 | GATE-SFX-ENTRY | ≠ POC label | SFX-P8-01 |
| R2-W4-05 | W4-CORE | Candidate planner projection | R2-W3-04 | GATE-SFX-ENTRY | no side effects | new |
| R2-W4-06 | W4-SEF | SEF handoff assisted mode | R2-W4-04, R2-W4-01, R2-W4-02, R2-W4-03 | GATE-SEF-CONSUME | HO-1..7 green | SFX-P8-03 |
| R2-W4-08 | W4-SEF | Handoff idempotency/DLQ | R2-W4-06 | GATE-SEF-CONSUME | no duplicate effects | SFX-P8-02 |
| R2-W4-07 | W4-DELEGATED | Delegated multi-submit | R2-W4-06, OD-SEF-R2 | GATE-SEF-CONSUME+OD | fail without OD | SFX-P8-03 ext |
| R2-W5-01 | W5 | Business outcome evaluator | R2-W4-02 | GATE-SFX-FULL | code≠business pass | SFX-P9-01 |
| R2-W5-02 | W5 | Champion comparison | R2-W5-01 | GATE-SFX-FULL | security non-regress | new |
| R2-W5-03 | W5 | Autonomous mission driver | R2-W3-03, R2-W4-07 | GATE-SFX-FULL | STOP rules | new |
| R2-W5-04 | W5 | Studio mission dashboard | R2-W3-05 | GATE-SFX-FULL | pause/stop | SFX-P10-06 |
| R2-W5-05 | W5 | Source/evidence trace UI | R2-W5-04 | GATE-SFX-FULL | provenance visible | SFX-P10-05 |
| R2-W5-06 | W5 | Mission security hardening | R2-W5-03 | GATE-SFX-FULL | fail closed | SFX-P9-05,P10-01 |
| R2-W5-07 | W5 | Mission op parity | R2-W5-04, R2-W3-05 | GATE-SFX-FULL | 100% mission ops | SFX-P10-03 |
| R2-W6-01 | W6 | Candidate comparison reports | R2-W5-02 | GATE-SFX-FULL | predeclared metrics | SFX-P11-01 |
| R2-W6-02 | W6 | ROI with sourced baselines | R2-W6-01 | GATE-SFX-FULL | every number sourced | SFX-P11-02 |
| R2-W6-03 | W6 | Portable POC package | R2-W5-01 | internal demo gate | independent replay | new |
| R2-W6-04 | W6 | Sandbox demo packaging | R2-W6-03 | internal demo gate | tenant-bound | new |
| R2-W6-05 | W6 | Commercial handoff report | R2-W6-01 | — | PROD separate | new |
| R2-W7-01 | W7 | REF-1 mission loop | R2-W5-01, R2-W4-06 | GATE-SFX-FULL | assisted or bounded per mode | SFX-P12-01 |
| R2-W7-02 | W7 | REF-2 loop | R2-W5-01, R2-W4-06 | GATE-SFX-FULL | OD-SFX-08 | SFX-P12-02 |
| R2-W7-03 | W7 | REF-3 loop | R2-W5-01, R2-W4-06 | GATE-SFX-FULL | OD-SFX-08 | SFX-P12-03 |
| R2-W7-04 | W7 | GEN sealed run | R2-W7-01 | GATE-SFX-FULL | seal verified | SFX-P12-04 |
| R2-W7-05 | W7 | UX rehearsal round | R2-W5-04 | GATE-SFX-FULL | no safety ambiguity | SFX-P12-05 |
| R2-W7-06 | W7 | Multi-backend portability | R2-W4-06 | GATE-SFX-FULL | honest non-equiv | new |
| R2-W7-07 | W7 | AUTO/cost benchmarking | R2-W7-01 | GATE-SFX-FULL | MS rules | SFX-P12-06 |
| R2-W8-01 | W8 | R1+R2 traceability replay | W7 | GATE-SFX-FULL | 0 unmapped critical | SFX-P13-02 |
| R2-W8-02 | W8 | SEF consume + grant evidence | R2-W4-07 | GATE-SEF-CONSUME | no HO bypass | SFX-P8-03 |
| R2-W8-03 | W8 | ECAP/IIAC rebind | R2-W8-01, R2-W8-02, C-ECAP-01-OPEN | GATE-SFX-FULL | OD-SFX-06+09 | SFX-P13-01 |
| R2-W8-04 | W8 | Product certification closure | R2-W8-01, R2-W8-02, R2-W8-03 | GATE-SFX-FULL | ≠ PROD-Q | SFX-P13-04 OD-SFX-11 |
| R2-W8-05 | W8 | Commercial pilot gate doc | R2-W6-05 | — | explicit limits | new |

## 6. Critical path to the first sandbox POC

Milestones are not equivalent:

| Milestone | Meaning |
|---|---|
| `DOCUMENTATION_HANDOFF_PREPARED` | Documents only; no runtime |
| `REF1_ASSISTED_SANDBOX_POC` | First technical proof, `ASSISTED`, human HO-2 submit |
| `REF1_BOUNDED_AUTONOMOUS_POC` | Repeatable mission loop; only after SEF owns and approves delegated submits |
| `SFX_PRODUCT_CERTIFIED` | Full W7/W8 evidence and independent qualification; still not production admission |

Path to `REF1_ASSISTED_SANDBOX_POC`:

```text
ARCH-FREEZE CLOSED
 -> GATE-SFX-ENTRY
 -> W3 Foundation (R2-W3-01..05 on SFX-P5)
 -> W4 CORE (R2-W4-01..05: goals, oracles, blueprint, scaffold baseline, candidate planner)
 -> [GATE-SEF-CONSUME] -> R2-W4-06 Assisted SEF Handoff (HO-2)
 -> R2-W5-01 Business Evaluation
 -> R2-W7-01 REF-1 replay
 -> REF1_ASSISTED_SANDBOX_POC
```

R2-W5-03 (autonomous driver) is **not** a dependency. A scaffold is not a POC; a code PASS is not a business PASS; a POC is not product certification; certification is not production admission.

### 6.1 REF-1: invoice against an existing purchase order

Verify incoming invoices against existing purchase orders, explain discrepancies, escalate uncertain cases, give a traceable business verdict. Synthetic or sanitized fixtures in LAB with explicit provenance. No purchase order creation, accounting posting, payment, ERP write, production credential or uncontrolled egress. A receipt fixture is optional (three-way match, SC-11); with it the receipt is required before the match is complete, without it the test plan records `TWO_WAY_ONLY`. MP §12 lists three-way match as a REF-1 requirement; until SC-11 (section 13) is resolved, MP §12 governs and the three-way match is required.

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

Verdict values: `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`. Authoritative input and verification definitions: [R2 REF/GEN plan](scenario_factory_x/r2/SFX_R2_REF_GEN_EVALUATION_PLAN.md).

**Definition of done:** all eight oracles reported with PASS/FAIL and source and evidence references; repeatable fixtures; code and business verdicts separate; the authorized human HO-2 submit logged; mission, goal, blueprint, code and run SHAs or digests pinned; a reviewable evidence bundle; independent LAB replay; label `NOT PRODUCTION`; no invented cost, accuracy, time or ROI figure.

**STOP conditions:** missing GATE-SFX-ENTRY or GATE-SEF-CONSUME; unknown acceptance truth; a real ERP effect; missing provenance; unauthorized automatic submit; budget or scope change; tenant isolation failure; GEN content exposure; any L3 or production claim.

### 6.2 REF-2, REF-3 and the R1 rules for every reference

REF-2 (API-to-API workflow with schema drift) and REF-3 (RAG decision support with human approval) are subject to OD-SFX-08. Every reference runs **both** engineering modes; only the agentic run counts toward GATE-SFX-FULL; every generated agent contract declares a non-production lifecycle; every reference stops at `ADMISSION_DOSSIER_READY`. Authoritative objectives, datasets, KPIs and acceptance: MP §12.

## 7. Target autonomy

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

Hard invariants: zero unauthorized tool actions, cross-tenant reads, leaked secrets, unapproved production effects, self-certifications or grant bypasses. Authoritative detail: MP §13, [R2 adversarial qualification](scenario_factory_x/r2/SFX_R2_SECURITY_ADVERSARIAL_QUALIFICATION.md) (T-R2-01..08).

### 8.2 Qualification

- Contract round-trip, canonical vectors, version parity; parity of Studio API, CLI, MCP and web at 100%.
- Idempotency, compare-and-swap, replay, cancellation, revocation, recovery.
- Independent business oracles and negative and adversarial inputs.
- REF-1, REF-2, REF-3 end to end (section 6).
- GEN set (generalization test of the factory; at least five independent problems from different domains, the seal records six; run together with REF-1..3), metrics G-1..G-5 with targets per OD-SFX-07:
  - authored independently of the factory implementer and architect; sealed by digest, with the hash only committed, before W3; revealed only at SFX-P12-04, where the digest is recomputed first (a mismatch invalidates the evaluation);
  - no tuning on GEN: before the reveal nobody in the SFX implementer, architect or orchestrator roles may read, request, summarise or derive its content, or design, tune or test the factory against it;
  - the factory contains no GEN-specific templates, prompts, fixtures, keyword lists or special cases, before or after the reveal; fixes made after the reveal are general;
  - any accidental exposure before SFX-P12-04 is recorded, and the Operator decides whether a new GEN set must be written by a new independent author;
  - after the reveal any change to the factory (code, templates, prompts, configuration or composition) requires re-running the **full GEN set plus REF-1..3** at the new SHA; partial re-runs are not valid evidence and superseded results are kept for audit;
  - REF and GEN results are reported separately, as are the two engineering modes;
  - the [seal](scenario_factory_x/SFX_GEN_SET_SEAL.md) proves integrity, **not confidentiality**; restricted custody is required before SFX-P12-04.
- Performance and efficiency M-1..M-9 and mission metrics AUTO-01..12, measured at a pinned SHA in a recorded environment with artifacts, baselines at P3 and P12; an unobserved value is `INSUFFICIENT_EVIDENCE` ([metrics](scenario_factory_x/design/SFX_METRICS.md), definitions PROPOSED).
- ACT-N11 / ECAP / IIAC re-bind after every post-freeze wave; independent product qualification by a party that did not implement.

### 8.3 Usability and future user experience

The eleven lifecycle steps (Describe, Discover, Understand, Design, Configure, Approve, Build, Test, Run, Present, Improve), the mission cockpit with pause and stop, and source and evidence trace remain required. Three think-aloud usability rounds tied to REF-1..3, with five participants each (business users and engineers; SFX-P12-05). Targets proposed under OD-SFX-07: business user, Describe to first sandbox result (REF-1) at most 45 minutes; engineer, first IDE prompt to validated blueprint at most 20 minutes; task success at least 80%; SUS at least 75; zero secret values exposed; zero critical usability defects open at P12 exit. The human pre-freeze pilot was removed from documentation closure only (OD-SFX-21); its fields stay `NOT_RUN`. Authoritative detail: MP §8, [UX design](scenario_factory_x/SFX_UX_DESIGN.md), [usability protocol](scenario_factory_x/SFX_USABILITY_PROTOCOL.md), [mission UX extension](scenario_factory_x/r2/SFX_R2_UX_MISSION_EXTENSION.md).

## 9. IDE toolkit

| Item | State and scope |
|---|---|
| SFX-P4-A (toolkit v0) | Published proposal-only (L1) rule, skills and persona briefs; the Operator walkthrough is open |
| SFX-P4-B01, B02 | Planned in MP §10 as changes to the shared environment generator and role registry; not started |
| Toolkit v1 (SFX-P10-08) | IDE front door calling the same CLI / MCP operations as Studio; parity required (REQ-SFX-026) |

**PROPOSED (PROP-SFX-IDE-01; needs separate Operator acceptance; changes nothing today):** deliver toolkit v1 as an isolated product component: the `sfx` CLI and the MCP surface, plus an extension that a user installs and invokes explicitly. Then SFX-P4-B01 and B02 are not needed by default, SFX-P10-08 depends on SFX-P10-02 only, and the product does not change the shared Execution Environment. REQ-SFX-026 (parity, offline CLI, live MCP) stays. This deviates from the OD-SFX-03 wording (`agent-env/` skills, rules and agents as the offline front door), touches the adapter arrangement of OD-SFX-16 answer (2), deviates from MP §10 and §15.1, and may need an amendment of ADR-SFX-004; until accepted, those sources govern.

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

1. Every applicable requirement in the [trace](SCENARIO_FACTORY_REQUIREMENT_TRACE.md) has its acceptance met with evidence at a pinned SHA.
2. GATE-SFX-FULL is green (section 3.2).
3. R2-W8-01 R1+R2 traceability replay is green (0 unmapped critical), and R2-W8-02 SEF consume and grant evidence shows no HO bypass.
4. ECAP is done per wave and IIAC is activated per stage (OD-SFX-09); the R2-W8-03 ECAP/IIAC re-bind (ACT-N11, OD-SFX-06 and OD-SFX-09) is recorded, which requires C-ECAP-01 to be resolved (section 3.4).
5. SFX-P13-01 evidence publication and complete SHA ladder, including the closure rungs (test execution, audit, certification, evidence publication, formal closure, final remote head; [SHA ladder](scenario_factory_x/SFX_SHA_LADDER.md)); SFX-P13-02 ENT-AUDIT CHANGED-SINCE at closure with no new violation, manifest unchanged, no new authority.
6. SFX-P13-03 independent product certification by a distinct session on exact-SHA audit manifests, covering the factory (doors, service, contracts, persistence, handoff, gates, parity, generalization), with the text `SCENARIO-FACTORY-X — CLOSED — INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION) — PUBLISHED`.
7. SFX-P13-04 Operator closure (OD-SFX-11) and roadmap row update (R2-W8-04 product certification closure).

Closure states no production admission and certifies no generated scenario for production (MP §14.1).

**Preserved findings:** `F-GOV-01` (publication before the final audit; Operator accepted with finding) and `G6_GOVERNANCE_VERDICT = NONCOMPLIANT` for that publication stay on record. Open LOW findings F-R1-01 and F-ATTR-01 stay open ([audit matrix](scenario_factory_x/r2/SFX_R2_INDEPENDENT_AUDIT_MATRIX.md)).

## 12. Disposition of master plan content

| Class of MP content | Where it lives in this set, or why it is not product content |
|---|---|
| Research, capability and gap inventory (§4-§6) | Evidence base; stays in MP and the dossier, linked from section 2 |
| Architecture, contracts, lifecycle, authority (§3, §7) | Sections 1 and 2; authoritative detail cited |
| UX and generalization (§8) | Sections 8.2, 8.3 |
| Requirements (§9), R2 rows | [Requirement trace](SCENARIO_FACTORY_REQUIREMENT_TRACE.md) |
| WBS, gates, DAG (§10, §11, §18) | Sections 3-6; status in the [progress register](SCENARIO_FACTORY_PROGRESS_REGISTER.md) |
| References, metrics, security, admission (§12-§14) | Sections 6, 8, 1.3 |
| Open decisions and conflicts (§16) | [Decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md), section 3.3 |
| Ticket names per wave, per-unit writer and test-run rules, role names and separation-of-duties procedure (§10) | Procedural. Owned by the shared Execution Environment (Layer A). The product requirement that qualification is independent of implementation stays (sections 1.3, 8.2) |
| Worktrees, branch and push procedure, safe publication (§15.3; **REQ-SFX-053**) | Procedural, kept traceable: REQ-SFX-053 remains in the trace. Layer A source of current practice: [`intergrax-core.md`](../../../../agent-env/rules/intergrax-core.md) (branch safety, autonomy) and [`igx-worktree`](../../../../agent-env/skills/igx-worktree/SKILL.md). Coverage per MP §15.3 check: section 12.1 |
| Pre-freeze publication classification (§15.1, §15.2) | Historical record of W0-W2 |
| Revision history, plan verification, plan frontmatter (§17, tail) | Historical |

No session organization, delegation, model choice, context management, ticket sequence, push or merge procedure, escalation mechanism or tool-specific instruction is a requirement of this roadmap.

### 12.1 REQ-SFX-053 coverage in Layer A

Comparison of the MP §15.3 checks with the Layer A text at the base of this set. It records coverage; it adds no procedure.

| MP §15.3 check | Layer A coverage |
|---|---|
| Isolated worktree outside the repository; main checkout not written | Covered (`intergrax-core.md`, `igx-worktree`) |
| Remove only one's own worktree | Covered (`igx-worktree`) |
| No overwrite of an existing remote branch | Partly: force push is reserved to a human; no prior remote-branch check is stated |
| Upstream stays on the integration branch (explicit refspec, no upstream change, verified afterwards) | Not found |
| Ticket gate is not skipped | Covered for implementers (`agent-env/agents/igx-implementer.md`) |
| Pull request head equals the reviewed commit and required checks are finished before merge | Covered by the guarded merge (`agent-env/skills/igx-autonomy/SKILL.md`) |
| The Operator merges | Differs: Layer A allows a guarded agent merge for eligible paths; protected paths stay with a human |

## 13. Known source contradictions

Reported, not resolved here. Until an owner resolves them the master plan governs.

| ID | Contradiction |
|---|---|
| SC-01 | The capability plan's "Current state" says W0 in progress and ADRs not published; `SFX_INDEX.md` and the files show W0-W2 published and six ADRs present. MP frontmatter todos and its final status line are stale in the same way |
| SC-02 | OD-SFX-R2-CANONICAL-ADOPTION is signed and MP §18 is adopted, while the R2 requirement file is `PROPOSED_NOT_MERGED`, R2 document headers say PROPOSED, and MP §9 says R2 rows are proposed until the signature |
| SC-03 | The R2 registry lists GATE-SFX-ENTRY, an entry gate, in its certification gate column for W3 and W4 CORE |
| SC-04 | The R2 DAG draws delegated autonomy to W5 as optional, but R2-W5-06 depends on R2-W5-03 (then R2-W4-07, OD-SEF-R2) and R2-W8-02 depends on R2-W4-07, so product certification transitively needs OD-SEF-R2 |
| SC-05 | The R2 POC path (R2-W4-06, R2-W5-01, R2-W7-01, no W6) differs from R1, where SFX-P12-01 depends on all of W6 and SFX-P9-01 (mapped by R2-W5-01) on all of W4 |
| SC-06 | Read literally, R1 wave dependencies make SFX-P4-B01/B02 predecessors of all of W4 (through "W3"), and GATE-SEF-CONSUME a predecessor of all of W5 (through "W4", which contains SFX-P8-03), although SFX states that the scaffold mode does not need SEF |
| SC-07 | OD-SEF-04 means "engineering FSM binding to tickets" in the SEF plan and MP §3.3, but "delegated submit semantics (proposed)" in the R2 decision register; MP §18.6 writes "OD-SEF-R2 / OD-SEF-04" |
| SC-08 | OD-ECAP-16 is cited by SFX documents; no decision record for it was found in the repository |
| SC-09 | R2 maps the W3 unit R2-W3-05 to both SFX-P5-07 and the W5 unit SFX-P10-01. The unit graphs are acyclic separately and together, but treating the mapping as identity of nodes gives a cycle (SFX-P10-01 needs all of W4, which needs W3). The mapping is therefore traceability only |
| SC-10 | `T-IGX-079-F` records the SFX owner acceptance of `GATE-INTELLIGENCE-CONSUME` for SFX-P5+, and the INTELLIGENCE-X roadmap places its effect in the unexecuted IX-R02 adoption, while the SFX capability pair still says PROPOSED / DEFERRED_PENDING_AUTHORITY and the SFX master plan lists only GATE-SFX-ENTRY |
| SC-11 | MP §12 lists three-way match as a REF-1 requirement; the [R2 REF/GEN plan](scenario_factory_x/r2/SFX_R2_REF_GEN_EVALUATION_PLAN.md) makes it optional, with `TWO_WAY_ONLY` recorded when there is no receipt fixture |

The first assisted POC needs GATE-SEF-CONSUME, which includes SEF GATE-SEF-FULL and SEF scoped B6: this is the largest external dependency on the path.
