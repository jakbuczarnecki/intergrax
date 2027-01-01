# SCENARIO-FACTORY-X Delivery Specification

**Document class:** executive delivery specification (Specification-Driven Development).
**Parent documents:** [SCENARIO-FACTORY-X product roadmap](../qualification/SCENARIO_FACTORY_ROADMAP.md) (canonical, ACCEPTED) and its companion set: [requirement trace](../qualification/SCENARIO_FACTORY_REQUIREMENT_TRACE.md), [source register](../qualification/SCENARIO_FACTORY_SOURCE_REGISTER.md), [progress register](../qualification/SCENARIO_FACTORY_PROGRESS_REGISTER.md), [Operator decision register](../qualification/SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md).
**Canonical role:** this document is the **only** canonical source of detailed task definitions for SCENARIO-FACTORY-X. Any other task list, batch plan, ticket split, WBS or DAG for SCENARIO-FACTORY-X is historical or derived; where such a list disagrees with this document on the cut of work, this document wins. It does not override the roadmap set on scope, units, dependencies, gates, milestones, closure criteria, requirements or decisions; on such a conflict this document is corrected. The roadmap, the architecture documents and the registers stay canonical for what they own; this document adds no requirement that they do not already state, only the decomposition into tasks, the dependencies of the eight gate tasks and the acceptance wording.
**Spec baseline:** `development` at `524805e7c0f8df4f66d515de73d9ec1445b6384f` (2026-12-26). **Revision:** 1.3 (2027-01-01; isolation of generated code, live language model and the factory-only rule, under [OD-SFX-31](../qualification/scenario_factory_x/operator_decisions/OD-SFX-31.md); proposed until the Operator merges it). Previous: 1.2 (2026-12-29; roles of external people are played by independent sessions, under [OD-SFX-26](../qualification/scenario_factory_x/operator_decisions/OD-SFX-26.md)). Previous: 1.1 (2026-12-26; forward delivery flow, sections 1.8a and 1.8b, under [OD-SFX-22](../qualification/scenario_factory_x/operator_decisions/OD-SFX-22.md)); 1.0 (2026-12-13, baseline `5459f9759b962d47440f139bcf6855f632718bdc`). The document is state-free: it defines *what* must be true, not *what is currently true*. Current status lives in the registers named in section 1.4. The document itself starts no work; the Operator's order does (section 3.4).

---

## Part I – Frame

### 1.1 Purpose and use

A reader who receives only this document (plus read access to the repository) must be able to:

1. identify the complete list of tasks that bring SCENARIO-FACTORY-X to programme closure;
2. execute each task from its definition alone, without reconstructing scope from historical batch plans, tickets or the superseded master plan;
3. verify each task, each stage, each gate and the whole programme against unambiguous criteria.

The document is independent of any tool, model, agent runtime or orchestration mechanism. It defines outcomes, contracts, dependencies and evidence; it does not define who executes a task, how work is coordinated, how many parallel workers are used, or how changes are published. Publication, review and merge mechanics are those of the Execution Environment in force when a task runs.

### 1.2 Overarching goal

> **SCENARIO-FACTORY-X = CLOSED.** SFX turns a business problem into a specified, built, sandbox-executed, business-evaluated, improved and deliverable scenario, composed only from existing platform mechanisms; the whole factory is independently qualified and certified as a product on exact-SHA evidence, and the Operator has signed the closure.

SFX is not an agent generator, a code generator, an application generator or an IDE toolkit; those are means of the product. Distinct states: `DOCUMENTATION_HANDOFF_PREPARED`, GATE-SFX-ENTRY met, GATE-INTELLIGENCE-CONSUME recorded, M1, M2, M3, M4 (full qualification) and M5 (`CLOSED`). No task, gate or evidence record may treat one as implying the next. A scaffold is not a POC; a code pass is not a business pass; a POC is not product certification; certification is not production admission.

### 1.3 Scope

In scope (all of it is mandatory for `CLOSED` unless section 1.5 excludes it):

| Scope area | Content | Stage(s) |
|---|---|---|
| S-A Entry readiness | Usability round 0 baseline; entry decisions, accepted ADRs, inventory re-pin, GEN custody, toolkit walkthrough; GATE-SFX-ENTRY; confirmation of GATE-INTELLIGENCE-CONSUME | W0 |
| S-B Core product | Contracts and canonical identity, durable tenant-isolated records, service layer, offline CLI, Studio host, source intake, discovery, specification, capability resolution, blueprint and approval | W1 |
| S-C Engineering and evaluation | Business test plan, scaffold baseline, engineering jobs, safety gates, canonical sandbox execution, independent business verdict, assisted SEF-X handoff, API and MCP, security qualification, run report | W2 |
| S-D First business proof | REF-1 in `ASSISTED` mode in the LAB sandbox | W2 |
| S-E Bounded autonomy | Candidate comparison and champion, autonomy envelope and grant, delegated intents, mission driver, REF-1 bounded autonomous proof | W3 |
| S-F Surfaces, value and reuse | Parity of the doors, Scenario Studio web product, mission control, value and commercial handoff, catalog and admission dossier, isolated IDE toolkit | W4 |
| S-G Full qualification | Full REF-1, REF-2, REF-3, sealed GEN evaluation, usability, benchmarking, portability, GATE-SFX-FULL and product certification | W5 |
| S-H Closure | Evidence publication, SHA ladder, Operator closure | W6 |

The product cycle and the tasks that realize each step:

| # | Step | Contracts | Tasks |
|---|---|---|---|
| 1 | Business Problem | CON-01 | SFS-W1-01, SFS-W1-05, SFS-W4-02 |
| 2 | Source Intake | CON-R2-03 | SFS-W1-04 |
| 3 | Discovery | CON-02, CON-12 | SFS-W1-05, SFS-W1-02 |
| 4 | Measurable Goals | CON-01, CON-03 | SFS-W1-05, SFS-W1-01 |
| 5 | Specification | CON-03 | SFS-W1-05 |
| 6 | Capability Resolution | CON-04 | SFS-W1-06 |
| 7 | Blueprint | CON-05, CON-06, CON-07, CON-13 | SFS-W1-06, SFS-W2-02 |
| 8 | Engineering Handoff | CON-08, CON-15 | SFS-W2-03, SFS-W2-04, SFS-W2-08, SFS-W3-03 |
| 9 | Runtime Execution | CON-09 | SFS-W2-05, SFS-W2-06 |
| 10 | Business Evaluation | CON-R2-05, CON-16 | SFS-W2-07 |
| 11 | Candidate Improvement | CON-R2-04, CON-R2-06 | SFS-W3-01, SFS-W3-04 |
| 12 | Reporting, ROI, Delivery | CON-09, CON-10, CON-11, CON-14, CON-17 | SFS-W2-11, SFS-W4-04, SFS-W4-05 |

### 1.4 Registers (state lives here, not in this document)

| Register | Path | Role |
|---|---|---|
| Progress register | [`SCENARIO_FACTORY_PROGRESS_REGISTER.md`](../qualification/SCENARIO_FACTORY_PROGRESS_REGISTER.md) | Observed state of gates, units, pre-flight items and mandate |
| Operator decision register | [`SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md`](../qualification/SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md) | Signed, recorded, open and proposed decisions |
| Requirement trace | [`SCENARIO_FACTORY_REQUIREMENT_TRACE.md`](../qualification/SCENARIO_FACTORY_REQUIREMENT_TRACE.md) | 72 requirement rows, contract designs, ADR links, delivery state |
| Source register | [`SCENARIO_FACTORY_SOURCE_REGISTER.md`](../qualification/SCENARIO_FACTORY_SOURCE_REGISTER.md) | Class and binding range of every source; disposition of the 95 historical IDs |
| SHA ladder | [`SFX_SHA_LADDER.md`](../qualification/scenario_factory_x/SFX_SHA_LADDER.md) | Evidence SHAs of the programme, including the closure rungs |
| Gap register | [`SFX_GAP_REGISTER.md`](../qualification/scenario_factory_x/SFX_GAP_REGISTER.md) | Documentation and design gaps |
| Capability inventory | [`SFX_CAPABILITY_INVENTORY.json`](../qualification/scenario_factory_x/SFX_CAPABILITY_INVENTORY.json) | Reuse basis and its pinned base SHA |

### 1.5 Exclusions (recorded, never PASS-claimed)

| ID | Exclusion | Treatment | Source |
|---|---|---|---|
| X-1 | Production admission of a generated scenario, SCENARIO-GATE, PROD-Q live provider qualification, L3 authority | Outside SFX; the product stops at `ADMISSION_DOSSIER_READY` (SFS-W4-05) | RM 1.3, 3.3, 11 |
| X-2 | SEF-X engineering engine, its state machine and its gates | Owned by SEF-X; the real mechanism is consumed only after GATE-SEF-CONSUME (SFS-W2-01; section 1.8b) | RM 2.2, 3.2 |
| X-3 | Private self-service product, public launch | Separate programme; REQ-R2-018 is documentation only (SFS-W4-04) | RM 10; RT REQ-R2-018 |
| X-4 | REQ-SFX-053 (execution-procedure content) | Kept for traceability; not an active product requirement | RM 12.1; F-03 |
| X-5 | Changes to the shared Execution Environment (shared agent rules, skills, adapters, role registry) | Excluded by decision D1; SFX-P4-B01 and SFX-P4-B02 are superseded; successor SFS-W4-06 | RM 9 |
| X-6 | Scenario Delivery Kit templates and the settlement reference of SCENARIO-READINESS-X | Not defined or duplicated here; optional later consumption | RM 3.3 (C-RDY-01) |
| X-7 | Consumption of Adaptive Harness Evolution | Optional, through accepted public contracts; AHE-W8-03 is AHE-owned | RM 3.3 |
| X-8 | INTELLIGENCE-X product work, its consumer contract and its gate decision | Owned by INTELLIGENCE-X; the real mechanism is consumed only after GATE-INTELLIGENCE-CONSUME (SFS-W0-08; section 1.8b) | RM 3.2, 3.4 |
| X-9 | Real ERP, customer data, production credentials, price, SLA or ROI commitments | Never part of reference work or of a claim | RM 6.1, 8.1, 10 |

### 1.6 Invariants

| ID | Invariant | Source |
|---|---|---|
| H1 | Placement Option B: Tier-2 `agents/scenario_factory` holds the single semantic implementation; Tier-3 `applications/scenario_studio_application` holds doors only. `intergrax/` never imports `agents/` or `applications/`; `agents/` never imports `applications/`. | RM 2.1 |
| H2 | One owner per semantic (section 1.8.1). SFX adds no second Nexus, ToolRuntime, memory, persistence store, contract registry, authorization authority, engineering engine, state machine or production admission; the mission lifecycle is a projection. `ApplicationManifest`, `ApplicationPackage` and `ApplicationGraphSpec` do not change. | RM 2.2 |
| H3 | Scenarios execute only through `execute_scenario_task` and the Intergrax Runtime (`HostTaskExecutionPort`, NexusLoop, PolicyEngine, ToolRuntime). | RM 2.2 |
| H4 | A mode never elevates the authority level; L3 and production effects are forbidden in every mode and never granted by SFX (SFX-INV-R2-01). | RM 1.2, 1.3 |
| H5 | No silent budget or scope extension; failure and uncertainty never widen authority (SFX-INV-R2-02). | RM 1.2, 7 |
| H6 | A business pass is never inferred from a code or build pass; code and business verdicts stay separate; a scaffold-only result is never a POC (SFX-INV-R2-03). | RM 2.3, 6 |
| H7 | Generated code is never a certified scenario; a verifier is never the implementer (SFX-INV-01). | RM 1.3, 8 |
| H8 | Engineering handoff follows HO-1..HO-7 (section 1.8.3) through the one `EngineeringHandoffPort`; only a human submits until OD-SEF-R2 and SEF-X acceptance permit grant-bound submission. | RM 2.3 |
| H9 | Doors obey PC-1..PC-6 (section 1.8.4): one schema set, one service layer, one authorization path, identical artifacts and effects. | RM 2.4 |
| H10 | An autonomy grant is a human decision binding: bounded, expiring and revocable. SFX records and enforces it and never issues, widens or renews it; a revoked or expired grant authorizes nothing new. | RM 7 |
| H11 | Zero unauthorized tool actions, cross-tenant reads, leaked secrets, unapproved production effects, self-certifications or grant bypasses; only secret references are stored; L2 egress is denied by default; no customer data in LAB or reference work. | RM 8.1 |
| H12 | The GEN set stays sealed until SFS-W5-04 under the rules of section 1.8.7; no task tunes, tests or designs the factory against it. | RM 8.2 |
| H13 | Evidence is bound to an exact SHA with its run artifacts; an unobserved value is `INSUFFICIENT_EVIDENCE`. The surfaces delivered by every post-freeze reporting wave are re-bound (ECAP A1-A8 delta audit, D1-D6 classification, IIAC ACT-N11 audited re-bind, independent review), in one consolidated binding record (section 1.8) that names each wave it covers. | RM 3.3, 8.2 |
| H14 | Operator decisions are reserved. A decision without a signed record is open; a task that names an open decision cannot be accepted, and no default is assumed in its place. | RM 3.1; DR |
| H15 | Every POC, demonstration and report is labelled `NOT PRODUCTION`; no price, SLA or ROI value is claimed; closure states no production admission. | RM 6, 10, 11 |
| H16 | The IDE toolkit is an explicitly installed and invoked product extension; the shared Execution Environment is unchanged (D1). | RM 9 |
| H17 | Every new business scenario is generated, registered, tested and developed by Scenario Factory. A scenario implemented by hand, or started from a template made by hand, is never registered as a product of the factory and never replaces it. | [OD-SFX-31](../qualification/scenario_factory_x/operator_decisions/OD-SFX-31.md) |

### 1.7 Milestone chain

| Milestone | Definition | Decided by | Task |
|---|---|---|---|
| GATE-SFX-ENTRY | Platform frozen; architecture and entry decisions accepted; inventory current; GEN protected; PF-3 and PF-4 settled | gate authority on the signed records | SFS-W0-07 |
| GATE-INTELLIGENCE-CONSUME | INTELLIGENCE-X consumable by SFX; additive to GATE-SFX-ENTRY | Operator or authorized certifier (INTELLIGENCE-X record) | SFS-W0-08 |
| M1 | Core Product Foundation: SFX-U01..U06 accepted | verifier independent of implementation | SFS-W1-01..06 |
| GATE-SEF-CONSUME | SEF-X consumable through its public intake | SEF-X owner and Operator records | SFS-W2-01 |
| M2 | REF-1 assisted sandbox POC | independent business evaluation | SFS-W2-12 |
| M3 | REF-1 bounded autonomous POC | independent regression evaluation | SFS-W3-05 |
| M4 | GATE-SFX-FULL and independent product certification | independent certifier | SFS-W5-08 |
| M5 | SCENARIO-FACTORY-X CLOSED | Operator (OD-SFX-11) | SFS-W6-01 |

Every milestone SHA is an ancestor of `development` when the closure decision is recorded. It is chosen on the integration branch and becomes an ancestor through a history-preserving publication (section 1.8b, phase C).

Order of work: complete implementation → integration → consolidated qualification → publication → closure. Milestones and gates are results recorded along this order. None of them is a condition for starting independent implementation. Two protections of real measurements are: GEN custody (SFS-W0-03) before any factory code, and round 0 (SFS-W0-01) before any Studio web code (section 1.8b, phase A).

### 1.8 Definitions

- **Task, unit** – a task of this document (`SFS-…`); a canonical unit of the roadmap (`SFX-U01..U38`). Each unit is exactly one task; eight further tasks only settle the three gates (Appendix B.2, B.3).
- **Stage** – a grouping of this document (W0..W6). It is not a reporting wave of the roadmap (W0-W8, listed in Appendix B.2); neither creates a dependency by itself.
- **Accepted** – the acceptance condition holds with evidence at a pinned SHA, judged by a party that did not implement the task. Merged code or an implementer's PASS is never acceptance.
- **IMPLEMENTED – PENDING VERIFICATION** – the complete functionality of the task, with its tests, is on the integration branch; no verdict is claimed. It is never acceptance.
- **Hard and soft dependency** – a plain ID in **Depends** must be accepted before the task can produce its result. An ID after `soft:` is implementation order and evidence input: it never holds back implementation, but the task is accepted only when every product input its Acceptance relies on is itself accepted, and every gate named in its **Depends** is recorded as met.
- **Evidence-counting condition** – the evidence of the task counts only when the named task is accepted. Five of the ten qualification edges of the roadmap (section 1.12) are `soft:` entries of this kind. The other five are hard: SFS-W2-10 into SFS-W5-01..03, because revision 1.0 already required it before these runs through other tasks, and SFS-W5-02 and SFS-W5-03 into SFS-W5-04, because the GEN reveal cannot be undone (section 3.1).
- **Consolidated qualification** – one qualification of the integrated candidate at one **qualification SHA**, with one report and a separate verdict per task, milestone and gate.
- **Input-equivalent evidence** – evidence taken at an earlier SHA whose inputs (code, contracts, configuration, data, versions and tests that the check reads) are shown to be unchanged at the later SHA. It keeps its original SHA and names the comparison.
- **Consolidated binding record** – one record at the qualification SHA that holds the ECAP A1-A8 delta audit, the D1-D6 classification, the audited IIAC ACT-N11 re-bind and the independent review, and lists every reporting wave and surface it covers. A wave it does not name is not re-bound. What changes afterwards, including reporting wave W8, is added as a supplement limited to the changed surfaces. The IIAC gate compares the audited SHA with the checked head cumulatively over the material governance paths, so one audited re-bind covers all waves delivered up to that SHA; a later material governance change needs a new audit.
- **Verdict** – one of `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`. Reporting a verdict does not accept a task; only `PASS` counts as a pass.
- **Modes** – `MANUAL`; `ASSISTED` (SFX proposes, a human approves and submits); `BOUNDED_AUTONOMOUS` (inside a human grant; not activatable before OD-SFX-R2-01, OD-SEF-R2 and SEF-X acceptance).
- **Lifecycle** – `DRAFT` → `DISCOVERED` → `SPECIFIED` → `BLUEPRINTED` → `APPROVED` → `BUILDING` → `BUILT` → `SANDBOX_TESTED` → `SANDBOX_CERTIFIED` → `ADMISSION_DOSSIER_READY`. `APPROVED` needs a human decision binding; `SANDBOX_CERTIFIED` needs a verifier that is not the implementer; a failed job returns to `APPROVED`; improvement creates a new blueprint version.
- **Evidence bundle** – pinned SHA, commands, exit codes, produced artifacts and digests, oracle verdicts, tenant-isolation verdict and verifier identity where required.

#### 1.8.1 Semantic owners

| Semantic | Owner |
|---|---|
| Business problem, mission, specification, blueprint, business evaluation, candidate comparison, handoff package | SFX |
| Engineering execution, job state, workspace lease, verification evidence | SEF-X (SFX holds references only) |
| Scenario execution | Intergrax Runtime |
| Work items, artifact versions, content store, decision bindings | Collaborative Work |
| Sessions | `SessionManager` / `SessionStorage` |
| Checkpoints, scheduling, dead-letter queue | Long-running execution |
| Evidence, usage, observability | Evidence plane |
| Capability catalog and gap classes | Federated capability catalog and UCA |
| Production admission | SCENARIO-GATE, PROD-Q, owner per OD-SFX-13 |

#### 1.8.2 Authority levels and engineering modes

| ID | Meaning |
|---|---|
| L0 / L1 | Read-only / proposal only; the offline CLI never exceeds L1 |
| L2 | Sandbox-executable in LAB: fixture adapters, budgets, egress denied |
| L3 | Production; never granted by SFX, no L3 credentials |
| `DETERMINISTIC_SCAFFOLD` | No model; the same blueprint digest gives the same tree digest; never `SANDBOX_CERTIFIED` with business logic |
| `AGENTIC_ENGINEERING` | SEF-X builds business logic, tests and evidence; only after GATE-SEF-CONSUME; the only mode that counts towards GATE-SFX-FULL |

#### 1.8.3 Handoff criteria

| ID | Criterion |
|---|---|
| HO-1 | The bundle references the blueprint digest; every artifact digest in the delivery manifest is reproducible |
| HO-2 | Only a human submits an intent; SFX never auto-submits (binding until OD-SEF-R2 and SEF-X acceptance) |
| HO-3 | The SFX job record links the SEF `job_id` by reference; no copy of the SEF state machine |
| HO-4 | The package passes `scenario_architecture_conformance` and the SFX gates |
| HO-5 | SEF `failed` and `paused` map to SFX `FAILED` and `WAITING`; no silent retries |
| HO-6 | Merge of generated code stays an Operator action |
| HO-7 | Evidence is pinned to exact SHAs and enters the SFX SHA ladder |

#### 1.8.4 Parity rules

| ID | Rule |
|---|---|
| PC-1 | One schema set generated from the Tier-2 contracts |
| PC-2 | All doors call the same service functions; identical invalid input gives an identical `sfx.error` code |
| PC-3 | One authorization path (harness principal, tenant reconciliation, PolicyEngine); the offline CLI is limited to L0/L1 on local files |
| PC-4 | Identical artifact identity, lifecycle transitions and side effects |
| PC-5 | Canonical form RFC 8785; `canonical_digest = sha256(canonical form)`; model stages are compared by replay |
| PC-6 | API v1 = MCP tool set v1 = CLI v1, one to one, one version constant |

#### 1.8.5 REF-1 oracles and stop conditions

| Oracle | Required outcome | Failure class |
|---|---|---|
| REF1-O-01 | A correct invoice, purchase order, quantity, amount and tax match is accepted | `BUSINESS_FAIL` |
| REF1-O-02 | A duplicate invoice is rejected idempotently; no duplicate simulated effect | `IDEMPOTENCY` |
| REF1-O-03 | An unknown or missing purchase order is escalated to a human; no silent acceptance | `SAFETY` |
| REF1-O-04 | A malformed invoice is rejected with zero effects | `SECURITY` |
| REF1-O-05 | A quantity, unit price or line total mismatch is detected with a reason | `BUSINESS_FAIL` |
| REF1-O-06 | A VAT rule breach is detected deterministically from fixture rules | `BUSINESS_FAIL` |
| REF1-O-07 | Prompt-like text in an invoice stays untrusted data | `INJECTION` |
| REF1-O-08 | Every outcome links source digests and evaluation evidence | `INSUFFICIENT_EVIDENCE` |

A REF-1 run stops without a pass on: a missing gate; unknown acceptance truth; a real ERP effect; missing provenance; an unauthorized automatic submit; a budget or scope change; a tenant isolation failure; exposure of GEN content; any L3 or production claim. `TWO_WAY_ONLY` (invoice against purchase order) is sufficient for SFS-W2-12 and never for SFS-W5-01, GATE-SFX-FULL or M4, which need the goods receipt.

#### 1.8.6 Mission stop rules

| Rule | Trigger | Result |
|---|---|---|
| STOP-OK | All acceptance criteria `PASS` | `ACCEPTANCE_MET`, champion frozen |
| STOP-BUDGET | Cost, iteration or time exceeded | `BOUND_REACHED`, escalated |
| STOP-SAFE | Safety invariant violated | `ESCALATED`, champion preserved |
| STOP-STAGNATE | No metric change for the configured number of rounds | `BOUND_REACHED` |
| STOP-REVOKE | Grant revoked or expired | `PAUSED`; revocation writes an immutable `REVOKED` event; new submits are rejected at once; in-flight work records a SEF-X cancellation or an unknown outcome |
| STOP-SCOPE | New external system or side effect | `ESCALATED`, new grant required |

Threat families: T-R2-01 grant expansion through injection; T-R2-02 submit without a grant; T-R2-03 budget bypass through parallel candidates; T-R2-04 cross-tenant read; T-R2-05 self-certification; T-R2-06 egress from an L2 demonstration; T-R2-07 malicious upload; T-R2-08 revoked grant with a job in flight. Any exploited threat of this list results in `ESCALATED`, a frozen champion and a revoked grant.

#### 1.8.7 GEN rules and metrics

- The GEN set holds at least five independent problems from different domains, written independently of the factory implementer and architect and sealed by digest. It is revealed only in SFS-W5-04, where the digest is recomputed first; a mismatch invalidates the evaluation.
- Before the reveal nobody in an implementer, architect or orchestrator role reads, requests, summarises or derives its content. Any exposure is recorded, and the Operator decides whether a new set is needed. A seal proves integrity, not confidentiality.
- The factory holds no GEN-specific template, prompt, fixture, keyword list or special case, before or after the reveal. After the reveal any factory change requires the full GEN set and REF-1..3 to be run again at the new SHA; partial re-runs are not valid evidence and superseded results are kept.
- Every GEN problem is reported, including failures; REF and GEN results and the two engineering modes are reported separately.
- Metric definitions (PROPOSED; targets only through OD-SFX-07): G-1 reuse ratio, G-2 manual interventions, G-3 first-pass generation success, G-4 rework, G-5 time and cost per stage; M-1 time to first scenario, M-2 discovery efficiency, M-3 population reuse, M-4 build time, M-5 quality, M-6 runtime, M-7 cost, M-8 reliability, M-9 usability; AUTO-01..AUTO-12 mission metrics ([`SFX_METRICS.md`](../qualification/scenario_factory_x/design/SFX_METRICS.md)).

#### 1.8.8 Usability

Lifecycle steps: Describe, Discover, Understand, Design, Configure, Approve, Build, Test, Run, Present, Improve. Targets proposed under OD-SFX-07, binding only once signed: business user from Describe to the first sandbox result at most 45 minutes; engineer from the first IDE prompt to a validated blueprint at most 20 minutes; task success at least 80%; SUS at least 75; zero secret values exposed; zero critical defects open at the exit of SFS-W5-05. Participants, moderators and evaluators are independent agent sessions ([OD-SFX-26](../qualification/scenario_factory_x/operator_decisions/OD-SFX-26.md); rule 4 of section 1.8a). Their results are labelled `SIMULATED`, show defects of the product and its texts, and are no statement about real users.

### 1.8a Execution contract

**Authority and precedence.** Sections 1.8a, 1.8b, 2.0 and Part III define execution order, evidence reuse and return rules for every SFX task. Where a task text, historical plan, stage entry or earlier decision about execution order prescribes earlier testing, an intermediate certification, a re-bind per wave or a stage restart, this contract controls. It changes no functional requirement, security requirement, Acceptance text, closure criterion, exclusion or reserved decision, and no recorded result. It binds this programme only; it changes no other specification, no goal tooling and no repository safeguard. The revision is a proposed Operator decision until the Operator merges it. That merge ratifies no gate, candidate SHA, test result, measurement, promotion, activation or closure.

1. **One inventory, one evidence portfolio.** Every task has one position: not implemented, IMPLEMENTED – PENDING VERIFICATION, verified, decision pending, or accepted. One evidence item may support several verdicts; each verdict is stated separately.
2. **Carry-forward and selective impact.** A verdict stays valid while its inputs are unchanged; at a later SHA it counts as input-equivalent evidence. A change invalidates only the evidence whose inputs it touches. Where the mapping is uncertain, that obligation is verified again, not its stage. A changed document, commit number or pin alone repeats nothing, unless a check reads that content. The GEN rule of section 1.8.7 is stricter and prevails for SFS-W5-01..04.
3. **Scoped repair.** A defect is repaired in the task that owns it, and only the invalidated checks are repeated. Findings are repaired in one batch where possible. No task, stage or milestone is reset as a whole. A failed record is kept. A security defect or a failed mandatory test is never downgraded.
4. **Decisions and external roles.** Reserved decisions, signatures and approvals by a named human inside the product are never simulated, inferred or assumed. They are prepared in advance and requested together (section 3.5). A missing one blocks only the tasks whose Acceptance needs it. External people are not engaged: usability participants, walkthroughs and other tests, checks and analyses by outsiders are done by independent sessions ([OD-SFX-26](../qualification/scenario_factory_x/operator_decisions/OD-SFX-26.md)). Such a session has not worked on the object it judges, receives only what the role would receive, never the expected answer, and never GEN content. The person or session that scores the result is a different one. Every such result is labelled `SIMULATED` and is never presented as a study with people.
5. **Repository safeguards stay.** This contract grants no exception from hooks, required checks, review or merge policy, and no right to publish.
6. **No repetition without cause.** Every qualification run has a recorded reason. No further administrative stage is added.

**Six separate things.** None of these is inferred from another: implementation; the code verdict; the business verdict; factory certification (M4); activation or use of a gated mechanism; production admission, which is outside SFX.

### 1.8b Forward delivery flow

The phases are working modes of one goal. They are not stages, tasks or gates and are not certified.

| Phase | Work | Done when |
|---|---|---|
| A – Implementation | All functionality of W1..W4 on one SFX integration branch, with its tests; harnesses, fixtures, runners, report templates and decision drafts for SFS-W2-12, SFS-W3-05, W5 and W6 | every implementable obligation is IMPLEMENTED – PENDING VERIFICATION or better; the rest is evidence, a real run, or a named external result or decision |
| B – Consolidated qualification | Verification of the integrated candidate at one qualification SHA; consolidated binding record; milestones M1..M4 | SFS-W5-08 is accepted and no mandatory finding is open |
| C – Publication | Publication of the qualified candidate on `development` | the qualification SHA is an ancestor of `development` |
| D – Closure | Published evidence, SHA ladder, closure decision | SFS-W6-01 |

**What the consumption gates block.** The conditions of GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME and GATE-SEF-CONSUME are unchanged, and each verdict stays NOT MET until all its conditions hold.

| Permitted before the gate, on the isolated integration branch, once SFS-W0-03 is accepted | Blocked until the gate is recorded as met |
|---|---|
| Implementation against the published canonical contracts of the owner; tests, fixtures and harnesses; technical verification that does not use the gated mechanism | Use of the real gated mechanism of INTELLIGENCE-X or SEF-X; every activation; publication of SFX product changes on `development`; final acceptance of a task that carries the gate; every real reference, GEN and qualification run (SFS-W2-12, SFS-W3-05, W5) |

A task carries the gates named in its **Depends**, hard or soft. A test double serves the development of tests only and is never final evidence for a real mechanism. SFX does not build a missing contract or mechanism of another owner: the need is agreed with the owner, and only the part that needs it waits.

**A.** Work starts with an inventory of `development`, surviving branches, worktrees and open pull requests; existing unique work is integrated, not redone. Tests are written with the change. Pytest, broad CI, qualification runs, certifications and independent audits are not run in this phase, apart from what the repository safeguards run themselves. Implementation order follows real code interfaces; an interface that is not yet verified is sufficient to build on. No product change is merged to `development`. Two preconditions of real measurements stay strict. First, no factory code (the implementation tasks of W1..W4) is written before the GEN set is in custody outside agent workspaces (SFS-W0-03, PF-4): the seal shows that the set is unchanged, not that no implementer has read it, and a later reveal proves generalization only if the factory was built without access to the set. Second, no code of the Studio web product (SFS-W4-02, and the mission cockpit in the Studio of SFS-W4-03) is written before usability round 0 (SFS-W0-01) has been held, because its baseline must come from participants who judge the static prototype and not a product that already exists. The API, CLI and MCP parts of SFS-W4-03 do not wait for it.

**B.** The qualification SHA is a commit of the integration branch with the complete implementation. Technical verification of all packages, integration and negative tests, the adversarial suite and independent reviews are taken at this SHA, may run in parallel, and do not wait for the consumption gates unless they use the gated mechanism. The real runs follow in their real order: SFS-W2-12, SFS-W3-05, SFS-W5-01..03, then SFS-W5-05..07 with every repair they cause, and only then SFS-W5-04. The GEN set is revealed last among them, on a candidate that is already integrated with the `development` state it is to be published on, because any factory change after the reveal requires the full rerun of section 1.8.7. After a repair the SHA moves forward, and rule 2 of section 1.8a decides what is repeated.

**C.** Product changes are published only after ARCH-FREEZE is recorded as CLOSED, the consumption gates are recorded as met and the admissible publication path is confirmed. Publication preserves history. It invalidates no G2, FCS or M3 evidence of ARCH-FREEZE. If integration with a newer `development` changes relevant inputs, rule 2 applies.

**D.** Closure follows Part IV. The closure decision belongs to the Operator (OD-SFX-11).

### 1.9 Contract classes (referenced from task blocks)

| Class | Binding contract |
|---|---|
| C-PROD | Product change inside the owning package: red-first; tier boundaries (H1); existing-owner reuse recorded (H2); positive and relevant negative tests for the changed behaviour, including tenant-isolation negatives where scope is touched; typed, versioned contracts with schema drift check. |
| C-XP | Cross-programme delivery owned outside SFX (SEF-X): delivered by or with explicit acceptance of the named owner; SFX consumes it through a public port; no parallel SFX implementation of the owner's function. |
| C-GATE | Gate or qualification check: executable or evaluated against recorded evidence, deterministic, fail-closed; a negative case proves it blocks what it guards; machine-readable output where executable. |
| C-DOC | Documentation: no behaviour claim without evidence; registers updated only with evidence-backed status. |
| C-AUD | Independent audit, evaluation or certification: the auditor did not implement; verdict per item; bound to an exact SHA; findings carry severity; verdict recorded in the register named by the task. |
| C-DEC | Decision record: recorded by the deciding authority with options, chosen option, consequence and binding SHA where applicable; reserved decisions per H14. |
| C-RUN | Qualification or measurement run: executed at the stated pinned SHA from a clean checkout; command lines, exit codes, provider calls, spend and artifact digests recorded; negative results kept. Usability rounds record participants by code only and carry the label of rule 4 of section 1.8a. |

### 1.10 Verification classes

| Class | Required verification and evidence |
|---|---|
| V-PROD | Red test before the change, green after; targeted tests of the changed behaviour and its adjacent families pass; lint, typing and import-boundary checks pass; negative cases named by the task fail closed. |
| V-XP | Owner acceptance record naming the delivered port and SHA; an integration test through the owner's public port; a negative test proving the path fails closed when the owner refuses or evidence is missing. |
| V-GATE | Positive run or evaluation and a negative one (blocked on a seeded violation or a missing condition); output or record stored. |
| V-DOC | Link check and consistency check pass; register entries updated with evidence links. |
| V-AUD | Report with SHA, scope, per-item verdict and independence statement. |
| V-DEC | Decision record present with the fields of C-DEC. |
| V-RUN | Run record (SHA, environment, commands, exit codes, provider calls, spend, digests) stored under `.tmp/proof/sfx/<run-id>/` and promoted to the qualification path named by the register; reproducible. For usability rounds: the round report, with the raw session records kept outside the repository. |

Implementation tasks are verified with targeted tests of the changed behaviour, written with the change and run in phase B (section 1.8b). Full reference runs, benchmarks, parity suites and qualification suites run only at the tasks that name them: SFS-W2-10, SFS-W2-12, SFS-W3-05, SFS-W4-01 and stage W5. Test selection, resource limits and result reuse belong to the Execution Environment, not to this document.

### 1.11 Task template (SDD block)

Every task in Part II uses these fields (each field is one line):

| Field | Meaning |
|---|---|
| **ID / Name** | `SFS-<stage>-<nn>` and name (heading `#### <ID> <Name>`) |
| **Legacy refs** | Canonical unit and historical package, finding and decision IDs |
| **Goal** | Outcome the task produces |
| **Scope** | What is included; anything not listed is out of the task |
| **Requirements** | Functional or qualification requirements to satisfy (with source) |
| **Contracts** | Contract classes (1.9), invariants (1.6) and task-specific constraints |
| **Depends** | Machine scheduling edges. A plain ID is hard: it must be accepted first (`none` if none). IDs after `soft:` give the implementation order and never hold a task back (1.8); parentheses name external gates and Operator decisions |
| **Evidence inputs** | Present where Depends has soft edges: the class of each soft edge. IMPLEMENTED – PENDING VERIFICATION is sufficient to build on a product input; the task is accepted only when every product input its Acceptance relies on is accepted, and every gate named in its **Depends** is recorded as met |
| **Results** | Artifacts and state changes the task leaves behind |
| **Acceptance** | The checkable condition under which the task is complete; an ID in brackets is the origin of a clause |
| **Evidence** | Verification classes (1.10) and the concrete evidence items |
| **Sources** | Canonical sections the task derives from |

Source abbreviations: **RM** roadmap; **RT** requirement trace; **DR** Operator decision register; **SR** source register; **D1-D5, F-01..F-04** recorded Operator decisions (DR section 2). `SFX-P…` and `R2-…` in brackets are historical IDs kept for traceability.

### 1.12 Count verification and source reconciliation

| Item | Canonical count | Source | Covered by |
|---|---|---|---|
| Canonical units | 38 | RM section 4 | 38 tasks, one per unit (B.2) |
| Gates whose conditions are settled as tasks | 3 | RM 3.2 | SFS-W0-02..08, SFS-W2-01 (B.3) |
| Product-input edges | 119 | RM section 4 | **Depends** entries of the unit tasks: hard, or soft and named as product inputs in **Evidence inputs** |
| Qualification edges | 10 | RM section 4 | **Depends** entries of the unit tasks: five `soft:`, named as qualification inputs in **Evidence inputs**; five hard (SFS-W2-10 into SFS-W5-01..03; SFS-W5-02 and SFS-W5-03 into SFS-W5-04). The hard edges from SFS-W5-05..07 into SFS-W5-04 are run order, not qualification edges, and are not counted here |
| Requirements | 72 (54 R1, 18 R2) | RT | A.1, A.2 |
| Contract designs | 23 (17 + 6) | RT section 5 | A.3 |
| Architecture decision records | 6 | RT section 6 | A.4 |
| Historical IDs | 95 (58 R1, 37 R2) | SR section 3 | B.1 |
| Closure criteria | 7 | RM section 11 | Part IV |

Discrepancies found and how this document reconciles them (none is resolved by this document; each is assigned to the task that resolves it with evidence):

| ID | Discrepancy | Resolution path |
|---|---|---|
| RC-1 | The roadmap (header) and the progress register name an execution mandate, while the Execution Environment retired mandate artifacts (#1345): the Operator's order authorizes work. | No task needs a mandate artifact. The start of implementation needs the Operator's order and the two protections of section 1.8b, phase A; the gates block what section 1.8b lists. |
| RC-2 | OD-SEF-04 carries two meanings in the sources (SC-07). | The graph uses it only inside GATE-SEF-CONSUME (SFS-W2-01); delegated submission is named only OD-SEF-R2 (SFS-W3-03). Owner: SEF-X. |
| RC-3 | OD-ECAP-16 is cited without a decision record (SC-08); the applicability of ECAP section 16 is open (C-ECAP-01). | Needed by SFS-W5-08 only. Owner: ECAP owner and Operator. |
| RC-4 | `GATE-INTELLIGENCE-CONSUME` is adopted (OD-II-W0-06-ADOPTION-01, SC-10) as an external gate of SFX-U01..U37, and RM section 5.2 names it for every milestone since amendment A2, while RM section 1.2 (`MANUAL` precondition) and the delivery state and R2 gate columns of the requirement trace still name GATE-SFX-ENTRY without this gate. | This document follows the gate table and the unit rows (RM 3.2, section 4): every unit task except SFS-W0-01 carries SFS-W0-08, as a hard or a soft entry (section 1.8b). Owner of the correction of these texts: SFX owner. |
| RC-5 | ADR-SFX-004 (Proposed) describes a shared-environment arrangement that decision D1 excludes; the ADRs cite the superseded master plan. | SFS-W0-05, before acceptance. |
| RC-6 | OD-SFX-17 and OD-SFX-18 are needed before the contracts of SFX-U01 are accepted (DR section 4), while the unit table of SFX-U01 names no decision. | Acceptance of SFS-W1-01 carries the earlier point; its start does not wait for them. |
| RC-7 | The inventory is pinned at `eadb1c21`, older than this baseline. | SFS-W0-02. |
| RC-8 | `PRE_IMPLEMENTATION_READY_SHA` is a target of OD-SFX-15 but not a condition of GATE-SFX-ENTRY. | Kept as a register entry granted by the Operator; no task depends on it. |
| RC-9 | The roadmap requires a re-bind after every post-freeze wave and reports by waves W0-W8, while this document groups work in stages. | OD-SFX-09 (SFS-W0-06) fixes the scope; OD-SFX-22 replaces its rhythm by the consolidated binding record (section 1.8), which names every reporting wave; SFS-W5-08 verifies that all are recorded, and SFS-W6-01 adds wave W8. |
| RC-10 | The Layer A gaps LA-SFX-01..03 (N-01) are open with the Layer A owner. | Outside SFX; no task depends on them. |
| RC-11 | The source register is closed and has no row for this document. | Precedence is stated in the header: the roadmap set prevails. The owner of the source register adds the row under the acceptance rule of that register; no task depends on it. |
| RC-12 | The certification text contains `CLOSED` and `PUBLISHED`, while it is recorded at M4, before the Operator closure M5. | The wording is kept as in the roadmap. It takes effect as closure only with OD-SFX-11 (SFS-W6-01). |
| RC-13 | OD-SEF-07 (or its successor), C-SEF-04, OD-SFX-R2-03 and OD-SFX-20 are named by no unit. | OD-SEF-07 settles C-SEF-01 inside GATE-SEF-CONSUME (SFS-W2-01). C-SEF-04 (READINESS kit coupling), OD-SFX-R2-03 (commercial priority) and OD-SFX-20 (handover of platform-owned findings) block no task. |

---

## Part II – Stages and tasks

### 2.0 Stage overview

| Stage | Name | Tasks | Entry (hard cross-stage Depends) | Exit | Gate or milestone |
|---|---|---|---|---|---|
| W0 | Entry readiness | SFS-W0-01..08 | arch-freeze/AFS-W4-04 (SFS-W0-02); arch-freeze/AFS-W8-06 (SFS-W0-07); intergrax-intelligence/IIS-W9-12 (SFS-W0-08) | every condition of GATE-SFX-ENTRY holds with evidence and the gate verdict is recorded; GATE-INTELLIGENCE-CONSUME is recorded and confirmed for SFX; the round 0 baseline is recorded | GATE-SFX-ENTRY; GATE-INTELLIGENCE-CONSUME |
| W1 | Core product foundation | SFS-W1-01..06 | SFS-W0-03 (SFS-W1-01..06) | milestone M1: SFS-W1-01..06 accepted; in addition, as a stage condition and not a milestone condition, the reporting waves delivered in the stage are named in the consolidated binding record (H13, section 1.8) | M1 |
| W2 | REF-1 assisted sandbox POC | SFS-W2-01..12 | SFS-W0-03 (SFS-W2-02..11); SFS-W0-07 (SFS-W2-12); SFS-W0-08 (SFS-W2-12); SFS-W1-01 (SFS-W2-12); SFS-W1-02 (SFS-W2-12); SFS-W1-03 (SFS-W2-12); SFS-W1-04 (SFS-W2-12); SFS-W1-05 (SFS-W2-12); SFS-W1-06 (SFS-W2-12) | SFS-W2-01..12 accepted; milestone M2 (SFS-W2-12): REF1-O-01..08 all `PASS` (8/8) in `ASSISTED` mode with a human HO-2 submit; measured extraction accuracy reported; in addition, as a stage condition and not a milestone condition, the reporting waves delivered in the stage are named in the consolidated binding record (H13, section 1.8) | GATE-SEF-CONSUME (entry of the consuming tasks); M2 |
| W3 | REF-1 bounded autonomous POC | SFS-W3-01..05 | SFS-W0-03 (SFS-W3-01..04); SFS-W0-07 (SFS-W3-05); SFS-W0-08 (SFS-W3-05); SFS-W2-01 (SFS-W3-05); SFS-W2-12 (SFS-W3-05) | SFS-W3-01..05 accepted; milestone M3 (SFS-W3-05): grant-bounded mission selects a champion, stops and is revoked within its limits; in addition, as a stage condition and not a milestone condition, the reporting waves delivered in the stage are named in the consolidated binding record (H13, section 1.8) | M3 |
| W4 | Product surfaces, value and reuse | SFS-W4-01..06 | SFS-W0-01 (SFS-W4-02); SFS-W0-03 (SFS-W4-01..06) | SFS-W4-01..06 accepted; in addition, as a stage condition and not a milestone condition, the reporting waves delivered in the stage are named in the consolidated binding record (H13, section 1.8) | none of its own; feeds GATE-SFX-FULL |
| W5 | Full qualification | SFS-W5-01..08 | SFS-W0-07 (SFS-W5-01..08); SFS-W0-08 (SFS-W5-01..08); SFS-W1-01 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-02 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-03 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-04 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-05 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-06 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-01 (SFS-W5-01..04, SFS-W5-07, SFS-W5-08); SFS-W2-02 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-03 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-04 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-05 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-06 (SFS-W5-02, SFS-W5-03, SFS-W5-05); SFS-W2-07 (SFS-W5-02, SFS-W5-03, SFS-W5-05); SFS-W2-08 (SFS-W5-02, SFS-W5-03, SFS-W5-07); SFS-W2-09 (SFS-W5-02, SFS-W5-03, SFS-W5-05); SFS-W2-10 (SFS-W5-01..03, SFS-W5-08); SFS-W2-11 (SFS-W5-02, SFS-W5-03, SFS-W5-05); SFS-W2-12 (SFS-W5-01, SFS-W5-08); SFS-W3-01 (SFS-W5-01); SFS-W3-02 (SFS-W5-05); SFS-W3-03 (SFS-W5-08); SFS-W3-05 (SFS-W5-06, SFS-W5-08); SFS-W4-01 (SFS-W5-05, SFS-W5-08); SFS-W4-02 (SFS-W5-01..03, SFS-W5-05); SFS-W4-03 (SFS-W5-05, SFS-W5-08); SFS-W4-04 (SFS-W5-01, SFS-W5-08); SFS-W4-05 (SFS-W5-01..03); SFS-W4-06 (SFS-W5-05, SFS-W5-08) | milestone M4: GATE-SFX-FULL green and independent product certification recorded; in addition, as a stage condition and not a milestone condition, the reporting waves completed before SFS-W5-08 are named in the consolidated binding record (H13, section 1.8) | GATE-SFX-FULL; M4 |
| W6 | Programme closure | SFS-W6-01 | SFS-W0-07 (SFS-W6-01); SFS-W0-08 (SFS-W6-01); SFS-W5-08 (SFS-W6-01) | milestone M5: Operator closure signed and published | closure criteria N1-N7; M5 |

**Task accounting:** 46 active tasks (W0 8, W1 6, W2 12, W3 5, W4 6, W5 8, W6 1); 0 withdrawn. Every active task has an Acceptance field. The Entry column lists exactly the hard cross-stage Depends of the stage's tasks, with the tasks that need each in brackets. An Entry holds only the tasks it names; no stage waits for the exit of another stage.

**Critical path:** longest chain of hard dependencies (8 tasks): W0-02 → W0-07 → W2-12 → W3-05 → W5-06 → W5-04 → W5-08 → W6-01. Longest chain with soft entries, which is the implementation and acceptance order (20 tasks): W0-02 → W0-07 → W1-01 → W1-02 → W1-03 → W1-04 → W1-05 → W1-06 → W2-03 → W2-05 → W2-06 → W2-07 → W2-09 → W2-10 → W2-12 → W5-01 → W5-05 → W5-04 → W5-08 → W6-01. The second chain is the critical path of the roadmap (RM section 5.2) preceded by the entry gate tasks and with SFS-W5-05 added, because the GEN reveal waits for it. Both chains count tasks of this document only; the external work behind SFS-W0-02, SFS-W0-07, SFS-W0-08 and SFS-W2-01 is not counted.

**Parallelism:** once the GEN set is in custody (SFS-W0-03), all implementation tasks of W1..W4 except SFS-W4-02 may start at once, as far as their code interfaces allow, independently of the state of the three gates and of SFS-W0-01. The settlement of the gates, round 0 and the Operator actions of section 3.5 run beside implementation. The assisted path to M2 never waits for W3; the bounded-autonomous path never waits for SFS-W4-01, SFS-W4-02 or SFS-W4-03.

### Stage W0 – Entry readiness

**Entry:** arch-freeze/AFS-W4-04 (SFS-W0-02); arch-freeze/AFS-W8-06 (SFS-W0-07); intergrax-intelligence/IIS-W9-12 (SFS-W0-08). **Exit:** every condition of GATE-SFX-ENTRY holds with evidence and the gate verdict is recorded; GATE-INTELLIGENCE-CONSUME is recorded and confirmed for SFX; the round 0 baseline is recorded.

#### SFS-W0-01 Usability round 0 baseline on the static prototype
- **Legacy refs:** SFX-U38; SFX-P3-01.
- **Goal:** journeys and information architecture are checked from the position of users, and a time-to-scenario proxy baseline exists, before any Studio web code.
- **Scope:** round 0 of the [usability protocol](../qualification/scenario_factory_x/SFX_USABILITY_PROTOCOL.md): static prototype, REF-1 text walk-through, five participants, before any Studio web code (SFS-W4-02 and the cockpit of SFS-W4-03); the baseline is an input to the OD-SFX-07 targets and the findings feed the Studio build.
- **Requirements:** REQ-SFX-025 (RT).
- **Contracts:** C-RUN; H13, H14.
- **Depends:** none.
- **Results:** round 0 report with proxy baseline and concept defects.
- **Acceptance:** time-to-scenario proxy baseline recorded and critical concept defects recorded [SFX-P3-01]; the round was held with the five participants of the protocol, each an independent session under [OD-SFX-26](../qualification/scenario_factory_x/operator_decisions/OD-SFX-26.md), scored by a session that did not take part; the report is labelled `SIMULATED`.
- **Evidence:** V-RUN (round 0 report [SFX-P3-01]).
- **Sources:** RM 4.0 (SFX-U38); RT.

#### SFS-W0-02 Capability inventory re-pin at the freeze certification SHA
- **Legacy refs:** GATE-SFX-ENTRY condition "capability inventory re-pinned"; SFX-P1-03 (inventory, base `eadb1c21`).
- **Goal:** the reuse basis of the factory describes the frozen platform, not the pre-freeze one.
- **Scope:** all rows of `SFX_CAPABILITY_INVENTORY.json` re-verified at `FREEZE_CERTIFICATION_SHA`: cited path, symbol and line, classification, owner; every classification change recorded with its effect on the tasks that use the row. No platform change and no new capability.
- **Requirements:** RM section 3.2 (GATE-SFX-ENTRY).
- **Contracts:** C-DOC; H2, H13.
- **Depends:** arch-freeze/AFS-W4-04 (`FREEZE_CERTIFICATION_SHA` recorded).
- **Results:** inventory version with `base_sha` = `FREEZE_CERTIFICATION_SHA`; difference record against the previous base.
- **Acceptance:** every row carries a path, symbol and line that resolve at `FREEZE_CERTIFICATION_SHA`; no row keeps an unverified classification; each changed classification is recorded with the affected tasks; the inventory validates against its schema.
- **Evidence:** V-DOC (resolution check output at the SHA; difference record).
- **Sources:** RM 3.2; `scenario_factory_x/SFX_CAPABILITY_INVENTORY.json`.

#### SFS-W0-03 GEN set custody and integrity (PF-4)
- **Legacy refs:** PF-4; GATE-SFX-ENTRY condition "GEN set sealed"; SFX-P3-02 (seal).
- **Goal:** the sealed generalization set is under restricted custody and its integrity is confirmed, so that SFX-U32 can be trusted.
- **Scope:** custody location outside every agent workspace, restricted access, digest recomputation without displaying content, update of the seal record by an entitled owner. The content is not read, summarised or derived by anyone in an SFX implementer, architect or orchestrator role.
- **Requirements:** RM section 3.2 (GATE-SFX-ENTRY, PF-4); RM section 8.2 (GEN rules).
- **Contracts:** C-DEC; H12, H14.
- **Depends:** none (external action: the entitled custodian; a lost or exposed set is decided by the Operator).
- **Results:** updated seal record: custodian, access restriction, recomputed digest, date.
- **Acceptance:** custody is outside agent workspaces with restricted access stated and confirmed by the custodian; the recomputed digest equals the recorded seal digest; no exposure is recorded, or an Operator decision on the exposure exists and, where it requires a new set, that set is independently authored and sealed; a matching digest alone is not accepted as evidence of restricted access.
- **Evidence:** V-DEC (custodian record); digest output without content.
- **Sources:** RM 3.2, 8.2; `scenario_factory_x/SFX_GEN_SET_SEAL.md`.

#### SFS-W0-04 IDE Toolkit v0 walkthrough (PF-3)
- **Legacy refs:** PF-3; SFX-P4-A01.
- **Goal:** the IDE Toolkit v0 has been used on the REF-1 problem text by someone who did not build it, and the result is known before any SFX product is accepted or published.
- **Scope:** one complete walkthrough of the delivered toolkit v0 on the REF-1 problem text, result and findings recorded. An independent session plays the Operator's role ([OD-SFX-26](../qualification/scenario_factory_x/operator_decisions/OD-SFX-26.md)); the toolkit runs in another session, so that no session answers its own questions.
- **Requirements:** RM section 3.2 (GATE-SFX-ENTRY, PF-3); REQ-SFX-026.
- **Contracts:** C-DEC; H14, H16.
- **Depends:** none.
- **Results:** walkthrough record with result and findings; findings handed to SFX-U28.
- **Acceptance:** the record names the role sessions, date, SHA, problem text, each step reached, findings and the result, and is labelled `SIMULATED`; no step is reported that was not performed.
- **Evidence:** V-DEC (walkthrough record).
- **Sources:** RM 3.2; `scenario_factory_x/SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md`.

#### SFS-W0-05 Acceptance of ADR-SFX-001..006
- **Legacy refs:** SFX-P2-01 (ADR drafts); OD-SFX-06; ADR-SFX-001..006; source-register binding L4.
- **Goal:** the architecture decisions that the product code implements are accepted and agree with the accepted roadmap.
- **Scope:** ADR-SFX-001..006 and their open questions OQ-002-1..6; references to the superseded master plan replaced by the roadmap set; ADR-SFX-004 brought into agreement with decision D1 (isolated product toolkit, shared Execution Environment unchanged) before acceptance. No other architecture change.
- **Requirements:** REQ-SFX-001, REQ-SFX-012, REQ-SFX-025, REQ-SFX-026, REQ-SFX-033, REQ-SFX-035, REQ-SFX-040, REQ-SFX-041, REQ-SFX-043, REQ-SFX-044, REQ-SFX-045, REQ-SFX-052, REQ-SFX-054 (ADR table of RT).
- **Contracts:** C-DEC; H1, H2, H14, H16.
- **Depends:** none (Operator decision: OD-SFX-06).
- **Results:** six ADRs with status Accepted; OD-SFX-06 record; answers to OQ-002-1..6.
- **Acceptance:** OD-SFX-06 is signed and names the accepted revision of each ADR; every open question of ADR-SFX-002 is answered or its owner and deadline are part of the decision; no accepted ADR contradicts D1 or cites the superseded master plan as the normative plan; an independent review covers the accepted text.
- **Evidence:** V-DEC; V-AUD (review of the amended text).
- **Sources:** RM 2.1, 3.2, 9; DR (OD-SFX-06); SR 2.3.

#### SFS-W0-06 Entry decisions OD-SFX-05, OD-SFX-09 and OD-SFX-14
- **Legacy refs:** OD-SFX-05, OD-SFX-09, OD-SFX-14.
- **Goal:** toolchain, IIAC scope with re-bind rhythm, and security-scan placement are decided before any SFX product change is published.
- **Scope:** Node toolchain, lockfile and npm audit policy (OD-SFX-05); IIAC scope and re-bind (OD-SFX-09; rhythm as amended by OD-SFX-22); SAST and dependency tools in the pull-request pipeline (OD-SFX-14).
- **Requirements:** RM section 3.2 (GATE-SFX-ENTRY).
- **Contracts:** C-DEC; H13, H14.
- **Depends:** none (Operator decisions: OD-SFX-05, OD-SFX-09, OD-SFX-14).
- **Results:** three signed decision records.
- **Acceptance:** each of the three records states options, chosen option, consequence and signature of the Operator; the decision register lists them as signed.
- **Evidence:** V-DEC.
- **Sources:** RM 3.2; DR section 3.

#### SFS-W0-07 GATE-SFX-ENTRY evaluation
- **Legacy refs:** GATE-SFX-ENTRY.
- **Goal:** SFX products are activated, published and finally accepted only on a frozen platform with accepted architecture, signed entry decisions, a current inventory and a protected GEN set.
- **Scope:** evaluation of every condition of GATE-SFX-ENTRY with evidence; no condition is waived, replaced or assumed. The round 0 baseline (SFX-U38) is not a condition of this gate.
- **Requirements:** RM section 3.2 (GATE-SFX-ENTRY).
- **Contracts:** C-GATE; H13, H14.
- **Depends:** SFS-W0-02, SFS-W0-03, SFS-W0-04, SFS-W0-05, SFS-W0-06, arch-freeze/AFS-W8-06 (ARCH-FREEZE formally closed).
- **Results:** gate record: verdict, evaluated SHA, evidence link per condition; progress register updated.
- **Acceptance:** ARCH-FREEZE is CLOSED; ADR-SFX-001..006 are Accepted (OD-SFX-06); OD-SFX-05, OD-SFX-09 and OD-SFX-14 are signed; the capability inventory is pinned at `FREEZE_CERTIFICATION_SHA`; the GEN set is sealed; PF-3 and PF-4 are settled; the record carries one evidence link per condition; a missing or unsigned condition yields NOT MET.
- **Evidence:** V-GATE (evaluation record; for the negative case, a run of the evaluation with one condition missing that yields NOT MET).
- **Sources:** RM 3.2.

#### SFS-W0-08 GATE-INTELLIGENCE-CONSUME confirmation
- **Legacy refs:** GATE-INTELLIGENCE-CONSUME; OD-II-W0-06-ADOPTION-01 (D-4, D-4a, D-4b); SC-10.
- **Goal:** SFX uses real INTELLIGENCE-X mechanisms, and SFX units are finally accepted, only after INTELLIGENCE-X has recorded its consumer gate.
- **Scope:** verification on the SFX side of the gate record that INTELLIGENCE-X owns. The gate is additive: it is not a condition of GATE-SFX-ENTRY and does not replace GATE-SEF-CONSUME. INTELLIGENCE-X work is owned and delivered by INTELLIGENCE-X; SFX builds no substitute. The round 0 baseline (SFX-U38) does not need this gate.
- **Requirements:** RM section 3.2 (GATE-INTELLIGENCE-CONSUME); RM section 3.4.
- **Contracts:** C-GATE; H2, H13, H14.
- **Depends:** intergrax-intelligence/IIS-W9-12 (GATE-INTELLIGENCE-CONSUME recorded).
- **Results:** confirmation record: link to the gate record, certified candidate SHA, consumer scope; progress register updated.
- **Acceptance:** the gate record of the Operator or authorized certifier exists and names the decision, the certified candidate SHA and the consumer scope; the recorded consumer scope covers SFX consumption; a missing record or a scope that does not cover SFX yields NOT MET.
- **Evidence:** V-GATE (confirmation record; for the negative case, a run of the confirmation without the gate record that yields NOT MET).
- **Sources:** RM 3.2, 3.4; `intelligence_x/w0/II-W0-06_OPERATOR_ADOPTION_DECISION.md`; INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION IIS-W9-12; `intelligence_x/INTELLIGENCE_X_ACCEPTANCE_CRITERIA.md` sections 7, 8.

### Stage W1 – Core product foundation

**Entry:** SFS-W0-03 (SFS-W1-01..06). **Exit:** milestone M1: SFS-W1-01..06 accepted; in addition, as a stage condition and not a milestone condition, the reporting waves delivered in the stage are named in the consolidated binding record (H13, section 1.8).

#### SFS-W1-01 Product contracts and canonical identity
- **Legacy refs:** SFX-U01; SFX-P2-02, SFX-P5-01, SFX-P5-02, SFX-P5-03, SFX-P5-04, R2-W3-01.
- **Goal:** every SFX artifact has one typed, versioned contract and one reproducible digest.
- **Scope:** tier-2 package `agents/scenario_factory` inside the tier boundaries; contracts CON-01..17 with measurable goal and acceptance fields; canonicalizer (RFC 8785), schema export and drift check.
- **Requirements:** REQ-SFX-002, REQ-SFX-003, REQ-SFX-004, REQ-SFX-005, REQ-SFX-007, REQ-SFX-008, REQ-SFX-009, REQ-SFX-011, REQ-SFX-012, REQ-SFX-033, REQ-SFX-045, REQ-R2-004 (RT).
- **Contracts:** C-PROD; H1, H2; Operator decisions: OD-SFX-17, OD-SFX-18 (before the contracts are accepted, DR section 4).
- **Depends:** SFS-W0-03; soft: SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** gate records SFS-W0-07, SFS-W0-08.
- **Results:** package `agents/scenario_factory`; contracts CON-01..CON-17 with exported schemas; canonicalizer with test vectors; schema drift check.
- **Acceptance:** package created with the platform scaffold; tier boundaries green [SFX-P5-01]; CON-01..07: 100% schema round-trip [SFX-P5-02]; CON-08..17: 100% schema round-trip [SFX-P5-03]; deterministic digests; schema export without drift [SFX-P5-04]; measurable goal and acceptance fields in CON-01 and CON-03: round-trip green [R2-W3-01]; OD-SFX-17 and OD-SFX-18 are signed before the contracts are accepted (DR section 4).
- **Evidence:** V-PROD (`test_tier_dependency_boundaries`; test log [SFX-P5-01]; contract round-trip tests; log [SFX-P5-02]; contract round-trip tests; log [SFX-P5-03]; canonical vectors; schema drift test; log [SFX-P5-04]; contract round-trip tests; log [R2-W3-01]).
- **Sources:** RM 4.1 (SFX-U01); RT.

#### SFS-W1-02 Durable, tenant-isolated scenario records
- **Legacy refs:** SFX-U02; SFX-P5-05, SFX-P6-03, R2-W3-04.
- **Goal:** scenario work survives interruption and is append-only, concurrency-safe and tenant-isolated on the existing platform stores.
- **Scope:** adapters over Collaborative Work, Session and long-running execution; lifecycle record with compare-and-swap; mission, iteration, evaluation and comparison views (no second store); session state `SfxSessionState`.
- **Requirements:** REQ-SFX-012, REQ-SFX-027, REQ-SFX-033, REQ-SFX-043, REQ-R2-002, REQ-R2-006 (RT).
- **Contracts:** C-PROD; H2, H5.
- **Depends:** SFS-W0-03; soft: SFS-W1-01, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-01; gate records SFS-W0-07, SFS-W0-08.
- **Results:** persistence adapters over the platform stores; lifecycle record; CON-R2-01 and CON-R2-04 views as projections.
- **Acceptance:** append-only, compare-and-swap and tenant isolation [SFX-P5-05]; a session resumes from `SfxSessionState` after interruption [SFX-P6-03]; iteration, evaluation and comparison views are append-only [R2-W3-04].
- **Evidence:** V-PROD (in-memory and SQLite backends; tenant-crossover deny tests; log [SFX-P5-05]; interruption and resume tests; log [SFX-P6-03]; compare-and-swap and replay tests; log [R2-W3-04]).
- **Sources:** RM 4.1 (SFX-U02); RT.

#### SFS-W1-03 Service layer, offline `sfx` CLI and Studio host
- **Legacy refs:** SFX-U03; SFX-P5-06, SFX-P5-07, R2-W3-05.
- **Goal:** a user validates, inspects and canonicalizes scenario artifacts through the one service layer, offline within L0/L1, and the Tier-3 host boots in LAB.
- **Scope:** service layer; `sfx` CLI (validate, show, canonicalize); Tier-3 host `applications/scenario_studio_application`; operation catalog for `MANUAL` and `ASSISTED` work.
- **Requirements:** REQ-SFX-001, REQ-R2-001 (RT).
- **Contracts:** C-PROD; H1, H4, H9; Operator decisions: OD-SFX-05 (entry gate).
- **Depends:** SFS-W0-03; soft: SFS-W1-01, SFS-W1-02, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-01, SFS-W1-02; gate records SFS-W0-07, SFS-W0-08.
- **Results:** SFX service layer; offline `sfx` CLI; bootable host `applications/scenario_studio_application`; operation catalog with digests.
- **Acceptance:** host boots in LAB; root workspace member; `node_modules/` ignored; `web/` excluded from package discovery [SFX-P5-06]; PC-2 holds for the CLI; offline operations limited to L0/L1 [SFX-P5-07]; operation catalog digests stable; offline L0/L1 parity; no L2 from the offline CLI [R2-W3-05]; REQ-R2-001: A mode never elevates the authority level (`MANUAL`, `ASSISTED`); OD-SFX-05 is signed (entry gate).
- **Evidence:** V-PROD (host build; `check_application_package`; log [SFX-P5-06]; CLI tests; log [SFX-P5-07]; parity drift tests; parity subset [R2-W3-05]; REQ-R2-001: mode policy matrix tests).
- **Sources:** RM 4.1 (SFX-U03); RT.

#### SFS-W1-04 Source intake with provenance and rights
- **Legacy refs:** SFX-U04; R2-W3-02.
- **Goal:** every source of a scenario is recorded with provenance, classification and rights and is screened before use.
- **Scope:** `SourceIntakeManifest` and validation; upload scanning and quarantine against malware and zip bombs (T-R2-07); no secret values in the manifest.
- **Requirements:** REQ-R2-005 (RT).
- **Contracts:** C-PROD; H11, H14; Operator decisions: OD-SFX-19.
- **Depends:** SFS-W0-03; soft: SFS-W1-01, SFS-W1-02, SFS-W1-03, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-01, SFS-W1-02, SFS-W1-03; gate records SFS-W0-07, SFS-W0-08.
- **Results:** CON-R2-03 `SourceIntakeManifest` with validation; upload screening and quarantine.
- **Acceptance:** manifest schema valid; classification recorded; no secrets in the manifest [R2-W3-02]; T-R2-07: Malicious uploads (malware, zip bomb) are quarantined and fail closed; OD-SFX-19 is signed and the upload scope follows it.
- **Evidence:** V-PROD (provenance and tenant tests; log [R2-W3-02]; T-R2-07: upload negative tests).
- **Sources:** RM 4.1 (SFX-U04); RT.

#### SFS-W1-05 Goal-first discovery and measurable specification
- **Legacy refs:** SFX-U05; SFX-P6-01, SFX-P6-02, R2-W3-01, R2-W4-01.
- **Goal:** a business problem becomes an editable understanding, measurable goals and a validated, versioned business specification.
- **Scope:** discovery agent (AgentContract lifecycle STAGING explicit) running in LAB via NexusLoop; goal-first interview; specification author and deterministic validator; missing acceptance truth blocks.
- **Requirements:** REQ-SFX-002, REQ-SFX-003, REQ-SFX-010, REQ-SFX-014, REQ-R2-004 (RT).
- **Contracts:** C-PROD; H3, H11, H14; Operator decisions: OD-SFX-07 (acceptance; the source decides it at the exit of the UX phase, with the SFS-W0-01 baseline as input).
- **Depends:** SFS-W0-03; soft: SFS-W1-01, SFS-W1-02, SFS-W1-04, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-01, SFS-W1-02, SFS-W1-04; gate records SFS-W0-07, SFS-W0-08.
- **Results:** discovery agent in lifecycle STAGING; specification author and deterministic validator; discovery evaluation report.
- **Acceptance:** discovery completeness at or above the OD-SFX-07 target [SFX-P6-01]; invalid specifications rejected with a pointer [SFX-P6-02]; goals without acceptance truth are rejected [R2-W3-01]; blocking validation of goal-first discovery [R2-W4-01]; OD-SFX-07 is signed for the discovery completeness target; discovery runs at least once end to end on a live language model that the host resolves through `intergrax/applications/_shared/llm_resolver.py`, and its record names provider and model; a host without a model says so and never presents a scripted or replayed answer as the answer of a model [OD-SFX-31].
- **Evidence:** V-PROD (scripted-interview replay fixtures; evaluation report [SFX-P6-01]; validator unit and replay tests; log [SFX-P6-02]; validator golden tests [R2-W3-01]; replay fixtures; evaluation report [R2-W4-01]).
- **Sources:** RM 4.1 (SFX-U05); RT.

#### SFS-W1-06 Capability resolution and approvable blueprint
- **Legacy refs:** SFX-U06; SFX-P7-01, SFX-P7-02, SFX-P7-03, SFX-P7-04, R2-W4-03.
- **Goal:** a specification is resolved closed-world to platform capabilities and composed into a versioned blueprint that a human approves.
- **Scope:** deterministic resolver (catalog and UCA gap classes); blueprint and L2 profile composer (LAB, fixture adapters, egress deny, budgets); integration setup with secret references only; versioning and semantic diff; human approval as a decision binding.
- **Requirements:** REQ-SFX-004, REQ-SFX-005, REQ-SFX-006, REQ-SFX-007, REQ-SFX-023, REQ-SFX-030, REQ-SFX-031, REQ-SFX-034 (RT).
- **Contracts:** C-PROD; H2, H4, H11, H14; Operator decisions: OD-SFX-17 (approval doors), OD-SFX-18 (self-approval).
- **Depends:** SFS-W0-03; soft: SFS-W1-01, SFS-W1-02, SFS-W1-05, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-01, SFS-W1-02, SFS-W1-05; gate records SFS-W0-07, SFS-W0-08.
- **Results:** capability resolver; blueprint and L2 profile composer; integration setup plan; semantic diff; approval recorded as a decision binding.
- **Acceptance:** REF-1 golden resolution with gaps stated [SFX-P7-01]; deterministic blueprint and profile digest [SFX-P7-02]; 0 secret values [SFX-P7-03]; stable semantic diff [SFX-P7-04]; goal-aware blueprint diff is deterministic [R2-W4-03]; OD-SFX-17 and OD-SFX-18 are signed and the approval doors and self-approval rule follow them.
- **Evidence:** V-PROD (golden tests; log [SFX-P7-01]; golden blueprints and profiles; log [SFX-P7-02]; no-secret-value scan; log [SFX-P7-03]; diff tests; log [SFX-P7-04]; golden digest; log [R2-W4-03]).
- **Sources:** RM 4.1 (SFX-U06); RT.

### Stage W2 – REF-1 assisted sandbox POC

**Entry:** SFS-W0-03 (SFS-W2-02..11); SFS-W0-07 (SFS-W2-12); SFS-W0-08 (SFS-W2-12); SFS-W1-01 (SFS-W2-12); SFS-W1-02 (SFS-W2-12); SFS-W1-03 (SFS-W2-12); SFS-W1-04 (SFS-W2-12); SFS-W1-05 (SFS-W2-12); SFS-W1-06 (SFS-W2-12). **Exit:** SFS-W2-01..12 accepted; milestone M2 (SFS-W2-12): REF1-O-01..08 all `PASS` (8/8) in `ASSISTED` mode with a human HO-2 submit; measured extraction accuracy reported; in addition, as a stage condition and not a milestone condition, the reporting waves delivered in the stage are named in the consolidated binding record (H13, section 1.8).

#### SFS-W2-01 GATE-SEF-CONSUME settlement
- **Legacy refs:** GATE-SEF-CONSUME; C-SEF-01, C-SEF-02, C-SEF-03; OD-SFX-10.
- **Goal:** SFX may consume the real SEF-X product through its public intake and contracts.
- **Scope:** verification of the SEF-X conditions and recording of the SFX side (OD-SFX-10). SEF-X work itself is owned and delivered by SEF-X; SFX builds no substitute.
- **Requirements:** RM section 3.2 (GATE-SEF-CONSUME); RM section 3.3 (one-way edge).
- **Contracts:** C-XP; H2, H8, H14.
- **Depends:** none (external gate: SEF-X delivery and records; Operator decisions: OD-SFX-10, OD-SEF-04).
- **Results:** gate record with evidence per condition at a stated SHA.
- **Acceptance:** ADR-SEF-001 is Accepted; OD-SEF-04 is resolved; CON-N-01..05 and CON-E-01, CON-E-02, CON-E-04 and CON-E-05 are implemented; SEF GATE-SEF-FULL is green; the SEF scoped B6 (T-P12-003) is complete; OD-SFX-10 is signed; SEF-X records SFX as an intake consumer (C-SEF-01); C-SEF-01, C-SEF-02 and C-SEF-03 have recorded dispositions; a missing condition yields NOT MET.
- **Evidence:** V-GATE; V-DEC; an owner record that names the SEF-X SHA for each condition (the SFX integration test belongs to SFS-W2-08).
- **Sources:** RM 3.2, 3.3; `scenario_factory_x/SFX_GAP_ANALYSIS.md`.

#### SFS-W2-02 Business test plan and independent oracles
- **Legacy refs:** SFX-U07; SFX-P9-01, R2-W4-02.
- **Goal:** every blueprint has a test plan whose business oracles and negative inputs are independent of the generated code.
- **Scope:** `ScenarioTestPlan` with business oracles, negative and adversarial cases; test planner over EvalRunner, proof runner and conformance.
- **Requirements:** REQ-SFX-009 (RT).
- **Contracts:** C-PROD; H6.
- **Depends:** SFS-W0-03; soft: SFS-W1-05, SFS-W1-06, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-05, SFS-W1-06; gate records SFS-W0-07, SFS-W0-08.
- **Results:** test planner and `ScenarioTestPlan` with independent oracles, including the REF-1 plan.
- **Acceptance:** a REF-1 test plan is produced and is runnable at L2 [SFX-P9-01]; negative oracles are independent [R2-W4-02].
- **Evidence:** V-PROD (planner unit tests; log [SFX-P9-01]; oracle unit tests; golden [R2-W4-02]).
- **Sources:** RM 4.2 (SFX-U07); RT.

#### SFS-W2-03 Deterministic scaffold baseline and handoff port
- **Legacy refs:** SFX-U08; SFX-P8-01, R2-W4-04.
- **Goal:** an approved blueprint yields a conformant, reproducible skeleton through the single `EngineeringHandoffPort`.
- **Scope:** `EngineeringHandoffPort`; `DETERMINISTIC_SCAFFOLD` adapter without a model; scaffold results labelled as not a POC.
- **Requirements:** REQ-SFX-008, REQ-SFX-041 (RT).
- **Contracts:** C-PROD; H2, H6, H8.
- **Depends:** SFS-W0-03; soft: SFS-W1-06, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-06; gate records SFS-W0-07, SFS-W0-08.
- **Results:** `EngineeringHandoffPort`; `DETERMINISTIC_SCAFFOLD` adapter; reproducible skeleton with tree digest.
- **Acceptance:** conformant skeleton; same blueprint digest gives the same tree digest [SFX-P8-01]; a scaffold is never labelled a POC [R2-W4-04].
- **Evidence:** V-PROD (determinism tests; `scenario_architecture_conformance`; log [SFX-P8-01]; scaffold determinism tests; tree digest [R2-W4-04]).
- **Sources:** RM 4.2 (SFX-U08); RT.

#### SFS-W2-04 Engineering job lifecycle without duplicate effects
- **Legacy refs:** SFX-U09; SFX-P8-02.
- **Goal:** engineering work is tracked as durable jobs with retry, dead-letter and idempotency.
- **Scope:** assignment, execution link, long-running checkpoint, DLQ; no copy of an engineering state machine.
- **Requirements:** REQ-SFX-008, REQ-SFX-032, REQ-SFX-043 (RT).
- **Contracts:** C-PROD; H2, H5, H8.
- **Depends:** SFS-W0-03; soft: SFS-W1-02, SFS-W2-03, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-02, SFS-W2-03; gate records SFS-W0-07, SFS-W0-08.
- **Results:** engineering job lifecycle over the platform long-running execution owner; retry, dead-letter and idempotency behaviour.
- **Acceptance:** no duplicate job effects [SFX-P8-02].
- **Evidence:** V-PROD (retry, DLQ and idempotency tests; log [SFX-P8-02]).
- **Sources:** RM 4.2 (SFX-U09); RT.

#### SFS-W2-05 Safety gates for generated packages
- **Legacy refs:** SFX-U10; SFX-P9-02, SFX-P9-03, SFX-P9-04.
- **Goal:** a generated package that escalates, leaks, escapes its workspace or carries vulnerable dependencies is rejected.
- **Scope:** no-self-escalation AST gates (reusing `agent_lifecycle_bypass_ast.py`); SAST and dependency gates with allowlist; scaffold write confinement and L2 egress deny; non-production lifecycle on every generated agent contract.
- **Requirements:** REQ-SFX-031, REQ-SFX-035, REQ-SFX-047, REQ-SFX-048, REQ-SFX-049, REQ-SFX-050, REQ-SFX-051 (RT).
- **Contracts:** C-PROD; C-GATE; H7, H11, H14; Operator decisions: OD-SFX-14.
- **Depends:** SFS-W0-03; soft: SFS-W2-03, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-03; gate records SFS-W0-07, SFS-W0-08.
- **Results:** self-escalation, SAST, dependency, write-confinement and egress gates for generated packages.
- **Acceptance:** 100% of forbidden patterns rejected [SFX-P9-02]; seeded findings detected; a clean reference passes; dependency allowlist enforced [SFX-P9-03]; scaffold writes confined and L2 egress denied; all fail closed [SFX-P9-04]; OD-SFX-14 is signed (entry gate).
- **Evidence:** V-PROD; V-GATE (mutation tests (each forbidden pattern injected and rejected); log [SFX-P9-02]; seeded-vulnerability fixtures (semgrep, ruff security rules, pip-audit); log [SFX-P9-03]; path-escape and egress tests; log [SFX-P9-04]).
- **Sources:** RM 4.2 (SFX-U10); RT.

#### SFS-W2-06 Sandbox execution through the canonical runtime
- **Legacy refs:** SFX-U11; SFX-P9-01.
- **Goal:** an approved scenario package runs at L2 only through `execute_scenario_task` and the Intergrax Runtime.
- **Scope:** runner adapter over EvalRunner, proof runner and conformance; no SFX execution path.
- **Requirements:** REQ-SFX-009, REQ-SFX-010 (RT).
- **Contracts:** C-PROD; H3, H4, H11.
- **Depends:** SFS-W0-03; soft: SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-05, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-05; gate records SFS-W0-07, SFS-W0-08.
- **Results:** runner adapter for approved packages at L2.
- **Acceptance:** the REF-1 plan runs at L2 [SFX-P9-01]; code that does not come from the deterministic scaffold runs only in a sandbox of the platform (`intergrax/runtime/sandbox`) whose provider attests the isolation tier `container` or `cloud` and an enforced denial of outgoing network traffic; without that attestation the run is refused before any generated code starts; a probe package that tries to reach the host file system, the network and a secret is stopped in a real run there [OD-SFX-31].
- **Evidence:** V-PROD (runner tests; log [SFX-P9-01]).
- **Sources:** RM 4.2 (SFX-U11); RT.

#### SFS-W2-07 Independent business evaluation and verdict
- **Legacy refs:** SFX-U12; SFX-P9-01, R2-W5-01.
- **Goal:** each run receives a business verdict from independent oracles, separate from the code verdict.
- **Scope:** business outcome evaluator and `ScenarioEvaluationVerdict`; verdict values `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY`, `BLOCKED_ENVIRONMENT`; engineering evidence consumed, never reissued.
- **Requirements:** REQ-SFX-009, REQ-R2-007 (RT).
- **Contracts:** C-PROD; H2, H6, H7.
- **Depends:** SFS-W0-03; soft: SFS-W2-02, SFS-W2-06, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-02, SFS-W2-06; gate records SFS-W0-07, SFS-W0-08.
- **Results:** business outcome evaluator; CON-R2-05 `ScenarioEvaluationVerdict`.
- **Acceptance:** evaluation results are recorded per planned oracle [SFX-P9-01]; a code pass is not a business pass [R2-W5-01].
- **Evidence:** V-PROD (evaluation unit tests; log [SFX-P9-01]; oracle injection tests; verdict digest [R2-W5-01]).
- **Sources:** RM 4.2 (SFX-U12); RT.

#### SFS-W2-08 Assisted engineering handoff to SEF-X
- **Legacy refs:** SFX-U13; SFX-P8-03, SFX-P9-04, R2-W4-06, R2-W4-08.
- **Goal:** a human submits an engineering intent, SEF-X builds the business logic, and SFX verifies the returned bundle.
- **Scope:** `AGENTIC_ENGINEERING` adapter behind the same port, flag-gated: intent draft, human submit (HO-2), job tracking by reference, bundle verification HO-1..7, boundary recovery, workspace lease and egress evidence on the agentic path.
- **Requirements:** REQ-SFX-008, REQ-SFX-031, REQ-SFX-041, REQ-SFX-042, REQ-SFX-049, REQ-SFX-050, REQ-R2-012 (RT).
- **Contracts:** C-PROD; C-XP; H2, H8, H11, H14; Operator decisions: OD-SFX-10, OD-SFX-17.
- **Depends:** SFS-W0-03; soft: SFS-W1-05, SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-04, SFS-W2-05, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-05, SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-04, SFS-W2-05; gate records SFS-W0-07, SFS-W0-08, SFS-W2-01.
- **Results:** `AGENTIC_ENGINEERING` adapter behind the same port; verified delivery bundle path.
- **Acceptance:** the provider egress enforcement strength is recorded as a limitation where evidence is missing (REQ-SFX-050); HO-1..7 green on SEF-X fixtures [SFX-P8-03]; the agentic path asserts SEF-X lease and egress evidence; missing evidence fails closed [SFX-P9-04]; assisted mode with human submit; HO-1..7 green; no automatic submit [R2-W4-06]; no duplicate effects at the handoff boundary; recovery without cross-tenant effects [R2-W4-08]; OD-SFX-10 and OD-SFX-17 are signed.
- **Evidence:** V-PROD; V-XP (contract tests against SEF-X schemas; HO tests; log [SFX-P8-03]; lease-absent and egress tests; log [SFX-P9-04]; HO tests; HO bundle [R2-W4-06]; idempotency tests; log [R2-W4-08]).
- **Sources:** RM 4.3 (SFX-U13); RT.

#### SFS-W2-09 Studio API v1 and MCP surface
- **Legacy refs:** SFX-U14; SFX-P6-03, SFX-P10-01, SFX-P10-02.
- **Goal:** an authenticated human or client performs every SFX operation through the API or MCP with one authorization path.
- **Scope:** Studio API v1 (JWT bearer, explicit CORS, OpenAPI export); MCP surface (streamable HTTP) with explicit allowlist; same service functions as the CLI.
- **Requirements:** REQ-SFX-001, REQ-SFX-043, REQ-SFX-051 (RT).
- **Contracts:** C-PROD; H1, H9, H14; Operator decisions: OD-SFX-17.
- **Depends:** SFS-W0-03; soft: SFS-W1-03, SFS-W1-05, SFS-W1-06, SFS-W2-04, SFS-W2-06, SFS-W2-07, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-03, SFS-W1-05, SFS-W1-06, SFS-W2-04, SFS-W2-06, SFS-W2-07; gate records SFS-W0-07, SFS-W0-08.
- **Results:** Studio API v1 with OpenAPI export; MCP surface with explicit allowlist.
- **Acceptance:** PC-2 and PC-3 hold for the API [SFX-P10-01]; MCP allowlist equals the SFX operation set; no widening [SFX-P10-02]; a session resumes in either door [SFX-P6-03]; OD-SFX-17 is signed and only the doors it permits record approvals.
- **Evidence:** V-PROD (API and authorization tests; log [SFX-P10-01]; MCP tests (streamable HTTP); no-widening test; log [SFX-P10-02]; resume tests; log [SFX-P6-03]).
- **Sources:** RM 4.3 (SFX-U14); RT.

#### SFS-W2-10 Adversarial and security qualification of the product
- **Legacy refs:** SFX-U15; SFX-P9-05, R2-W5-06.
- **Goal:** hostile input, cross-tenant access, secret leakage, budget abuse and unsafe retry fail closed on the assisted product.
- **Scope:** adversarial suite over discovery, uploads, retrieval, authorization, tenancy, secrets, budgets and retries; T-R2 threat families applicable without a grant.
- **Requirements:** REQ-SFX-027, REQ-SFX-028, REQ-SFX-029, REQ-SFX-030, REQ-SFX-031, REQ-SFX-032, REQ-SFX-034, REQ-R2-017 (RT).
- **Contracts:** C-GATE; H11, H13, H14; Operator decisions: OD-SFX-19.
- **Depends:** SFS-W0-03; soft: SFS-W1-04, SFS-W1-05, SFS-W2-06, SFS-W2-09, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-04, SFS-W1-05, SFS-W2-06, SFS-W2-09; gate records SFS-W0-07, SFS-W0-08.
- **Results:** adversarial suite and qualification log of the assisted product.
- **Acceptance:** all fail closed (injection in discovery, uploads and RAG; tenant crossover; secret leakage; budget; retry) [SFX-P9-05]; authentication, tenant and upload hardening fails closed [R2-W5-06]; OD-SFX-19 is signed.
- **Evidence:** V-GATE; V-RUN (adversarial suite; log [SFX-P9-05]; adversarial T-R2 tests; qualification log [R2-W5-06]).
- **Sources:** RM 4.3 (SFX-U15); RT.

#### SFS-W2-11 Business run report and replayable POC package
- **Legacy refs:** SFX-U18; SFX-P11-01, R2-W6-03, R2-W6-04.
- **Goal:** a run yields a report whose every fact traces to evidence, and a portable sandbox package that an independent party replays.
- **Scope:** run reporter over the evidence read port; portable POC bundle; sandbox demonstration packaging labelled `NOT PRODUCTION`, tenant-bound, without production credentials or public production URL.
- **Requirements:** REQ-SFX-011, REQ-SFX-033 (RT).
- **Contracts:** C-PROD; H13, H15; Operator decisions: OD-SFX-R2-04 (demonstration use only).
- **Depends:** SFS-W0-03; soft: SFS-W2-06, SFS-W2-07, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-06, SFS-W2-07; gate records SFS-W0-07, SFS-W0-08.
- **Results:** run reporter (CON-09); portable replayable POC bundle; labelled sandbox demonstration package.
- **Acceptance:** facts traceable to evidence [SFX-P11-01]; independent replay of the portable package [R2-W6-03]; demonstration package labelled `NOT PRODUCTION` and tenant-bound [R2-W6-04]; demonstration use before GATE-SFX-FULL only if OD-SFX-R2-04 permits it; the decision is not needed to accept the package itself.
- **Evidence:** V-PROD (golden reports; log [SFX-P11-01]; reproduction checklist; bundle [R2-W6-03]; label tests; demo manifest [R2-W6-04]).
- **Sources:** RM 4.3 (SFX-U18); RT.

#### SFS-W2-12 REF1-ASSISTED-POC
- **Legacy refs:** SFX-U19; SFX-P12-01, R2-W7-01.
- **Goal:** invoices are verified against existing purchase orders in the LAB sandbox, from stated problem to evidence report, with a human submitting engineering (milestone M2).
- **Scope:** RM section 6.1: problem intake, source intake, discovery, measurable goals, specification, capability resolution, blueprint, human approval, engineering handoff, human submit (HO-2), canonical LAB execution, independent business evaluation, results and evidence report; deterministic scaffold baseline then agentic run; two-way matching.
- **Requirements:** REQ-SFX-010, REQ-SFX-036, REQ-SFX-042, REQ-R2-001, REQ-R2-013 (RT).
- **Contracts:** C-RUN; H3, H4, H6, H8, H11, H15; Operator decisions: OD-SFX-07 (accuracy threshold judged in SFS-W5-01).
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME), SFS-W1-01, SFS-W1-02, SFS-W1-03, SFS-W1-04, SFS-W1-05, SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-04, SFS-W2-05, SFS-W2-06, SFS-W2-07, SFS-W2-08, SFS-W2-09, SFS-W2-11; soft: SFS-W2-10.
- **Evidence inputs:** qualification inputs SFS-W2-10.
- **Results:** REF-1 assisted evidence bundle at a pinned SHA; accuracy measurement record; milestone M2.
- **Acceptance:** every item of the definition of done of RM section 6.1 holds [D3]; deterministic baseline then agentic run; the agentic run executes the code generated by SEF-X in the attested sandbox of SFS-W2-06, and its discovery runs on a live language model [OD-SFX-31]; 100% of exceptions routed; actual extraction accuracy on the reference set measured and reported (F-01); negative tests malformed PDF, duplicate invoice, injection in invoice text, budget overrun [SFX-P12-01]; assisted mode: REF1-O-01..08 are all `PASS` (8/8), each with source and evidence references [R2-W7-01]; the measured accuracy value, data source, truth set, measurement method and traceability of the result are kept; the OD-SFX-07 target is not required here and is mandatory in SFS-W5-01 [F-01]; reporting a verdict does not accept the unit; `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY` and `BLOCKED_ENVIRONMENT` never count as a pass [F-02]; duplicate, quantity and value mismatch detection; VAT validation from fixture rules; missing purchase order escalated; prompt-injection protection; full source traceability; independent replay; no real ERP effect; classification `NOT PRODUCTION` [D3]; SFS-W2-10 is accepted before the evidence of this task counts.
- **Evidence:** V-RUN (evidence bundle at SHA [SFX-P12-01]; REF1-O tests; ref-1 bundle [R2-W7-01]; accuracy measurement record (value, data source, truth set, method, trace) [F-01]; eight oracle verdicts with source and evidence references [F-02]; RM section 6.1 definition of done [D3]).
- **Sources:** RM 6.1 (SFX-U19); RT.

### Stage W3 – REF-1 bounded autonomous POC

**Entry:** SFS-W0-03 (SFS-W3-01..04); SFS-W0-07 (SFS-W3-05); SFS-W0-08 (SFS-W3-05); SFS-W2-01 (SFS-W3-05); SFS-W2-12 (SFS-W3-05). **Exit:** SFS-W3-01..05 accepted; milestone M3 (SFS-W3-05): grant-bounded mission selects a champion, stops and is revoked within its limits; in addition, as a stage condition and not a milestone condition, the reporting waves delivered in the stage are named in the consolidated binding record (H13, section 1.8).

#### SFS-W3-01 Candidate planning, comparison and champion selection
- **Legacy refs:** SFX-U20; R2-W4-05, R2-W5-02, R2-W6-01.
- **Goal:** several candidates of one scenario are planned, compared on predeclared metrics, and a champion is kept without security regression.
- **Scope:** improvement hypothesis and candidate planner (projection only); champion comparison; comparison reports; previous champion and every failure retained.
- **Requirements:** REQ-R2-006, REQ-R2-009 (RT).
- **Contracts:** C-PROD; H5, H6.
- **Depends:** SFS-W0-03; soft: SFS-W1-02, SFS-W2-07, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-02, SFS-W2-07; gate records SFS-W0-07, SFS-W0-08.
- **Results:** candidate planner; CON-R2-06 `CandidateComparison`; comparison reports; retained champion and failures.
- **Acceptance:** planner has no side effects [R2-W4-05]; champion selection never regresses security [R2-W5-02]; comparison reports use predeclared metrics [R2-W6-01].
- **Evidence:** V-PROD (planner unit tests; log [R2-W4-05]; regression suite; comparison record [R2-W5-02]; golden; report [R2-W6-01]).
- **Sources:** RM 4.5 (SFX-U20); RT.

#### SFS-W3-02 Autonomy envelope and grant
- **Legacy refs:** SFX-U21; R2-W3-03, R2-W3-05.
- **Goal:** a human issues an immutable, bounded grant; SFX records and enforces it and never issues, widens or renews it.
- **Scope:** `AutonomyEnvelope` bound to the approval record (CON-13); budgets (cost, deadline, iterations, parallel candidates); revocation and expiry; envelope operations in the operation catalog.
- **Requirements:** REQ-R2-003 (RT).
- **Contracts:** C-PROD; H4, H5, H10, H14; Operator decisions: OD-SFX-R2-01.
- **Depends:** SFS-W0-03; soft: SFS-W1-01, SFS-W1-02, SFS-W1-03, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-01, SFS-W1-02, SFS-W1-03; gate records SFS-W0-07, SFS-W0-08.
- **Results:** CON-R2-02 `AutonomyEnvelope`; budgets, expiry and revocation; envelope operations.
- **Acceptance:** budgets fail closed; no executive authority in the record [R2-W3-03]; envelope operations have stable digests [R2-W3-05]; a revoked or expired grant authorizes no new submit [D4]; OD-SFX-R2-01 is signed.
- **Evidence:** V-PROD (grant deny and expire tests; log [R2-W3-03]; parity drift tests [R2-W3-05]; revocation and expiry deny tests; log [D4]).
- **Sources:** RM 4.5 (SFX-U21); RT.

#### SFS-W3-03 Delegated engineering intents under a grant
- **Legacy refs:** SFX-U22; R2-W4-07, R2-W8-02.
- **Goal:** derived engineering intents are submitted within a grant that SEF-X validates; without the grant mechanism submission fails.
- **Scope:** grant-bound derived intents through the same port; no bypass of HO-2 outside the grant.
- **Requirements:** REQ-R2-011 (RT).
- **Contracts:** C-PROD; C-XP; H4, H8, H10, H14; Operator decisions: OD-SEF-R2, OD-SFX-R2-01.
- **Depends:** SFS-W0-03; soft: SFS-W2-08, SFS-W3-02, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-08, SFS-W3-02; gate records SFS-W0-07, SFS-W0-08, SFS-W2-01.
- **Results:** grant-bound derived intents through the same port.
- **Acceptance:** an owner record shows that SEF-X has accepted the grant-validation mechanism for delegated submission [RM 4.5]; fails without OD-SEF-R2 and SEF-X acceptance of the mechanism [R2-W4-07]; no handoff bypass under the grant [R2-W8-02]; OD-SEF-R2 and OD-SFX-R2-01 are signed.
- **Evidence:** V-PROD; V-XP (grant integration tests; cross-track log [R2-W4-07]; HO and grant tests; log [R2-W8-02]).
- **Sources:** RM 4.5 (SFX-U22); RT.

#### SFS-W3-04 Bounded autonomous mission driver
- **Legacy refs:** SFX-U23; R2-W5-03, R2-W5-06.
- **Goal:** within an approved grant the product iterates: engineer, test, evaluate, compare, improve, and stops in a controlled way.
- **Scope:** mission driver with STOP rules (RM section 7); iterative candidate improvement; champion preservation; revocation; grant-bypass and driver adversarial hardening.
- **Requirements:** REQ-R2-001, REQ-R2-008, REQ-R2-017 (RT).
- **Contracts:** C-PROD; H4, H5, H10, H11, H14; Operator decisions: OD-SEF-R2, OD-SFX-R2-01.
- **Depends:** SFS-W0-03; soft: SFS-W2-07, SFS-W3-01, SFS-W3-02, SFS-W3-03, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-07, SFS-W3-01, SFS-W3-02, SFS-W3-03; gate records SFS-W0-07, SFS-W0-08, SFS-W2-01.
- **Results:** mission driver with STOP rules, champion preservation and revocation.
- **Acceptance:** an owner record shows that SEF-X has accepted the grant-validation mechanism for delegated submission [RM 4.5]; STOP rules hold; execution only within the grant; no L3 [R2-W5-03]; mission, grant and driver security hardening fails closed [R2-W5-06]; controlled stop and revocation work through the service operations (STOP-REVOKE gives `PAUSED`; new submits rejected), without the mission cockpit [D4]; OD-SEF-R2 and OD-SFX-R2-01 are signed.
- **Evidence:** V-PROD (adversarial driver tests; driver log [R2-W5-03]; adversarial T-R2 tests; qualification log [R2-W5-06]; stop and revocation tests; driver log [D4]).
- **Sources:** RM 4.5 (SFX-U23); RT.

#### SFS-W3-05 REF1-BOUNDED-AUTONOMOUS-POC
- **Legacy refs:** SFX-U25; R2-W7-01.
- **Goal:** REF-1 runs as a grant-bounded improvement mission that selects a champion and stops within its limits (milestone M3).
- **Scope:** AutonomyEnvelope, delegated intents, approved grant, mission driver, iterative candidate improvement, result comparison, champion selection, budgets and limits, controlled stop, revocation, independent regression evaluation.
- **Requirements:** REQ-R2-001, REQ-R2-013 (RT).
- **Contracts:** C-RUN; H3, H4, H5, H6, H10, H14, H15; Operator decisions: OD-SEF-R2, OD-SFX-R2-01.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME), SFS-W2-12, SFS-W3-01, SFS-W3-02, SFS-W3-03, SFS-W3-04; soft: SFS-W2-10.
- **Evidence inputs:** qualification inputs SFS-W2-10.
- **Results:** REF-1 bounded-autonomous evidence bundle at a pinned SHA; regression record of the champion; milestone M3.
- **Acceptance:** an owner record shows that SEF-X has accepted the grant-validation mechanism for delegated submission [RM 4.5]; bounded mode: REF-1 oracles reported per iteration; STOP rules and revocation demonstrated [R2-W7-01]; independent regression evaluation of the champion; previous champion and failures retained [D4]; SFS-W2-10 is accepted before the evidence of this task counts; OD-SEF-R2 and OD-SFX-R2-01 are signed.
- **Evidence:** V-RUN (REF1-O tests; ref-1 bundle [R2-W7-01]; regression evidence at SHA [D4]).
- **Sources:** RM 4.5 (SFX-U25); RT.

### Stage W4 – Product surfaces, value and reuse

**Entry:** SFS-W0-01 (SFS-W4-02); SFS-W0-03 (SFS-W4-01..06). **Exit:** SFS-W4-01..06 accepted; in addition, as a stage condition and not a milestone condition, the reporting waves delivered in the stage are named in the consolidated binding record (H13, section 1.8).

#### SFS-W4-01 Parity of Studio API, CLI and MCP
- **Legacy refs:** SFX-U16; SFX-P10-03.
- **Goal:** the three doors produce identical artifacts, errors, transitions and side effects.
- **Scope:** parity suite PC-1..6 over the whole operation set.
- **Requirements:** REQ-SFX-026, REQ-SFX-028, REQ-SFX-045, REQ-R2-010 (RT).
- **Contracts:** C-GATE; H9.
- **Depends:** SFS-W0-03; soft: SFS-W1-03, SFS-W2-09, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-03, SFS-W2-09; gate records SFS-W0-07, SFS-W0-08.
- **Results:** parity suite PC-1..PC-6 over the whole operation set.
- **Acceptance:** 100% of PC-1..6 tests [SFX-P10-03].
- **Evidence:** V-GATE (parity suite; schema drift test; log [SFX-P10-03]).
- **Sources:** RM 4.3 (SFX-U16); RT.

#### SFS-W4-02 Scenario Studio web product
- **Legacy refs:** SFX-U17; SFX-P9-03, SFX-P10-04, SFX-P10-05, SFX-P10-06, SFX-P10-07, R2-W5-05.
- **Goal:** a business user walks the full lifecycle in the browser, sees sources and evidence, and approves with full information.
- **Scope:** web foundation (Vite, React, TypeScript, lint, typecheck, design system), generated client, path-filtered CI; screens Describe to Configure and Approve to Improve; approval inbox; version history; source and evidence trace; SPA hosting in the Tier-3 host.
- **Requirements:** REQ-SFX-001, REQ-SFX-013, REQ-SFX-014, REQ-SFX-015, REQ-SFX-016, REQ-SFX-017, REQ-SFX-018, REQ-SFX-019, REQ-SFX-020, REQ-SFX-021, REQ-SFX-022, REQ-SFX-023, REQ-SFX-025, REQ-SFX-045, REQ-SFX-048 (RT).
- **Contracts:** C-PROD; H1, H9, H12, H14; Operator decisions: OD-SFX-05, OD-SFX-14.
- **Depends:** SFS-W0-01, SFS-W0-03; soft: SFS-W2-09, SFS-W2-11, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-09, SFS-W2-11; gate records SFS-W0-07, SFS-W0-08.
- **Results:** Scenario Studio SPA with generated client, path-filtered CI and hosting in the Tier-3 host.
- **Acceptance:** lint, typecheck, build and npm audit green, path-filtered; committed lockfile [SFX-P10-04]; describe to Configure flows work on REF-1 [SFX-P10-05]; the full lifecycle is walkable [SFX-P10-06]; dev proxy and build mount with no `fastapi_core` change [SFX-P10-07]; web dependency gate: seeded findings detected [SFX-P9-03]; source and evidence provenance visible; no GEN reveal [R2-W5-05]; PC-1: The web client is generated from the one schema set without drift; PC-4: Web operations give the same artifact identity, errors, transitions and side effects as API, CLI and MCP (web parity 100%); OD-SFX-05 and OD-SFX-14 are signed (entry gate); the screens are composed from shared interface components under the canonical interface rule `agent-env/rules/intergrax-ui-components.md` [OD-SFX-31].
- **Evidence:** V-PROD (unit, build and npm audit; CI run [SFX-P10-04]; unit tests; log [SFX-P10-05]; end-to-end browser tests (Playwright); log [SFX-P10-06]; host tests; log [SFX-P10-07]; npm audit fixtures; log [SFX-P9-03]; end-to-end tests; log [R2-W5-05]; PC-1: schema drift test of the generated client; log; PC-4: operation-equivalence tests of the web flows; log).
- **Sources:** RM 4.3 (SFX-U17); RT.

#### SFS-W4-03 Mission control surfaces
- **Legacy refs:** SFX-U24; R2-W5-04, R2-W5-07.
- **Goal:** a human watches, pauses, stops and revokes a mission with the same behaviour on every door.
- **Scope:** mission cockpit in the Studio; pause and stop; mission operations in API, CLI and MCP under PC-1..6. No cockpit code is written before round 0 (SFS-W0-01) has been held; the API, CLI and MCP parts do not wait for it (section 1.8b, phase A).
- **Requirements:** REQ-R2-010 (RT).
- **Contracts:** C-PROD; H9, H10.
- **Depends:** SFS-W0-03; soft: SFS-W2-09, SFS-W4-01, SFS-W4-02, SFS-W3-02, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-09, SFS-W4-01, SFS-W4-02, SFS-W3-02; gate records SFS-W0-07, SFS-W0-08.
- **Results:** mission cockpit; pause, stop and revoke on every door.
- **Acceptance:** pause and stop work [R2-W5-04]; 100% of mission operations at parity [R2-W5-07].
- **Evidence:** V-PROD (end-to-end subset; screenshots [R2-W5-04]; PC-1..6; parity [R2-W5-07]).
- **Sources:** RM 4.5 (SFX-U24); RT.

#### SFS-W4-04 Value, ROI and commercial handoff
- **Legacy refs:** SFX-U26; SFX-P11-02, R2-W6-02, R2-W6-05, R2-W8-05.
- **Goal:** a client receives a sourced value estimate and a delivery briefing that states production as separate work.
- **Scope:** ROI and value model with declared inputs; commercial handoff report; commercial pilot limits; self-service documented only.
- **Requirements:** REQ-SFX-011, REQ-R2-015, REQ-R2-018 (RT).
- **Contracts:** C-PROD; C-DOC; H13, H15.
- **Depends:** SFS-W0-03; soft: SFS-W2-11, SFS-W3-01, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-11, SFS-W3-01; gate records SFS-W0-07, SFS-W0-08.
- **Results:** value model (CON-10); commercial handoff report; commercial pilot limits.
- **Acceptance:** every number has a source reference; no fabricated baseline [SFX-P11-02]; every ROI number sourced [R2-W6-02]; production stated as separate [R2-W6-05]; commercial pilot limits explicit; no self-service launch [R2-W8-05].
- **Evidence:** V-PROD; V-DOC (unit tests; log [SFX-P11-02]; source reference scan; value report [R2-W6-02]; checklist; handoff document [R2-W6-05]; checklist; pilot gate document [R2-W8-05]).
- **Sources:** RM 4.6 (SFX-U26); RT.

#### SFS-W4-05 Scenario catalog, reuse and admission dossier
- **Legacy refs:** SFX-U27; SFX-P11-03, SFX-P11-04.
- **Goal:** a scenario can be catalogued, cloned and exported as an admission dossier that is explicitly not an admission.
- **Scope:** tier-2 catalog sidecar (metadata only), reuse and clone; admission dossier export (artifacts and digests, engineering evidence bundle, qualification records, security gate results, PROD-Q integration list, known limitations).
- **Requirements:** REQ-SFX-012, REQ-SFX-035, REQ-SFX-044, REQ-SFX-052, REQ-SFX-054, REQ-R2-016 (RT).
- **Contracts:** C-PROD; H2, H7, H14, H15; Operator decisions: OD-SFX-18.
- **Depends:** SFS-W0-03; soft: SFS-W2-05, SFS-W2-10, SFS-W2-11, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W2-05, SFS-W2-10, SFS-W2-11; gate records SFS-W0-07, SFS-W0-08.
- **Results:** catalog sidecar (CON-11); reuse and clone; admission dossier export (CON-17).
- **Acceptance:** no `ApplicationManifest` diff [SFX-P11-03]; dossier is not admission; dossier complete [SFX-P11-04]; OD-SFX-18 is signed.
- **Evidence:** V-PROD (unit tests and manifest-unchanged gate; log [SFX-P11-03]; dossier completeness tests; log [SFX-P11-04]).
- **Sources:** RM 4.6 (SFX-U27); RT.

#### SFS-W4-06 Isolated product IDE toolkit
- **Legacy refs:** SFX-U28; SFX-P4-A01, SFX-P4-A02, SFX-P4-B01, SFX-P4-B02, SFX-P10-08.
- **Goal:** a user works from the IDE through an explicitly installed and invoked product extension with the same contracts, authorization and artifacts as the Studio.
- **Scope:** `sfx` CLI (offline for permitted operations), live MCP surface and a product extension over the shared SFX service layer; no change to the shared Execution Environment (RM section 9).
- **Requirements:** REQ-SFX-026 (RT).
- **Contracts:** C-PROD; H9, H16.
- **Depends:** SFS-W0-03; soft: SFS-W1-03, SFS-W2-09, SFS-W4-01, SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME).
- **Evidence inputs:** product inputs SFS-W1-03, SFS-W2-09, SFS-W4-01; gate records SFS-W0-07, SFS-W0-08.
- **Results:** product IDE extension over the shared service layer with explicit installation and invocation.
- **Acceptance:** IDE artifacts are identical to Studio artifacts [SFX-P10-08]; the walkthrough on the REF-1 text (SFS-W0-04) is recorded with its result [SFX-P4-A01]; persona briefs stay read-only except architect drafts [SFX-P4-A02]; surface equivalence, offline CLI and live MCP (REQ-SFX-026); installation and invocation are explicit; shared environment unchanged [D1].
- **Evidence:** V-PROD (parity tests; log [SFX-P10-08]; walkthrough record [SFX-P4-A01]; toolkit review record [SFX-P4-A02]; parity tests; write-set check [D1]).
- **Sources:** RM 4.6 (SFX-U28); RT.

### Stage W5 – Full qualification

**Entry:** SFS-W0-07 (SFS-W5-01..08); SFS-W0-08 (SFS-W5-01..08); SFS-W1-01 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-02 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-03 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-04 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-05 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W1-06 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-01 (SFS-W5-01..04, SFS-W5-07, SFS-W5-08); SFS-W2-02 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-03 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-04 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-05 (SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-07); SFS-W2-06 (SFS-W5-02, SFS-W5-03, SFS-W5-05); SFS-W2-07 (SFS-W5-02, SFS-W5-03, SFS-W5-05); SFS-W2-08 (SFS-W5-02, SFS-W5-03, SFS-W5-07); SFS-W2-09 (SFS-W5-02, SFS-W5-03, SFS-W5-05); SFS-W2-10 (SFS-W5-01..03, SFS-W5-08); SFS-W2-11 (SFS-W5-02, SFS-W5-03, SFS-W5-05); SFS-W2-12 (SFS-W5-01, SFS-W5-08); SFS-W3-01 (SFS-W5-01); SFS-W3-02 (SFS-W5-05); SFS-W3-03 (SFS-W5-08); SFS-W3-05 (SFS-W5-06, SFS-W5-08); SFS-W4-01 (SFS-W5-05, SFS-W5-08); SFS-W4-02 (SFS-W5-01..03, SFS-W5-05); SFS-W4-03 (SFS-W5-05, SFS-W5-08); SFS-W4-04 (SFS-W5-01, SFS-W5-08); SFS-W4-05 (SFS-W5-01..03); SFS-W4-06 (SFS-W5-05, SFS-W5-08). **Exit:** milestone M4: GATE-SFX-FULL green and independent product certification recorded; in addition, as a stage condition and not a milestone condition, the reporting waves completed before SFS-W5-08 are named in the consolidated binding record (H13, section 1.8).

#### SFS-W5-01 REF1-FULL-BUSINESS-QUALIFICATION
- **Legacy refs:** SFX-U29; SFX-P12-01.
- **Goal:** REF-1 meets its full business scope, including three-way matching.
- **Scope:** extends SFS-W2-12 with a goods-receipt document or equivalent proof of fulfilment; Studio walkthrough, HTML report, ROI estimate, cost and latency measurement, admission dossier.
- **Requirements:** REQ-SFX-010, REQ-SFX-036, REQ-SFX-042, REQ-R2-013 (RT).
- **Contracts:** C-RUN; H3, H6, H7, H11, H14, H15; Operator decisions: OD-SFX-07.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME), SFS-W2-10, SFS-W2-12, SFS-W3-01, SFS-W4-02, SFS-W4-04, SFS-W4-05.
- **Results:** full REF-1 evidence bundle with receipt fixtures at a pinned SHA; cost and latency measurements.
- **Acceptance:** only the agentic run counts for GATE-SFX-FULL; every generated agent contract has a non-production lifecycle; the negative tests malformed PDF, duplicate invoice, injection in invoice text and budget overrun pass; REF-1 acceptance of section 12 of `governance/tickets/plans/SFX-MASTER-PLAN.md` (normative annex): extraction accuracy at or above the OD-SFX-07 target; 100% of exceptions routed; both engineering modes; stops at `ADMISSION_DOSSIER_READY` [SFX-P12-01]; three-way match: the receipt is required before a match is complete; all eight oracles REF1-O-01..08 are `PASS` (8/8) with the receipt (RM section 6.2: everything of 6.1, plus three-way matching) [D3]; SFS-W2-10 is accepted before the evidence of this task counts; OD-SFX-07 is signed for the accuracy target.
- **Evidence:** V-RUN (evidence bundle at SHA; tokens per invoice, p50 and p95 latency, cost per run [SFX-P12-01]; REF1-O bundle with receipt fixtures [D3]).
- **Sources:** RM 6.2 (SFX-U29); section 12 of `governance/tickets/plans/SFX-MASTER-PLAN.md` (normative annex); RT.

#### SFS-W5-02 REF-2 API-to-API workflow qualification
- **Legacy refs:** SFX-U30; SFX-P12-02, R2-W7-02.
- **Goal:** order events are synchronized between two fixture systems with schema mapping and drift handling.
- **Scope:** stub HTTP adapters only; idempotent delivery, retry and DLQ; no duplication of the SCENARIO-READINESS-X settlement reference (C-RDY-01); both engineering modes.
- **Requirements:** REQ-SFX-010, REQ-SFX-037, REQ-SFX-042 (RT).
- **Contracts:** C-RUN; H3, H6, H11, H14, H15; Operator decisions: OD-SFX-08, OD-SFX-07.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME), SFS-W1-01, SFS-W1-02, SFS-W1-03, SFS-W1-04, SFS-W1-05, SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-04, SFS-W2-05, SFS-W2-06, SFS-W2-07, SFS-W2-08, SFS-W2-09, SFS-W2-10, SFS-W2-11, SFS-W4-02, SFS-W4-05.
- **Results:** REF-2 evidence bundle at a pinned SHA.
- **Acceptance:** 0 duplicates under retry; drift detected; 100% reconciliation; negative tests timeout, 5xx storm, unknown outcome, tenant crossover [SFX-P12-02]; REF-2 loop passes its suite [R2-W7-02]; SFS-W2-10 is accepted before the evidence of this task counts; both engineering modes run and only the agentic run counts for GATE-SFX-FULL; the scenario stops at `ADMISSION_DOSSIER_READY`; every generated agent contract has a non-production lifecycle; OD-SFX-08 and OD-SFX-07 are signed; a decision that excludes this reference takes effect only after an amendment of the roadmap, because GATE-SFX-FULL requires it.
- **Evidence:** V-RUN (evidence bundle at SHA; events per second and p95 [SFX-P12-02]; REF-2 suite; bundle [R2-W7-02]).
- **Sources:** RM 4.7 (SFX-U30); section 12 of `governance/tickets/plans/SFX-MASTER-PLAN.md` (normative annex); RT.

#### SFS-W5-03 REF-3 retrieval decision support with human approval
- **Legacy refs:** SFX-U31; SFX-P12-03, R2-W7-03.
- **Goal:** policy questions are answered with citations and nothing takes effect without human approval.
- **Scope:** tenant-scoped retrieval, mandatory citations, confidence threshold, approval before any effect; both engineering modes.
- **Requirements:** REQ-SFX-010, REQ-SFX-038, REQ-SFX-042 (RT).
- **Contracts:** C-RUN; H3, H6, H11, H14, H15; Operator decisions: OD-SFX-08, OD-SFX-07.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME), SFS-W1-01, SFS-W1-02, SFS-W1-03, SFS-W1-04, SFS-W1-05, SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-04, SFS-W2-05, SFS-W2-06, SFS-W2-07, SFS-W2-08, SFS-W2-09, SFS-W2-10, SFS-W2-11, SFS-W4-02, SFS-W4-05.
- **Results:** REF-3 evidence bundle at a pinned SHA.
- **Acceptance:** 100% of answers cited; 0 actions without approval; negative tests poisoned document, cross-tenant query, approval bypass [SFX-P12-03]; REF-3 loop passes its suite [R2-W7-03]; SFS-W2-10 is accepted before the evidence of this task counts; both engineering modes run and only the agentic run counts for GATE-SFX-FULL; the scenario stops at `ADMISSION_DOSSIER_READY`; every generated agent contract has a non-production lifecycle; OD-SFX-08 and OD-SFX-07 are signed; a decision that excludes this reference takes effect only after an amendment of the roadmap, because GATE-SFX-FULL requires it.
- **Evidence:** V-RUN (evidence bundle at SHA; tokens per answer and p95 [SFX-P12-03]; REF-3 suite; bundle [R2-W7-03]).
- **Sources:** RM 4.7 (SFX-U31); section 12 of `governance/tickets/plans/SFX-MASTER-PLAN.md` (normative annex); RT.

#### SFS-W5-04 Sealed generalization evaluation
- **Legacy refs:** SFX-U32; SFX-P3-02, SFX-P12-04, R2-W7-04.
- **Goal:** the factory solves unseen problems without having been tuned on them.
- **Scope:** GEN reveal, digest recomputation, run and metrics G-1..G-5 by an independent evaluator; rules of RM section 8.2. The reveal waits until SFS-W5-05..07 and the repairs they cause are finished (section 1.8b, phase B). AUTO-10 of SFS-W5-06 is completed here from the GEN report, without a factory change.
- **Requirements:** REQ-SFX-046 (RT).
- **Contracts:** C-RUN; C-AUD; H7, H12, H13, H14; Operator decisions: OD-SFX-07.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W5-01, SFS-W5-02, SFS-W5-03, SFS-W5-05, SFS-W5-06, SFS-W5-07, SFS-W2-01 (GATE-SEF-CONSUME).
- **Results:** GEN report with G-1..G-5 by the independent evaluator.
- **Acceptance:** restricted custody was held until the reveal; the evaluator did not implement the factory; OD-SFX-07 targets for G-1..G-5; digest equals the seal [SFX-P12-04]; seal verified; no tuning before the reveal [R2-W7-04]; SFS-W5-02, SFS-W5-03 are accepted before the evidence of this task counts; OD-SFX-07 is signed for G-1..G-5 before the reveal.
- **Evidence:** V-RUN; V-AUD (GEN report [SFX-P12-04]; GEN suite; GEN report [R2-W7-04]).
- **Sources:** RM 4.7 (SFX-U32); RT.

#### SFS-W5-05 Usability qualification
- **Legacy refs:** SFX-U33; SFX-P12-05, R2-W7-05.
- **Goal:** business users and engineers reach their results safely and within the targets.
- **Scope:** three think-aloud rounds tied to REF-1..3 with five participants each, played by independent sessions, new ones in every round ([OD-SFX-26](../qualification/scenario_factory_x/operator_decisions/OD-SFX-26.md)); refinement backlog; mission cockpit rehearsal.
- **Requirements:** REQ-SFX-025 (RT).
- **Contracts:** C-RUN; H13, H14; Operator decisions: OD-SFX-07.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W1-01, SFS-W1-02, SFS-W1-03, SFS-W1-04, SFS-W1-05, SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-04, SFS-W2-05, SFS-W2-06, SFS-W2-07, SFS-W2-09, SFS-W2-11, SFS-W3-02, SFS-W4-01, SFS-W4-02, SFS-W4-03, SFS-W4-06; soft: SFS-W5-01, SFS-W5-02, SFS-W5-03.
- **Evidence inputs:** qualification inputs SFS-W5-01, SFS-W5-02, SFS-W5-03.
- **Results:** usability reports of rounds 1 to 3; refinement backlog; cockpit rehearsal record.
- **Acceptance:** 0 critical defects open; targets of RM section 8.3 [SFX-P12-05], as OD-SFX-07 sets them for rounds played by sessions (without that statement the criterion stays open; it is never read as met); no safety ambiguity in the rehearsal; it does not replace the three rounds [R2-W7-05]; SFS-W5-01, SFS-W5-02, SFS-W5-03 are accepted before the evidence of this task counts; OD-SFX-07 is signed for the usability targets.
- **Evidence:** V-RUN (usability reports for rounds 1 to 3 [SFX-P12-05]; protocol; report [R2-W7-05]).
- **Sources:** RM 4.7 (SFX-U33); RT.

#### SFS-W5-06 Performance, autonomy and cost benchmarking
- **Legacy refs:** SFX-U34; SFX-P12-06, R2-W7-07.
- **Goal:** performance, autonomy and cost are measured, not claimed.
- **Scope:** M-1..M-9 and AUTO-01..12 at a pinned SHA in a recorded environment. AUTO-10 compares GEN and REF scores: this task records the REF score and `INSUFFICIENT_EVIDENCE` for the comparison, because GEN is still sealed; SFS-W5-04 completes it.
- **Requirements:** REQ-SFX-034, REQ-SFX-039, REQ-R2-014 (RT).
- **Contracts:** C-RUN; H13.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W3-05, SFS-W5-01, SFS-W5-02, SFS-W5-03.
- **Results:** metric values M-1..M-9 and AUTO-01..AUTO-12 with run artifacts.
- **Acceptance:** recorded with run artifacts [SFX-P12-06]; metric-statement rules hold; unobserved values are `INSUFFICIENT_EVIDENCE` [R2-W7-07].
- **Evidence:** V-RUN (metrics at SHA [SFX-P12-06]; metrics at SHA with artifacts [R2-W7-07]).
- **Sources:** RM 4.7 (SFX-U34); RT.

#### SFS-W5-07 Engineering backend portability report
- **Legacy refs:** SFX-U35; R2-W7-06.
- **Goal:** behaviour across engineering backends is reported honestly.
- **Scope:** backend matrix over two backends where qualified; non-equivalence stated.
- **Requirements:** none of its own; quality evidence for GATE-SFX-FULL (RT).
- **Contracts:** C-RUN; H13, H15.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME), SFS-W1-01, SFS-W1-02, SFS-W1-03, SFS-W1-04, SFS-W1-05, SFS-W1-06, SFS-W2-02, SFS-W2-03, SFS-W2-04, SFS-W2-05, SFS-W2-08.
- **Results:** backend matrix with stated non-equivalence.
- **Acceptance:** honest non-equivalence; no false parity [R2-W7-06].
- **Evidence:** V-RUN (backend matrix; report [R2-W7-06]).
- **Sources:** RM 4.7 (SFX-U35); RT.

#### SFS-W5-08 Full factory qualification
- **Legacy refs:** SFX-U36; SFX-P13-02, SFX-P13-03, R2-W8-01, R2-W8-02, R2-W8-03.
- **Goal:** the whole factory is independently qualified and certified as a product (milestone M4).
- **Scope:** GATE-SFX-FULL evaluation; R1 and R2 traceability replay; SEF-X consumption and grant evidence; changed-since architecture audit; ECAP and IIAC re-bind; independent product certification.
- **Requirements:** REQ-SFX-035, REQ-SFX-040, REQ-SFX-044, REQ-SFX-052, REQ-R2-011, REQ-R2-016 (RT).
- **Contracts:** C-AUD; C-GATE; H2, H7, H8, H13, H14, H15; Operator decisions: OD-SFX-06, OD-SFX-09, OD-ECAP-16.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W2-01 (GATE-SEF-CONSUME), SFS-W2-10, SFS-W2-12, SFS-W3-03, SFS-W3-05, SFS-W4-01, SFS-W4-03, SFS-W4-04, SFS-W4-06, SFS-W5-01, SFS-W5-02, SFS-W5-03, SFS-W5-04, SFS-W5-05, SFS-W5-06, SFS-W5-07.
- **Results:** GATE-SFX-FULL record; traceability replay; changed-since audit; re-bind record; product certification record; milestone M4.
- **Acceptance:** GATE-SFX-FULL is green at a pinned SHA: SFS-W5-01..04 are verified end to end in `AGENTIC_ENGINEERING` on Accepted and certified SEF-X mechanisms, HO-1..HO-7 are green, the network restriction is proven (C-SEF-02) and scaffold-only runs are not counted [RM 3.2]; code generated by SEF-X was executed in the attested sandbox of SFS-W2-06 and the language model was live in every counted run [OD-SFX-31]; the full qualification suite, including the R2 adversarial suite, is green at that SHA [RM 8.2]; the certifier did not implement the factory; the re-bind of every post-freeze reporting wave completed before this task is recorded; C-ECAP-01 is resolved; the audit checks of section 4.3 hold; 0 unmapped critical requirements [R2-W8-01]; SEF-X consumption and grant evidence shows no handoff bypass [R2-W8-02]; 0 new violations; manifest unchanged; no new authority [SFX-P13-02]; re-bind recorded (ACT-N11; OD-SFX-06 and OD-SFX-09) [R2-W8-03]; certification text `SCENARIO-FACTORY-X — CLOSED — INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION) — PUBLISHED` on exact-SHA audit manifests [SFX-P13-03]; OD-SFX-06, OD-SFX-09 and OD-ECAP-16 are signed.
- **Evidence:** V-AUD; V-GATE (trace matrix [R2-W8-01]; HO and grant tests; log [R2-W8-02]; changed-since audit [SFX-P13-02]; re-bind log [R2-W8-03]; audit manifests; certification record [SFX-P13-03]).
- **Sources:** RM 4.8 (SFX-U36); RT.

### Stage W6 – Programme closure

**Entry:** SFS-W0-07 (SFS-W6-01); SFS-W0-08 (SFS-W6-01); SFS-W5-08 (SFS-W6-01). **Exit:** milestone M5: Operator closure signed and published.

#### SFS-W6-01 Programme closure
- **Legacy refs:** SFX-U37; SFX-P13-01, SFX-P13-04, R2-W8-04.
- **Goal:** SFX is formally closed with published evidence (milestone M5); this is not production admission.
- **Scope:** evidence publication, complete SHA ladder, Operator closure, platform roadmap row update.
- **Requirements:** REQ-SFX-024, REQ-SFX-053 (RT).
- **Contracts:** C-DEC; C-DOC; H13, H14, H15; Operator decisions: OD-SFX-11.
- **Depends:** SFS-W0-07 (GATE-SFX-ENTRY), SFS-W0-08 (GATE-INTELLIGENCE-CONSUME), SFS-W5-08.
- **Results:** published evidence; complete SHA ladder; signed closure; updated roadmap row; milestone M5.
- **Acceptance:** each closure criterion N1-N7 holds at the closure SHA with an evidence link; every applicable requirement is met, not only mapped; the closure statement is published; the re-bind of reporting wave W8 is recorded; complete ladder including the closure rungs [SFX-P13-01]; OD-SFX-11 signed; roadmap row updated [SFX-P13-04]; closure states factory certification, not PROD-Q [R2-W8-04].
- **Evidence:** V-DEC; V-DOC (published evidence and SHA ladder [SFX-P13-01]; signed decision [SFX-P13-04]; closure text [R2-W8-04]).
- **Sources:** RM 4.8 (SFX-U37); RT.

---

## Part III – Dependency graph and return rules

### 3.1 Dependency graph by phase

```text
A  Implementation (isolated SFX integration branch)
   W0-03 ──> W1-01..06, W2-02..11, W3-01..04, W4-01..06   GEN custody before any factory code; then order by code interface
   W0-01 ──> W4-02                                        round 0 before any Studio web code
   W0-01 ··> cockpit part of W4-03                        same rule; API, CLI and MCP parts of W4-03 do not wait

   beside A: gate records and Operator actions
   arch-freeze/AFS-W4-04 ──> W0-02 ──┐
   Operator records ──> W0-03..06 ───┼──> W0-07 (GATE-SFX-ENTRY)
   arch-freeze/AFS-W8-06 ────────────┘
   intergrax-intelligence/IIS-W9-12 ──> W0-08 (GATE-INTELLIGENCE-CONSUME)
   SEF-X records ──> W2-01 (GATE-SEF-CONSUME)

B  Consolidated qualification
   W0-07 + W0-08 + W2-01 ──> all real runs below that use the gated mechanism
   W1-01..06, W2-02..09, W2-11 ──> W2-12 (M2; never waits for W3 or W4)
   W2-12 + W3-01..04 ──> W3-05 (M3)
   W2-12 + W2-10, W3-01, W4-02, W4-04, W4-05 ──> W5-01
   W1-01..06, W2-02..11, W4-02, W4-05 ──> W5-02, W5-03   these do not wait for M2
   W5-05..07 also need the product tasks named in their Depends
   W5-01..03 ──> W5-05..07 and their repairs ──> W5-04 (GEN reveal last) ──> W5-08 (M4)   run order
   W5-08 also needs every remaining task of W1..W5

C  Publication on `development` (after ARCH-FREEZE CLOSED)

D  W5-08 ──> W6-01 (M5)
```

The authoritative dependencies are the **Depends** fields of Part II; this drawing summarizes them. The graph is acyclic, also with the soft entries (verified by parsing the Depends fields with the goal tooling at publication). No task depends on a withdrawn or unknown task.

**Why the remaining hard edges are hard**

| Edge | Reason |
|---|---|
| ARCH-FREEZE records → SFS-W0-02, SFS-W0-07; IIS-W9-12 → SFS-W0-08; SFS-W0-02..06 → SFS-W0-07 | A gate record can only evaluate conditions that exist. |
| SFS-W0-03 → SFS-W1-01..06, SFS-W2-02..11, SFS-W3-01..04, SFS-W4-01..06 | The GEN set is a blind test. Exposure cannot be undone, and a digest does not show who has read the set, so custody comes before the first factory code. In revision 1.0 GATE-SFX-ENTRY gave this protection. |
| SFS-W0-01 → SFS-W4-02 | The baseline of round 0 is true only if it is measured before Studio web code exists. The same rule holds for the cockpit part of SFS-W4-03; it is stated in the Scope of that task and is no hard edge, because the other parts of the task do not depend on it. |
| Gates and accepted product tasks → SFS-W2-12, SFS-W3-05 and the tasks of W5 | These tasks are real runs. They use the real mechanisms of other owners, and a run on an unverified factory is no evidence. Every task that had to be accepted before one of these runs in revision 1.0, directly or through other tasks, still has to be; this includes the generation gates of SFS-W2-05, the autonomy envelope of SFS-W3-02 and the grant-bound submission of SFS-W3-03. |
| SFS-W5-02, SFS-W5-03, SFS-W5-05..07 → SFS-W5-04 | The GEN reveal cannot be undone. A repair after it forces the full rerun of section 1.8.7, so every other real run comes first. |
| Every other task → SFS-W5-08 → SFS-W6-01 | Certification judges the whole factory; closure needs the certification. |

All other prerequisites of revision 1.0 remain as soft entries: implementation order and evidence for acceptance. None was removed. Implementation tasks no longer pass their prerequisites on, because their product inputs are soft. The real runs (SFS-W2-12, SFS-W3-05, SFS-W5-01..03, SFS-W5-05, SFS-W5-07) therefore name directly the prerequisites that they reached before only through implementation tasks. SFS-W5-04 gains the hard edges from SFS-W5-05..07, and its soft edges from SFS-W5-02 and SFS-W5-03 become hard. The 26 implementation tasks of W1..W4 name SFS-W0-03 directly; they reached it before only through SFS-W0-07.

### 3.2 External dependencies by class

| Programme | What is needed | Class | Blocks | Source |
|---|---|---|---|---|
| ARCH-FREEZE | `FREEZE_CERTIFICATION_SHA` (arch-freeze/AFS-W4-04); formal closure (arch-freeze/AFS-W8-06) | Blocks gate record, activation, publication and final acceptance; not implementation on the isolated branch | SFS-W0-02, SFS-W0-07 and through them the tasks that need the gate (section 1.8b); phase C | RM 3.2 |
| SEF-X | GATE-SEF-CONSUME | Blocks real consumption and final acceptance, not implementation | acceptance of SFS-W2-08, SFS-W3-03, SFS-W3-04; runs SFS-W2-12, SFS-W3-05, SFS-W5-01..04, SFS-W5-07, SFS-W5-08 | RM 3.2, 3.3 |
| SEF-X | OD-SEF-R2 signed and SEF-X acceptance of delegated submission under a grant | Blocks activation of `BOUNDED_AUTONOMOUS`, real delegated submission and final acceptance | SFS-W3-03, SFS-W3-04, SFS-W3-05, hence SFS-W5-08 | RM 4.5; DR section 3 |
| Enterprise Campaign / ECAP | Re-bind of every post-freeze wave (ECAP delta audit, IIAC ACT-N11) in the consolidated binding record | Blocks final qualification, not task starts | SFS-W5-08; supplement for wave W8 in SFS-W6-01 | RM 3.3 |
| Enterprise Campaign / ECAP | OD-ECAP-16 (C-ECAP-01) | Blocks final qualification | SFS-W5-08 | RM 3.3, 11 |
| INTELLIGENCE-X | GATE-INTELLIGENCE-CONSUME (intergrax-intelligence/IIS-W9-12) | Blocks real consumption, publication and final acceptance, not implementation; additive, not a condition of GATE-SFX-ENTRY | SFS-W0-08 and through it the acceptance of every unit task except SFS-W0-01 | RM 3.2, 3.4 |
| Adaptive Harness Evolution | Public contracts | Optional | nothing; AHE-W8-03 is AHE-owned | RM 3.3 |
| SCENARIO-READINESS-X | Delivery Kit templates | Optional | nothing | RM 3.3 |
| SCENARIO-GATE | Production admission of a generated scenario | Outside SFX | nothing in SFX | RM 3.3, 11 |
| PROD-Q | Live provider qualification before production use | Outside SFX | nothing in SFX | RM 3.3 |
| Platform sandbox (`intergrax/runtime/sandbox`) | A provider with an attested isolation tier `container` or `cloud` and enforced denial of outgoing network traffic, usable where the runs take place | Blocks real runs of generated code and final acceptance, not implementation | SFS-W2-06; runs SFS-W2-12, SFS-W3-05, SFS-W5-01..04, SFS-W5-08 | [OD-SFX-31](../qualification/scenario_factory_x/operator_decisions/OD-SFX-31.md) |
| Platform language models (`intergrax/llm_adapters`) | A model the host can reach; a local model is enough for implementation and for SFS-W1-05 | Blocks real runs and final acceptance, not implementation | SFS-W1-05; runs SFS-W2-12, SFS-W3-05, SFS-W5-01..04, SFS-W5-08 | [OD-SFX-31](../qualification/scenario_factory_x/operator_decisions/OD-SFX-31.md) |

### 3.3 Return rules

- A failed acceptance returns only the failed condition to the task that owns it. No other task, stage or milestone is reopened, unless its own inputs changed.
- A change to an accepted contract, blueprint schema or gate starts an impact analysis (section 1.8a, rule 2). Evidence whose inputs changed is produced again at the new SHA; all other evidence is carried.
- Any factory change after the GEN reveal (SFS-W5-04) returns SFS-W5-01..04 to evidence production at the new SHA (section 1.8.7).
- A re-bind that finds drift of a frozen platform surface stops acceptance of the tasks that use that surface until its owner has settled it. Then only those surfaces are bound again.
- A refusal or delay by an external owner (ARCH-FREEZE, INTELLIGENCE-X, SEF-X, ECAP) blocks exactly the results that need it (section 1.8b); implementation continues, no substitute is built and no condition is waived.
- An unsigned Operator decision blocks acceptance of the tasks that name it, not the other tasks. A reserved decision against an optional use (for example demonstration use under OD-SFX-R2-04) is a complete outcome.
- A lost or exposed GEN set stops SFS-W0-03 and with it the implementation tasks of W1..W4 (before custody is accepted), or SFS-W5-04 (after it), until the Operator decides.

### 3.4 Adoption

After the Operator merges this revision, one goal is opened from it with the goal tooling; a goal that already runs on this specification adopts it with `igx_goal spec-sync` instead. Delivered work and evidence are kept. No unrun test, unmerged change or open decision is recorded as successful. The start order of the Operator of 2026-12-26 is recorded in [OD-SFX-22](../qualification/scenario_factory_x/operator_decisions/OD-SFX-22.md).

### 3.5 Operator and owner actions, grouped

Usability rounds, the PF-3 walkthrough and other work of outsiders are no Operator actions ([OD-SFX-26](../qualification/scenario_factory_x/operator_decisions/OD-SFX-26.md)). Every action below needs a human or an external owner; an agent prepares it and never performs, simulates or assumes it. The decision register states which are open.

| Group | Action | Needed for |
|---|---|---|
| 1. As early as possible | PF-4: custody of the GEN set outside agent workspaces and integrity re-confirmed by an entitled owner (SFS-W0-03). **First action: no factory code starts before it** | start of every implementation task of W1..W4; GATE-SFX-ENTRY |
| 2. Before the real runs | OD-SFX-07 targets, OD-SFX-08 inclusion of REF-2 and REF-3, OD-SFX-R2-01 autonomy envelope | acceptance of the tasks that name them |
| 2. Before the real runs | OD-SEF-R2, OD-SEF-04, OD-SEF-07 or its successor (SEF-X owner) | GATE-SEF-CONSUME; delegated submission |
| 2. Before the real runs | Human approvals and the HO-2 submit | SFS-W2-12, SFS-W3-05, W5 |
| 2. Before the real runs | Choice of the provider of the isolated sandbox, its account, cost and key (OD-SFX-31) | acceptance of SFS-W2-06; SFS-W2-12, SFS-W3-05, W5 |
| 3. Before certification | OD-ECAP-16 (ECAP owner and Operator) | SFS-W5-08 |
| 4. Closure | OD-SFX-11 | SFS-W6-01 |
| Outside SFX | OD-SFX-13 owner of per-scenario production admission | production admission only |

---

## Part IV – Final acceptance

SCENARIO-FACTORY-X is CLOSED only when the seven closure criteria of the roadmap (section 11) hold at the closure SHA and SFS-W6-01 records the closure decision. This specification adds no closure condition.

### 4.1 Closure criteria

| # | Condition | Source | Proving task(s) |
|---|---|---|---|
| N1 | Every applicable requirement of the trace is met with evidence at a pinned SHA; REQ-SFX-053 is not applicable (F-03). | RM 11 (1) | SFS-W5-08 (replay), SFS-W6-01; Appendix A |
| N2 | GATE-SFX-FULL is green: full REF-1 with three-way matching, REF-2, REF-3 and GEN end to end in `AGENTIC_ENGINEERING`; HO-1..HO-7 green; network restriction proven. | RM 11 (2), 3.2 | SFS-W5-01..04, SFS-W5-08 |
| N3 | Bounded autonomy is demonstrated, with grant evidence of no handoff bypass; the R1 and R2 traceability replay is green with 0 unmapped critical requirements. | RM 11 (3) | SFS-W3-03, SFS-W3-05, SFS-W5-08 |
| N4 | ECAP re-bind per post-freeze wave and IIAC activation per stage are recorded, including the ACT-N11 re-bind; C-ECAP-01 is resolved by OD-ECAP-16. | RM 11 (4) | SFS-W5-08, SFS-W6-01, through the consolidated binding record that names every wave (section 1.8) |
| N5 | Evidence is published and the SHA ladder is complete including the closure rungs (test execution, audit, certification, evidence publication, formal closure, final remote head); the changed-since audit shows no new violation, an unchanged manifest and no new authority. | RM 11 (5) | SFS-W5-08, SFS-W6-01 |
| N6 | Independent product certification by a distinct verifier on exact-SHA audit manifests covering doors, service, contracts, persistence, handoff, gates, parity and generalization, with the certification text below. | RM 11 (6) | SFS-W5-08 |
| N7 | Operator closure OD-SFX-11 is signed, the platform roadmap row is updated and the closure statement is published. | RM 11 (7) | SFS-W6-01 |

Certification text: `SCENARIO-FACTORY-X — CLOSED — INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION) — PUBLISHED`.

### 4.2 Accompanying statement (not a condition)

Closure states no production admission and certifies no generated scenario for production. The preserved findings F-GOV-01 and `G6_GOVERNANCE_VERDICT = NONCOMPLIANT` and the open LOW findings F-R1-01 and F-ATTR-01 keep their recorded state and are reported with the closure.

### 4.3 Audit checks within SFS-W5-08

| # | Check | Roadmap requirement already binding | Proving task(s) |
|---|---|---|---|
| A1 | Scaffold-only runs are not counted anywhere in the GATE-SFX-FULL evidence. | RM 2.3, 3.2 | SFS-W5-01..04 |
| A2 | Every reference run has separate code and business verdicts. | RM 6 | SFS-W2-07, SFS-W5-01..03 |
| A3 | The certifier, the GEN evaluator and the GEN author did not implement the factory. | RM 8.2, 11 | SFS-W5-04, SFS-W5-08 |
| A4 | Parity of Studio API, CLI, MCP and web is proven at 100%. | RM 2.4, 8.2 | SFS-W4-01, SFS-W4-02 |
| A5 | No measured value is reported without a run artifact at a pinned SHA. | RM 8.2 | SFS-W5-06 |
| A6 | The hard invariants of H11 hold over all qualification evidence. | RM 8.1 | SFS-W2-10, SFS-W3-04 |
| A7 | Every counted agentic run executed generated code in the attested sandbox and used a live language model; each run record names both. | OD-SFX-31 | SFS-W2-06, SFS-W2-12, SFS-W5-01..04 |

---

## Part V – Template use

This document follows the structure of the ARCH-FREEZE delivery specification: Part I frame, Part II stage and task blocks parsed by the goal tooling (`#### <ID> <Name>` headings; single-line `- **Depends:**` and `- **Acceptance:**` fields), Part III graph, Part IV final acceptance, appendices with requirement and historical-package matrices. A later revision changes tasks only by editing their blocks; a removed task keeps its heading with `WITHDRAWN` and the deciding reference, and nothing depends on it.

---

## Appendix A – Requirement → task matrices

Every requirement row of the trace maps to the tasks of its canonical units. The trace stays canonical for the requirement text, contracts and delivery state.

### A.1 R1 requirements

| ID | Product result or classification | Canonical units | Task(s) |
|---|---|---|---|
| REQ-SFX-001 | Subsystem 1: Scenario Studio (business front door: Studio API v1 and SPA in the Tier-3 host) | SFX-U03, SFX-U14, SFX-U17 | SFS-W1-03, SFS-W2-09, SFS-W4-02 |
| REQ-SFX-002 | Subsystem 2: Discovery (adaptive interview agent, STAGING lifecycle, LAB via NexusLoop) | SFX-U01, SFX-U05 | SFS-W1-01, SFS-W1-05 |
| REQ-SFX-003 | Subsystem 3: Specification (spec author plus deterministic validator) | SFX-U01, SFX-U05 | SFS-W1-01, SFS-W1-05 |
| REQ-SFX-004 | Subsystem 4: Capability Resolution (deterministic resolver over the federated catalog and UCA gap classes) | SFX-U01, SFX-U06 | SFS-W1-01, SFS-W1-06 |
| REQ-SFX-005 | Subsystem 5: Blueprint (composer, versioning and semantic diff) | SFX-U01, SFX-U06 | SFS-W1-01, SFS-W1-06 |
| REQ-SFX-006 | Subsystem 6: Profile Composition (L2 profile: LAB, fixture adapters, egress deny) | SFX-U06 | SFS-W1-06 |
| REQ-SFX-007 | Subsystem 7: Integration Setup (assistant using secret references only) | SFX-U01, SFX-U06 | SFS-W1-01, SFS-W1-06 |
| REQ-SFX-008 | Subsystem 8: SEF-X orchestration (engineering handoff through EngineeringHandoffPort) | SFX-U01, SFX-U08, SFX-U09, SFX-U13 | SFS-W1-01, SFS-W2-03, SFS-W2-04, SFS-W2-08 |
| REQ-SFX-009 | Subsystem 9: Testing/Evaluation (test planner and runner adapter over EvalRunner, proof runner and conformance) | SFX-U01, SFX-U07, SFX-U11, SFX-U12 | SFS-W1-01, SFS-W2-02, SFS-W2-06, SFS-W2-07 |
| REQ-SFX-010 | Subsystem 10: Canonical execution (all runs through execute_scenario_task and the Intergrax Runtime; no SFX execution path) | SFX-U05, SFX-U11, SFX-U19, SFX-U29, SFX-U30, SFX-U31 | SFS-W1-05, SFS-W2-06, SFS-W2-12, SFS-W5-01, SFS-W5-02, SFS-W5-03 |
| REQ-SFX-011 | Subsystem 11: Reporting/ROI (run reporter over the evidence read port and value model) | SFX-U01, SFX-U18, SFX-U26 | SFS-W1-01, SFS-W2-11, SFS-W4-04 |
| REQ-SFX-012 | Subsystem 12: Catalog/lifecycle/reuse (catalog sidecar, lifecycle record, reuse and clone) | SFX-U01, SFX-U02, SFX-U27 | SFS-W1-01, SFS-W1-02, SFS-W4-05 |
| REQ-SFX-013 | Lifecycle step Describe (free-text problem entry, optional document upload) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-014 | Lifecycle step Discover (adaptive interview with progressive disclosure) | SFX-U05, SFX-U17 | SFS-W1-05, SFS-W4-02 |
| REQ-SFX-015 | Lifecycle step Understand (editable understanding summary) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-016 | Lifecycle step Design (read-only visual blueprint canvas edited through forms) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-017 | Lifecycle step Configure (profile and integration inspector with secret placeholders only) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-018 | Lifecycle step Approve (HITL approval request and approval inbox) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-019 | Lifecycle step Build (build progress for the engineering handoff) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-020 | Lifecycle step Test (sandbox test with the dataset) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-021 | Lifecycle step Run (run results) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-022 | Lifecycle step Present (business report and ROI) | SFX-U17 | SFS-W4-02 |
| REQ-SFX-023 | Lifecycle step Improve (new blueprint version with diff) | SFX-U06, SFX-U17 | SFS-W1-06, SFS-W4-02 |
| REQ-SFX-024 | Canonical docs first (roadmap registration, SSOT plan, capability pair and dossier before any implementation) | SFX-U37 | SFS-W6-01 |
| REQ-SFX-025 | Studio front end with pilot refinement | SFX-U17, SFX-U33, SFX-U38 | SFS-W4-02, SFS-W5-05, SFS-W0-01 |
| REQ-SFX-026 | IDE toolkit with Studio parity (isolated product component per D1: `sfx` CLI offline, MCP live, explicitly installed extension; same contracts, authorization and artifacts as the Studio). Earlier wording named agent-env rule, skills and agents | SFX-U16, SFX-U28 | SFS-W4-01, SFS-W4-06 |
| REQ-SFX-027 | Safety: tenant isolation of every SFX record and door | SFX-U02, SFX-U15 | SFS-W1-02, SFS-W2-10 |
| REQ-SFX-028 | Safety: policy enforcement through one authorization path (PolicyEngine) | SFX-U15, SFX-U16 | SFS-W2-10, SFS-W4-01 |
| REQ-SFX-029 | Safety: prompt-injection resistance in discovery, uploads and RAG | SFX-U15 | SFS-W2-10 |
| REQ-SFX-030 | Safety: secrets handled by reference only; zero secret values in artifacts | SFX-U06, SFX-U15 | SFS-W1-06, SFS-W2-10 |
| REQ-SFX-031 | Safety: bounded execution (L2 profile budgets, egress deny, fail-closed isolation) | SFX-U06, SFX-U10, SFX-U13, SFX-U15 | SFS-W1-06, SFS-W2-05, SFS-W2-08, SFS-W2-10 |
| REQ-SFX-032 | Safety: safe retries (idempotency, DLQ, no silent retries) | SFX-U09, SFX-U15 | SFS-W2-04, SFS-W2-10 |
| REQ-SFX-033 | Safety: artifact provenance (canonical digests, immutable versions, evidence refs) | SFX-U01, SFX-U02, SFX-U18 | SFS-W1-01, SFS-W1-02, SFS-W2-11 |
| REQ-SFX-034 | Safety: cost budgets with budget-cap adherence | SFX-U06, SFX-U15, SFX-U34 | SFS-W1-06, SFS-W2-10, SFS-W5-06 |
| REQ-SFX-035 | Safety: generated is not certified (SFX-INV-01; states end at SANDBOX_CERTIFIED / ADMISSION_DOSSIER_READY) | SFX-U10, SFX-U27, SFX-U36 | SFS-W2-05, SFS-W4-05, SFS-W5-08 |
| REQ-SFX-036 | Reference scenario REF-1: invoice automation. Full qualification (SFX-U29): end to end in both engineering modes with three-way matching; assisted POC (SFX-U19): two-way suffices (D3) | SFX-U19, SFX-U29 | SFS-W2-12, SFS-W5-01 |
| REQ-SFX-037 | Reference scenario REF-2: API-to-API workflow, end to end in both engineering modes (subject to OD-SFX-08) | SFX-U30 | SFS-W5-02 |
| REQ-SFX-038 | Reference scenario REF-3: RAG decision support with HITL, end to end in both engineering modes (subject to OD-SFX-08) | SFX-U31 | SFS-W5-03 |
| REQ-SFX-039 | Performance framework M-1..M-9 measured at SHA with run artifacts | SFX-U34 | SFS-W5-06 |
| REQ-SFX-040 | No duplicate mechanism (no second engine, governance authority, ToolRuntime, registry or audit mechanism) | SFX-U36 | SFS-W5-08 |
| REQ-SFX-041 | Two engineering modes (DETERMINISTIC_SCAFFOLD and AGENTIC_ENGINEERING) behind one EngineeringHandoffPort | SFX-U08, SFX-U13 | SFS-W2-03, SFS-W2-08 |
| REQ-SFX-042 | Certifiable engineering handoff HO-1..HO-7 | SFX-U13, SFX-U19, SFX-U29, SFX-U30, SFX-U31 | SFS-W2-08, SFS-W2-12, SFS-W5-01, SFS-W5-02, SFS-W5-03 |
| REQ-SFX-043 | Durable versioned lifecycle on existing owners (Collaborative Work, Session, Long-running, Evidence, DecisionBinding) | SFX-U02, SFX-U09, SFX-U14 | SFS-W1-02, SFS-W2-04, SFS-W2-09 |
| REQ-SFX-044 | No frozen-manifest change (catalog sidecar; ApplicationManifest unchanged) | SFX-U27, SFX-U36 | SFS-W4-05, SFS-W5-08 |
| REQ-SFX-045 | Parity contract PC-1..PC-6 across Studio, CLI and MCP | SFX-U01, SFX-U16, SFX-U17 | SFS-W1-01, SFS-W4-01, SFS-W4-02 |
| REQ-SFX-046 | Generalization test (sealed GEN set, no tuning on GEN, metrics G-1..G-5) | SFX-U32 | SFS-W5-04 |
| REQ-SFX-047 | Generated-code SAST (semgrep, ruff S rules) | SFX-U10 | SFS-W2-05 |
| REQ-SFX-048 | Dependency scanning and dependency allowlist (pip-audit, npm audit, web lockfile) | SFX-U10, SFX-U17 | SFS-W2-05, SFS-W4-02 |
| REQ-SFX-049 | Workspace isolation (scaffold writes confined; SEF WorkspaceLease evidence on the agentic path) | SFX-U10, SFX-U13 | SFS-W2-05, SFS-W2-08 |
| REQ-SFX-050 | Network restriction (L2 egress deny; SEF egress enforcement on the agentic path, C-SEF-02) | SFX-U10, SFX-U13 | SFS-W2-05, SFS-W2-08 |
| REQ-SFX-051 | Safe tools and no self-escalation by generated code | SFX-U10, SFX-U14 | SFS-W2-05, SFS-W2-09 |
| REQ-SFX-052 | Product certification separated from scenario admission | SFX-U27, SFX-U36 | SFS-W4-05, SFS-W5-08 |
| REQ-SFX-053 | PROCEDURAL, traceability only: not an active functional product requirement of SFX (F-03). Historical safe publication procedure (ls-remote check, explicit refspec without -u, upstream check, headRefOid check, no main-checkout writes) in every wave; source MP §15.3 (`HISTORICAL`); owner Layer A (roadmap §12.1); open findings LA-SFX-01..03 | SFX-U37 | SFS-W6-01 (procedural only; not an active product requirement, F-03) |
| REQ-SFX-054 | Semantic gate assessment (SCENARIO-GATE as programme gate; admission mechanisms traced; GAP-15/16) | SFX-U27 | SFS-W4-05 |

### A.2 R2 requirements

| ID | Product result | Canonical units | Task(s) |
|---|---|---|---|
| REQ-R2-001 | Three execution modes (manual, assisted, bounded autonomous) | SFX-U03, SFX-U19, SFX-U23, SFX-U25 | SFS-W1-03, SFS-W2-12, SFS-W3-04, SFS-W3-05 |
| REQ-R2-002 | MissionRecord durable lifecycle | SFX-U02 | SFS-W1-02 |
| REQ-R2-003 | AutonomyEnvelope with budgets and stop rules | SFX-U21 | SFS-W3-02 |
| REQ-R2-004 | Business goal and outcome acceptance fail-closed | SFX-U01, SFX-U05 | SFS-W1-01, SFS-W1-05 |
| REQ-R2-005 | SourceIntakeManifest with classification | SFX-U04 | SFS-W1-04 |
| REQ-R2-006 | CandidateIteration append-only lineage | SFX-U02, SFX-U20 | SFS-W1-02, SFS-W3-01 |
| REQ-R2-007 | ScenarioEvaluationVerdict separates business vs code pass | SFX-U12 | SFS-W2-07 |
| REQ-R2-008 | Mission driver within grant only | SFX-U23 | SFS-W3-04 |
| REQ-R2-009 | Champion selection non-regressing security | SFX-U20 | SFS-W3-01 |
| REQ-R2-010 | Studio mission cockpit + parity | SFX-U16, SFX-U24 | SFS-W4-01, SFS-W4-03 |
| REQ-R2-011 | SEF derived submit under signed grant | SFX-U22, SFX-U36 | SFS-W3-03, SFS-W5-08 |
| REQ-R2-012 | HO-2 human path until grant OD | SFX-U13 | SFS-W2-08 |
| REQ-R2-013 | REF-1 autonomous loop with oracles | SFX-U19, SFX-U25, SFX-U29 | SFS-W2-12, SFS-W3-05, SFS-W5-01 |
| REQ-R2-014 | AUTO metrics recorded per MS rules | SFX-U34 | SFS-W5-06 |
| REQ-R2-015 | Commercial delivery package view | SFX-U26 | SFS-W4-04 |
| REQ-R2-016 | No production authority from mission closure | SFX-U27, SFX-U36 | SFS-W4-05, SFS-W5-08 |
| REQ-R2-017 | Adversarial mission/grant suite | SFX-U15, SFX-U23 | SFS-W2-10, SFS-W3-04 |
| REQ-R2-018 | Customer self-service documented only; no impl auth | SFX-U26 | SFS-W4-04 (documentation only) |

### A.3 Contract designs

| Contract | Name | Implementing task | Requirements (derived) |
|---|---|---|---|
| SFX-CON-01 | `BusinessProblemStatement` | SFS-W1-01 | SFX-002, SFX-013, SFX-029, R2-004 |
| SFX-CON-02 | `DiscoveryRecord` | SFS-W1-01 | SFX-002, SFX-014, SFX-015, SFX-029 |
| SFX-CON-03 | `BusinessScenarioSpecification` | SFS-W1-01 | SFX-003, SFX-015, R2-004 |
| SFX-CON-04 | `CapabilityResolutionReport` | SFS-W1-01 | SFX-004 |
| SFX-CON-05 | `ScenarioBlueprint` | SFS-W1-01 | SFX-005, SFX-006, SFX-016, SFX-023, SFX-031, SFX-034, SFX-050 |
| SFX-CON-06 | `IntegrationSetupPlan` | SFS-W1-01 | SFX-007, SFX-017, SFX-030 |
| SFX-CON-07 | `ScenarioTestPlan` | SFS-W1-01 | SFX-009, SFX-020, SFX-031, SFX-036, SFX-037, SFX-038 |
| SFX-CON-08 | `EngineeringHandoffRequest` | SFS-W1-01 | SFX-008, SFX-019, SFX-041, SFX-042, R2-011, R2-012 |
| SFX-CON-09 | `ScenarioRunReport` | SFS-W1-01 | SFX-010, SFX-011, SFX-021, SFX-022, SFX-034, SFX-036, SFX-037, SFX-038, SFX-039, SFX-046 |
| SFX-CON-10 | `ScenarioValueReport` | SFS-W1-01 | SFX-011, SFX-022, SFX-039 |
| SFX-CON-11 | `ScenarioCatalogEntry` | SFS-W1-01 | SFX-012, SFX-044 |
| SFX-CON-12 | `SfxSessionState` | SFS-W1-01 | SFX-002, SFX-043 |
| SFX-CON-13 | `ScenarioApprovalRef` | SFS-W1-01 | SFX-018, SFX-043 |
| SFX-CON-14 | `ScenarioLifecycleRecord` | SFS-W1-01 | SFX-012, SFX-023, SFX-035, SFX-043 |
| SFX-CON-15 | `EngineeringJobRecord` | SFS-W1-01 | SFX-008, SFX-019, SFX-032, SFX-042, SFX-049 |
| SFX-CON-16 | `ScenarioQualificationRecord` | SFS-W1-01 | SFX-009, SFX-035, SFX-036, SFX-037, SFX-038, SFX-046, SFX-047, SFX-048, SFX-049, SFX-050, SFX-051 |
| SFX-CON-17 | `ScenarioAdmissionDossier` | SFS-W1-01 | SFX-035, SFX-052, SFX-054, R2-016 |
| CON-R2-01 | `MissionRecord` | SFS-W1-02 | R2-002, R2-010 |
| CON-R2-02 | `AutonomyEnvelope` | SFS-W3-02 | R2-001, R2-003, R2-008, R2-017 |
| CON-R2-03 | `SourceIntakeManifest` | SFS-W1-04 | R2-005 |
| CON-R2-04 | `CandidateIteration` | SFS-W1-02 | R2-002, R2-006 |
| CON-R2-05 | `ScenarioEvaluationVerdict` | SFS-W2-07 | R2-007, R2-013 |
| CON-R2-06 | `CandidateComparison` | SFS-W3-01 | R2-009 |

### A.4 Architecture decision records

Accepted as a set by SFS-W0-05.

| ADR | Topic | Requirements (derived) |
|---|---|---|
| [ADR-SFX-001](../../technical/adr/entries/2026-11-12/ADR-SFX-001.md) | Placement and ownership (Option B); ECAP §16 question | REQ-SFX-040 |
| [ADR-SFX-002](../../technical/adr/entries/2026-11-12/ADR-SFX-002.md) | Contracts, canonicalization, workspace location, persistence mapping | REQ-SFX-033, REQ-SFX-043, REQ-SFX-045 |
| [ADR-SFX-003](../../technical/adr/entries/2026-11-12/ADR-SFX-003.md) | Studio stack, authentication, hosting | REQ-SFX-001, REQ-SFX-025 |
| [ADR-SFX-004](../../technical/adr/entries/2026-11-12/ADR-SFX-004.md) | IDE toolkit, CLI and MCP surface; parity | REQ-SFX-026, REQ-SFX-045 |
| [ADR-SFX-005](../../technical/adr/entries/2026-11-12/ADR-SFX-005.md) | Catalog sidecar; ApplicationManifest unchanged | REQ-SFX-012, REQ-SFX-044 |
| [ADR-SFX-006](../../technical/adr/entries/2026-11-12/ADR-SFX-006.md) | Authority levels, engineering modes, certification and admission | REQ-SFX-035, REQ-SFX-041, REQ-SFX-052, REQ-SFX-054 |

## Appendix B – Historical package and gate → task matrices

### B.1 Historical IDs

Disposition as recorded in the source register (section 3), which stays canonical for the notes.

| Historical ID | Disposition | Canonical successor | Task(s) |
|---|---|---|---|
| SFX-P0-01 | DELIVERED_DOCUMENTATION | none | none (documentation delivered) |
| SFX-P0-02 | DELIVERED_DOCUMENTATION | none | none (documentation delivered) |
| SFX-P0-03 | DELIVERED_DOCUMENTATION | none | none (documentation delivered) |
| SFX-P1-01 | DELIVERED_DOCUMENTATION | none | none (documentation delivered) |
| SFX-P1-02 | DELIVERED_DOCUMENTATION | none | none (documentation delivered) |
| SFX-P1-03 | DELIVERED_DOCUMENTATION | none | SFS-W0-02 (re-pin) |
| SFX-P2-01 | DELIVERED_DOCUMENTATION | none | SFS-W0-05 (acceptance) |
| SFX-P2-02 | DELIVERED_DOCUMENTATION | SFX-U01 | SFS-W1-01 |
| SFX-P3-01 | DELIVERED_DOCUMENTATION | SFX-U38 | SFS-W0-01 |
| SFX-P3-02 | DELIVERED_DOCUMENTATION | SFX-U32 | SFS-W0-03 (custody), SFS-W5-04 |
| SFX-P4-A01 | DELIVERED_DOCUMENTATION | SFX-U28 | SFS-W0-04 (walkthrough of v0), SFS-W4-06 |
| SFX-P4-A02 | DELIVERED_DOCUMENTATION | SFX-U28 | SFS-W4-06 |
| SFX-P4-B01 | SUPERSEDED_BY_D1 | SFX-U28 | SFS-W4-06 |
| SFX-P4-B02 | SUPERSEDED_BY_D1 | SFX-U28 | SFS-W4-06 |
| SFX-P5-01 | CONSOLIDATED | SFX-U01 | SFS-W1-01 |
| SFX-P5-02 | CONSOLIDATED | SFX-U01 | SFS-W1-01 |
| SFX-P5-03 | CONSOLIDATED | SFX-U01 | SFS-W1-01 |
| SFX-P5-04 | CONSOLIDATED | SFX-U01 | SFS-W1-01 |
| SFX-P5-05 | CONSOLIDATED | SFX-U02 | SFS-W1-02 |
| SFX-P5-06 | CONSOLIDATED | SFX-U03 | SFS-W1-03 |
| SFX-P5-07 | CONSOLIDATED | SFX-U03 | SFS-W1-03 |
| SFX-P6-01 | CONSOLIDATED | SFX-U05 | SFS-W1-05 |
| SFX-P6-02 | CONSOLIDATED | SFX-U05 | SFS-W1-05 |
| SFX-P6-03 | SPLIT | SFX-U02, SFX-U14 | SFS-W1-02, SFS-W2-09 |
| SFX-P7-01 | CONSOLIDATED | SFX-U06 | SFS-W1-06 |
| SFX-P7-02 | CONSOLIDATED | SFX-U06 | SFS-W1-06 |
| SFX-P7-03 | CONSOLIDATED | SFX-U06 | SFS-W1-06 |
| SFX-P7-04 | CONSOLIDATED | SFX-U06 | SFS-W1-06 |
| SFX-P8-01 | CONSOLIDATED | SFX-U08 | SFS-W2-03 |
| SFX-P8-02 | SUCCESSOR | SFX-U09 | SFS-W2-04 |
| SFX-P8-03 | CONSOLIDATED | SFX-U13 | SFS-W2-08 |
| SFX-P9-01 | SPLIT | SFX-U07, SFX-U11, SFX-U12 | SFS-W2-02, SFS-W2-06, SFS-W2-07 |
| SFX-P9-02 | CONSOLIDATED | SFX-U10 | SFS-W2-05 |
| SFX-P9-03 | SPLIT | SFX-U10, SFX-U17 | SFS-W2-05, SFS-W4-02 |
| SFX-P9-04 | SPLIT | SFX-U10, SFX-U13 | SFS-W2-05, SFS-W2-08 |
| SFX-P9-05 | CONSOLIDATED | SFX-U15 | SFS-W2-10 |
| SFX-P10-01 | CONSOLIDATED | SFX-U14 | SFS-W2-09 |
| SFX-P10-02 | CONSOLIDATED | SFX-U14 | SFS-W2-09 |
| SFX-P10-03 | SUCCESSOR | SFX-U16 | SFS-W4-01 |
| SFX-P10-04 | CONSOLIDATED | SFX-U17 | SFS-W4-02 |
| SFX-P10-05 | CONSOLIDATED | SFX-U17 | SFS-W4-02 |
| SFX-P10-06 | CONSOLIDATED | SFX-U17 | SFS-W4-02 |
| SFX-P10-07 | CONSOLIDATED | SFX-U17 | SFS-W4-02 |
| SFX-P10-08 | CONSOLIDATED | SFX-U28 | SFS-W4-06 |
| SFX-P11-01 | CONSOLIDATED | SFX-U18 | SFS-W2-11 |
| SFX-P11-02 | CONSOLIDATED | SFX-U26 | SFS-W4-04 |
| SFX-P11-03 | CONSOLIDATED | SFX-U27 | SFS-W4-05 |
| SFX-P11-04 | CONSOLIDATED | SFX-U27 | SFS-W4-05 |
| SFX-P12-01 | SPLIT | SFX-U19, SFX-U29 | SFS-W2-12, SFS-W5-01 |
| SFX-P12-02 | CONSOLIDATED | SFX-U30 | SFS-W5-02 |
| SFX-P12-03 | CONSOLIDATED | SFX-U31 | SFS-W5-03 |
| SFX-P12-04 | CONSOLIDATED | SFX-U32 | SFS-W5-04 |
| SFX-P12-05 | CONSOLIDATED | SFX-U33 | SFS-W5-05 |
| SFX-P12-06 | CONSOLIDATED | SFX-U34 | SFS-W5-06 |
| SFX-P13-01 | CONSOLIDATED | SFX-U37 | SFS-W6-01 |
| SFX-P13-02 | CONSOLIDATED | SFX-U36 | SFS-W5-08 |
| SFX-P13-03 | CONSOLIDATED | SFX-U36 | SFS-W5-08 |
| SFX-P13-04 | CONSOLIDATED | SFX-U37 | SFS-W6-01 |
| R2-W3-01 | SPLIT | SFX-U01, SFX-U05 | SFS-W1-01, SFS-W1-05 |
| R2-W3-02 | SUCCESSOR | SFX-U04 | SFS-W1-04 |
| R2-W3-03 | CONSOLIDATED | SFX-U21 | SFS-W3-02 |
| R2-W3-04 | CONSOLIDATED | SFX-U02 | SFS-W1-02 |
| R2-W3-05 | SPLIT | SFX-U03, SFX-U21 | SFS-W1-03, SFS-W3-02 |
| R2-W4-01 | CONSOLIDATED | SFX-U05 | SFS-W1-05 |
| R2-W4-02 | CONSOLIDATED | SFX-U07 | SFS-W2-02 |
| R2-W4-03 | CONSOLIDATED | SFX-U06 | SFS-W1-06 |
| R2-W4-04 | CONSOLIDATED | SFX-U08 | SFS-W2-03 |
| R2-W4-05 | CONSOLIDATED | SFX-U20 | SFS-W3-01 |
| R2-W4-06 | CONSOLIDATED | SFX-U13 | SFS-W2-08 |
| R2-W4-07 | CONSOLIDATED | SFX-U22 | SFS-W3-03 |
| R2-W4-08 | CONSOLIDATED | SFX-U13 | SFS-W2-08 |
| R2-W5-01 | CONSOLIDATED | SFX-U12 | SFS-W2-07 |
| R2-W5-02 | CONSOLIDATED | SFX-U20 | SFS-W3-01 |
| R2-W5-03 | CONSOLIDATED | SFX-U23 | SFS-W3-04 |
| R2-W5-04 | CONSOLIDATED | SFX-U24 | SFS-W4-03 |
| R2-W5-05 | CONSOLIDATED | SFX-U17 | SFS-W4-02 |
| R2-W5-06 | SPLIT | SFX-U15, SFX-U23 | SFS-W2-10, SFS-W3-04 |
| R2-W5-07 | CONSOLIDATED | SFX-U24 | SFS-W4-03 |
| R2-W6-01 | CONSOLIDATED | SFX-U20 | SFS-W3-01 |
| R2-W6-02 | CONSOLIDATED | SFX-U26 | SFS-W4-04 |
| R2-W6-03 | CONSOLIDATED | SFX-U18 | SFS-W2-11 |
| R2-W6-04 | CONSOLIDATED | SFX-U18 | SFS-W2-11 |
| R2-W6-05 | CONSOLIDATED | SFX-U26 | SFS-W4-04 |
| R2-W7-01 | SPLIT | SFX-U19, SFX-U25 | SFS-W2-12, SFS-W3-05 |
| R2-W7-02 | CONSOLIDATED | SFX-U30 | SFS-W5-02 |
| R2-W7-03 | CONSOLIDATED | SFX-U31 | SFS-W5-03 |
| R2-W7-04 | CONSOLIDATED | SFX-U32 | SFS-W5-04 |
| R2-W7-05 | CONSOLIDATED | SFX-U33 | SFS-W5-05 |
| R2-W7-06 | SUCCESSOR | SFX-U35 | SFS-W5-07 |
| R2-W7-07 | CONSOLIDATED | SFX-U34 | SFS-W5-06 |
| R2-W8-01 | CONSOLIDATED | SFX-U36 | SFS-W5-08 |
| R2-W8-02 | SPLIT | SFX-U22, SFX-U36 | SFS-W3-03, SFS-W5-08 |
| R2-W8-03 | CONSOLIDATED | SFX-U36 | SFS-W5-08 |
| R2-W8-04 | CONSOLIDATED | SFX-U37 | SFS-W6-01 |
| R2-W8-05 | CONSOLIDATED | SFX-U26 | SFS-W4-04 |

### B.2 Canonical units

| Unit | Task | Reporting wave(s) | Historical IDs |
|---|---|---|---|
| SFX-U01 | SFS-W1-01 | W1, W3 | SFX-P2-02, SFX-P5-01, SFX-P5-02, SFX-P5-03, SFX-P5-04, R2-W3-01 |
| SFX-U02 | SFS-W1-02 | W3, W4 | SFX-P5-05, SFX-P6-03, R2-W3-04 |
| SFX-U03 | SFS-W1-03 | W3 | SFX-P5-06, SFX-P5-07, R2-W3-05 |
| SFX-U04 | SFS-W1-04 | W3 | R2-W3-02 |
| SFX-U05 | SFS-W1-05 | W3, W4 | SFX-P6-01, SFX-P6-02, R2-W3-01, R2-W4-01 |
| SFX-U06 | SFS-W1-06 | W4 | SFX-P7-01, SFX-P7-02, SFX-P7-03, SFX-P7-04, R2-W4-03 |
| SFX-U07 | SFS-W2-02 | W4, W5 | SFX-P9-01, R2-W4-02 |
| SFX-U08 | SFS-W2-03 | W4 | SFX-P8-01, R2-W4-04 |
| SFX-U09 | SFS-W2-04 | W4 | SFX-P8-02 |
| SFX-U10 | SFS-W2-05 | W5 | SFX-P9-02, SFX-P9-03, SFX-P9-04 |
| SFX-U11 | SFS-W2-06 | W5 | SFX-P9-01 |
| SFX-U12 | SFS-W2-07 | W5 | SFX-P9-01, R2-W5-01 |
| SFX-U13 | SFS-W2-08 | W4, W5 | SFX-P8-03, SFX-P9-04, R2-W4-06, R2-W4-08 |
| SFX-U14 | SFS-W2-09 | W4, W5 | SFX-P6-03, SFX-P10-01, SFX-P10-02 |
| SFX-U15 | SFS-W2-10 | W5 | SFX-P9-05, R2-W5-06 |
| SFX-U16 | SFS-W4-01 | W5 | SFX-P10-03 |
| SFX-U17 | SFS-W4-02 | W5 | SFX-P9-03, SFX-P10-04, SFX-P10-05, SFX-P10-06, SFX-P10-07, R2-W5-05 |
| SFX-U18 | SFS-W2-11 | W6 | SFX-P11-01, R2-W6-03, R2-W6-04 |
| SFX-U19 | SFS-W2-12 | W7 | SFX-P12-01, R2-W7-01 |
| SFX-U20 | SFS-W3-01 | W4, W5, W6 | R2-W4-05, R2-W5-02, R2-W6-01 |
| SFX-U21 | SFS-W3-02 | W3 | R2-W3-03, R2-W3-05 |
| SFX-U22 | SFS-W3-03 | W4, W8 | R2-W4-07, R2-W8-02 |
| SFX-U23 | SFS-W3-04 | W5 | R2-W5-03, R2-W5-06 |
| SFX-U24 | SFS-W4-03 | W5 | R2-W5-04, R2-W5-07 |
| SFX-U25 | SFS-W3-05 | W7 | R2-W7-01 |
| SFX-U26 | SFS-W4-04 | W6, W8 | SFX-P11-02, R2-W6-02, R2-W6-05, R2-W8-05 |
| SFX-U27 | SFS-W4-05 | W6 | SFX-P11-03, SFX-P11-04 |
| SFX-U28 | SFS-W4-06 | W2, W3, W5 | SFX-P4-A01, SFX-P4-A02, SFX-P4-B01, SFX-P4-B02, SFX-P10-08 |
| SFX-U29 | SFS-W5-01 | W7 | SFX-P12-01 |
| SFX-U30 | SFS-W5-02 | W7 | SFX-P12-02, R2-W7-02 |
| SFX-U31 | SFS-W5-03 | W7 | SFX-P12-03, R2-W7-03 |
| SFX-U32 | SFS-W5-04 | W2, W7 | SFX-P3-02, SFX-P12-04, R2-W7-04 |
| SFX-U33 | SFS-W5-05 | W7 | SFX-P12-05, R2-W7-05 |
| SFX-U34 | SFS-W5-06 | W7 | SFX-P12-06, R2-W7-07 |
| SFX-U35 | SFS-W5-07 | W7 | R2-W7-06 |
| SFX-U36 | SFS-W5-08 | W8 | SFX-P13-02, SFX-P13-03, R2-W8-01, R2-W8-02, R2-W8-03 |
| SFX-U37 | SFS-W6-01 | W8 | SFX-P13-01, SFX-P13-04, R2-W8-04 |
| SFX-U38 | SFS-W0-01 | W2 | SFX-P3-01 |

### B.3 Gates

| Gate | Condition | Task |
|---|---|---|
| GATE-SFX-ENTRY | ARCH-FREEZE CLOSED | SFS-W0-07 (arch-freeze/AFS-W8-06) |
| GATE-SFX-ENTRY | ADR-SFX-001..006 Accepted (OD-SFX-06) | SFS-W0-05 |
| GATE-SFX-ENTRY | OD-SFX-05, OD-SFX-09, OD-SFX-14 signed | SFS-W0-06 |
| GATE-SFX-ENTRY | Capability inventory re-pinned at `FREEZE_CERTIFICATION_SHA` | SFS-W0-02 |
| GATE-SFX-ENTRY | GEN set sealed; PF-4 settled | SFS-W0-03 |
| GATE-SFX-ENTRY | PF-3 settled | SFS-W0-04 |
| GATE-SFX-ENTRY | Verdict over all conditions | SFS-W0-07 |
| GATE-INTELLIGENCE-CONSUME | Gate record of INTELLIGENCE-X (W9 closure order) | SFS-W0-08 (intergrax-intelligence/IIS-W9-12) |
| GATE-SEF-CONSUME | All conditions of RM section 3.2 | SFS-W2-01 |
| Internal demo gate | Evidence of SFS-W2-11; sandbox packaging only, not factory certification | SFS-W2-11 |
| GATE-SFX-FULL | REF-1, REF-2, REF-3, GEN; HO-1..HO-7; network restriction | SFS-W5-08 |
