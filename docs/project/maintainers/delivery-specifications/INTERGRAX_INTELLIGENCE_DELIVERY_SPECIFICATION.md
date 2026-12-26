# INTERGRAX INTELLIGENCE (INTELLIGENCE-X) Delivery Specification

**Document class:** executive delivery specification (Specification-Driven Development).
**Parent document:** [`INTELLIGENCE_X_ROADMAP.md`](../qualification/intelligence_x/INTELLIGENCE_X_ROADMAP.md) – defines the goal, the scope and the results IX-R01..IX-R11 of the undertaking.
**Canonical role:** this document is the **only** canonical source of detailed execution tasks for INTERGRAX INTELLIGENCE (INTELLIGENCE-X). Any other task list, package list, WBS, DAG or plan is historical or derived; where it disagrees with this document on *what has to be delivered and verified*, this document wins. It does not override the sources listed in 1.4 on architecture, requirements or decisions; it derives tasks from them.
**Spec baseline:** `development` at `c44eadcab` (2026-12-10). The document is state-free: it defines *what* must be true, not *what is currently true*. Current status, evidence and next eligible work live only in the registers of section 1.4.
**Execution order revision (2026-12-26):** one forward flow – implementation first, then one consolidated qualification, publication and closure (1.8a, 1.8b, Part III). It replaces every rule of the earlier revision that made the acceptance of one stage a condition for implementing the next, including the sequencing part of DEC-03 (ENV-QUALIFIED before W2 work). Task IDs, requirements, acceptance criteria, security obligations, gate definitions and the reserved Operator decisions are unchanged.

---

## Part I – Frame

### 1.1 Purpose and use

A reader who receives only this document (plus read access to the repository) must be able to:

1. identify the complete list of tasks that bring INTELLIGENCE-X to formal closure with `GATE-INTELLIGENCE-CONSUME` recorded;
2. execute each task from its definition alone, without reconstructing scope from historical plans or tickets;
3. verify each task, each stage and the whole undertaking against unambiguous criteria.

The document is independent of any tool, model, agent runtime or development orchestration mechanism. It defines outcomes, contracts, dependencies and evidence; it does not define who executes a task, how many executors work, which model is used, or how a change is reviewed and merged. Sections 1.8a and 1.8b fix only the order of implementation, evidence and publication of this undertaking. Agent orchestration **as product behaviour** (goal-directed teams, delegation, handoffs inside an admitted execution) is in scope; orchestration of developer agents is not.

### 1.2 Overarching goal

> **INTELLIGENCE-X = CLOSED.** The platform accepts a business goal together with product-owned acceptance criteria and constraints, and delivers an independently verified result — or an explicit, evidenced non-success — through **one** canonical goal-directed execution mechanism built on the existing Execution Engine, Nexus, ToolRuntime, Governance, Budget, Memory and AHI owners. The behaviour covers goal understanding, planning and replanning, competence and agent selection, collaboration and delegation, authorized tool use, context, recovery, completeness verification, controlled adaptation and experience, budget and resources, and integration with real consumers. It is proved on the sealed W9 held-out population against thresholds locked in W1, certified independently at an exact SHA, and opened to consumers only through `GATE-INTELLIGENCE-CONSUME` (scoped consumer readiness, not unrestricted production admission).

No second Execution Engine, Nexus, scheduler, memory, control plane, budget system or parallel Intelligence layer is created. Intelligence is a logical capability that owns no runtime: it defines how existing mechanisms realize an accepted goal, with one consumption contract and one outcome meaning.

### 1.3 Scope

In scope (all of it is mandatory for `CLOSED`):

| Scope area | Content | Stage(s) |
|---|---|---|
| Ratified architecture and adoption | Three-layer model, capability contract, II-INV-01..12, ownership, documentation integration, cross-program dependency adoption, Foundation acceptance binding | W0 |
| Foundation prerequisite | FOUNDATION-ACCEPTED record and `GATE-II-ENTRY` (ARCH-FREEZE formally closed) | W0 |
| As-built baseline | Inventory, reconciliation, connectivity, duplicate audit, reference workloads, sealed populations, measured baseline, locked thresholds, gap classification (REUSE_VERIFIED / WIRING_REQUIRED / EXTENSION_REQUIRED / NEW_CAPABILITY_REQUIRED) | W1 |
| Execution environment qualification | ENV-QUALIFIED (DEC-03) before any W2+ product result is accepted or published (1.8b) | W1 |
| Goal execution | Goal and criteria contract, goal-to-Execution binding, authorization and budget, progress and completion projection, durable checkpoint, first reference E2E slice | W2 |
| Planning and reasoning | Plan generation, validation and repair, dynamic decomposition, dependency revision, three-plane cognition, non-progress detection | W3 |
| Team collaboration | Capability-based selection, delegation hierarchy, shared context and artifacts, typed handoffs, conflict resolution, replacement, blocker isolation and safe parallelism | W4 |
| Tools, context, resources | Tool selection, composition, result verification, context distribution, evidence-preserving compaction, model routing, aggregate budget | W5 |
| Recovery and verification | Obstacle classification, recovery selection, local correction, global revision, branch continuation, completeness verification, independent evaluation, controlled stop | W6 |
| Adaptation and experience | Verified outcomes into AHI, strategy patterns, experience reuse, optimization recommendations, adaptation governance, experiments with promotion and rollback | W7 |
| Enterprise and consumers | Distributed parallelism, distributed budget, recovery after process loss, tenant isolation, adversarial qualification, Autonomous Work integration, SFX/SEF consumer contract, ARCH-FREEZE impact | W8 |
| Final qualification and consumer readiness | Held-out benchmark, baseline comparison, multi-domain, cost and latency, independent audit, enterprise delta certification, publication, consumer gate, formal closure | W9 |

Source accounting covered by this document (Appendix A, Appendix B): 12 pillars II-01..II-12; 7 operational groups II-OPR-01..07 with 85 atomic obligations; 12 invariants II-INV-01..12; 11 results IX-R01..IX-R11; 69 historical packages II-W0-01..II-W9-08; 14 program acceptance criteria II-AC-01..14; 6 product gates and the procedural milestones of MP section 12; 6 reference workload families; 6 load profiles; 5 environment trial families; 17 failure classes; 12 enterprise safety concerns; 27 additional source requirements X-01..X-27; 11 open items U-01..U-11.

### 1.4 Registers and sources (state lives in registers, not in this document)

| Register / source | Role |
|---|---|
| [`INTEGRAX_INTELLIGENCE.md` (execution register)](../../capabilities/plan/INTEGRAX_INTELLIGENCE.md) | Only place for status, evidence links, blockers and next eligible work; progress counted as formally closed packages out of 69 |
| Operator decision records (OD-INTELLIGENCE-01, OD-II-W0-*, DEC-01..21, R4–R11 acceptances) | Binding decisions; outrank every other source |
| [`INTEGRAX_INTELLIGENCE.md` (architecture, AR v1.1 R3.1)](../../capabilities/architecture/INTEGRAX_INTELLIGENCE.md) | Ratified architecture: pillars, invariants, ownership (AR 7.1), II-OPR-01..07, benchmark (AR 11), gates (AR 12) |
| [`INTELLIGENCE-X-MASTER-PLAN.md`](../../../../governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md) (MP v1.0 R3) | Historical ratified plan: packages, Foundation prerequisites (MP 3.1), acceptance binding (MP 4.1), gates (MP 5), atomic obligations (MP 8.1), milestones (MP 12). Historical developer procedures in it are not product requirements |
| [Roadmap](../qualification/intelligence_x/INTELLIGENCE_X_ROADMAP.md), [requirement trace](../qualification/intelligence_x/INTELLIGENCE_X_REQUIREMENT_TRACE.md), [acceptance criteria](../qualification/intelligence_x/INTELLIGENCE_X_ACCEPTANCE_CRITERIA.md), [source reconciliation](../qualification/intelligence_x/INTELLIGENCE_X_SOURCE_RECONCILIATION.md) | Program goal, full requirement trace, per-package acceptance (positive and negative oracles), reconciliation of open items |

Source hierarchy (unchanged): Operator decisions > AR v1.1 R3.1 > MP v1.0 R3 > roadmap / trace / acceptance criteria > execution register. A conflict between sources is resolved by that order; a conflict that order does not resolve is a reserved Operator decision and stops only the affected task.

Interpretation of source wording: task text copied from the historical sources keeps its words, but "ticket" means a trace or register record, "write-set" means the change scope of the task, and "approval", "delegation" or "push" in a product context means the product's own governance of goals and effects. None of it sets a rule for how development work is organised, staffed, batched or published; that belongs to the Execution Environment.

### 1.5 Exclusions (recorded, never PASS-claimed)

| Exclusion | Reason / owner |
|---|---|
| Development-agent orchestration, executor counts, model choice for development work, publication procedure | Execution Environment; not product behaviour |
| Full Scenario Factory, SEF-X or commercial product builds | Consumers keep their own programs; W8-07 proves the consumer contract with a reference adopter only |
| Unrestricted production admission, live provider credentials and effects | PROD-Q and per-scenario production admission; Path B architecture qualification is not live admission (X-27) |
| New vendors, Docker, production configuration, changes to the environment freeze | Operator-reserved (DEC-07 handled by IIS-W7-07) |
| Amending ratified architecture, Master Roadmap, other roadmaps, gate definitions, frozen contracts | Operator-reserved; a needed change escalates and stops only the affected task |
| Architecture header navigation and status (U-11) | No result or gate depends on it; separate Operator decision |
| ENT-A-PRD-01 CI dependency gap (U-09) | Fixed by its own change outside this program; IIS-W0-05 only consumes the result |
| Parity claims with external harness products | Forbidden without controlled matched evidence (measurement rule 4) |

### 1.6 Invariants and binding contracts (apply to every task)

Architectural invariants (AR section 4; II-W0-03):

| ID | Invariant (meaning) |
|---|---|
| II-INV-01 | Goal First: Accepted objective and criteria govern execution; plans are revisable means. |
| II-INV-02 | Single Execution Authority: Every effectful operation and child execution passes canonical admission. |
| II-INV-03 | Adaptive Planning: Revisions are typed, validated, versioned and evidence-bound; preserve valid work. |
| II-INV-04 | Governed Autonomy: No inferred authorization, privilege escalation or HITL bypass. |
| II-INV-05 | Dynamic Collaboration: Teams may adapt through canonical topology and communication within scope. |
| II-INV-06 | Evidence-Based Decisions: Record structured decisions, references and reasons; untrusted text is not authority. |
| II-INV-07 | Outcome Verification: Success requires acceptance evidence beyond executor declaration. |
| II-INV-08 | Recovery Before Escalation: Attempt appropriate authorized alternatives; never blindly repeat uncertain effects. |
| II-INV-09 | Bounded Intelligence: Enforce time, token, cost, attempts, depth and resource budgets across children. |
| II-INV-10 | Experience Reuse: Use validated, scoped, versioned experience and measure benefit. |
| II-INV-11 | Provider Neutrality: Profile- and policy-driven, replaceable, qualified model/backend selection. |
| II-INV-12 | Single Semantic Ownership: Extend existing owners; no duplicate contracts, stores, validators or control planes. |

Meaning as in requirement trace section 4; the binding text is AR section 4.

Binding contracts:

| ID | Contract |
|---|---|
| B-1 | **Product First.** Every implementation task delivers observable product behaviour on the real runtime path (canonical admission → Execution → NexusPlan / Orchestration → UAEP → ToolRuntime → verification → outcome); a mock-only, document-only or label-only result does not close an implementation task. |
| B-2 | **Existing Code First.** Before adding a type, service or module, the task proves (from IIS-W1-01..07 evidence) that no existing mechanism covers the concern. A missing integration is a WIRING_REQUIRED task in the existing owner, never a reason for a second mechanism. |
| B-3 | **Single Semantic Ownership.** Changes land in the canonical owner of AR 7.1. No second Execution Engine, Nexus, scheduler, memory, control plane, budget ledger, verification authority or parallel Intelligence layer. |
| B-4 | **Tier boundaries.** `intergrax/` imports neither `agents/` nor `applications/`; `agents/` does not import `applications/`. Tier-0..Tier-3 are unchanged. |
| B-5 | **Compatibility.** A change to a frozen contract, schema, provider composition or lifecycle carries an EVOL-X impact classification, versioning/migration and the affected requalification; existing controls are never weakened (II-OPR-07). |
| B-6 | **Evidence.** Closure requires the evidence level the acceptance names (E1 code presence … E7 program closure); exact SHA, commands and exit codes; no weakened or skipped test; no PASS without execution; an unexecuted plan is not a PASS. Reuse of existing evidence follows 1.8a rule 2. |
| B-7 | **Independence.** Qualification verdicts, certification and gate decisions are made by a party other than the producer, in a fresh context, from raw evidence. |
| B-8 | **Measurement protocol.** The eight rules of AR 11.2: oracle per task, four sealed populations, exact-SHA baseline, matched conditions, multiple trials with uncertainty, verified success (not activity) with failures, interventions, cost and time counted, deterministic or blind evaluation, thresholds locked before W9 and never retuned after results. |
| B-9 | **Environment freeze.** Original Windows environment; no Docker, new vendors or production configuration; no secrets in source, argument lists or logs. |
| B-10 | **Production boundary.** Path B qualification is not live admission; PROD-Q, live provider qualification limits and per-scenario production admission are unchanged. |
| B-11 | **Foundation.** The minimum Foundation prerequisites of MP 3.1 hold for every accepted or published stage result; they do not hold back independent preparation or implementation (1.8b). Foundation-affecting changes are reported to IIS-W8-08. |
| B-12 | **Test economy.** The tests a task requires are written together with its implementation; they and the qualification runs are executed in the consolidated qualification (1.8b, phase B). Repository safeguards that apply to every change stay in force. An unchanged, already evidenced behaviour is not re-run (1.8a rule 2). Test selection belongs to the Execution Environment. |

### 1.7 Milestone chain

The chain of MP section 12, each node bound to the task that produces it:

| Milestone | Requires | Produced by |
|---|---|---|
| AUTH-W0 / ENTRY-W0 | external authorized documentation scope | precondition of Stage W0 |
| EXIT-W0 | II-W0-01..06 | IIS-W0-01..IIS-W0-06 |
| FOUNDATION-ACCEPTED | II-W0-06; ARCH-FREEZE formally closed | IIS-W0-07 |
| `GATE-II-ENTRY` | AUTH-W1 (external authorization, precondition), FOUNDATION-ACCEPTED, EXIT-W0 | IIS-W0-08 |
| ENTRY-W1 | EXIT-W0, `GATE-II-ENTRY` | Stage W1 entry |
| EXIT-W1 | II-W1-01..07 | IIS-W1-01..IIS-W1-07 |
| ENV-QUALIFIED | EXIT-W1, II-W0-05 | IIS-W1-08 |
| `GATE-II-ARCH` | EXIT-W0, EXIT-W1 | IIS-W1-09 |
| ENTRY-W2 | ENV-QUALIFIED, `GATE-II-ARCH` | Stage W2 entry |
| EXIT-W2, EXIT-W3 | II-W2-*, II-W3-* and their wave runs | IIS-W2-07, IIS-W3-07 |
| EXIT-W4, `GATE-II-CORE` | EXIT-W2, EXIT-W3, II-W4-* and the W4 wave run | IIS-W4-08 |
| EXIT-W5, EXIT-W6 | II-W5-*, II-W6-* and their wave runs | IIS-W5-08, IIS-W6-09 |
| EXIT-W7, `GATE-II-ADAPTIVE` | EXIT-W5, EXIT-W6, II-W7-*, the W7 wave run, DEC-07 recorded | IIS-W7-08 |
| EXIT-W8, `GATE-II-ENTERPRISE` | II-W8-* and the W8 wave run | IIS-W8-09 |
| AC-01..13-ACCEPTED | II-W9-01..07 | IIS-W9-09 |
| AC-14-INDEPENDENT | II-W9-05, II-W9-06 | IIS-W9-10 |
| GATE-DECISION | AC-01..13-ACCEPTED, AC-14-INDEPENDENT | IIS-W9-11 |
| `GATE-INTELLIGENCE-CONSUME` | GATE-DECISION | IIS-W9-12 |
| AC-14-RECORD, II-W9-08 | AC-14-INDEPENDENT, `GATE-INTELLIGENCE-CONSUME` | IIS-W9-08 |
| EXIT-W9, IX-R11, program closure | AC-14-RECORD, II-W9-01..08 | IIS-W9-13 |

The nodes are evidence and decision records. The `Requires` column orders their acceptance and the formal acceptance of stage results; an ENTRY node admits a stage to accepted and published results and is no condition for preparing or implementing its tasks (1.8b). A node is recorded only on real evidence and, where reserved, by the Operator; an implemented task never makes a node true.

No record is its own prerequisite: the consumer gate does not require IX-R11 to be complete; II-W9-08 is completed by the gate record (acceptance criteria section 8).

### 1.8 Definitions

| Term | Meaning |
|---|---|
| Goal | A bounded business objective admitted through canonical admission with accepted revision, product-owned acceptance criteria, constraints, principal, tenant, autonomy envelope and budget (II-OPR-01). |
| Verified outcome | Completion projected from canonical facts and confirmed by independent verification against the accepted criteria; otherwise an explicit, typed non-success (failure, escalation, wait, cancellation). |
| Consumer | A product, application, Autonomous Work, Scenario Factory or SEF-X that uses Intelligence only through the Universal Intelligence Consumption Contract; no private harness. |
| Package | Historical trace key and acceptance bundle II-Wn-nn (69). Here each package is realized by exactly one SDD task with the same number; the package's acceptance text stays binding. |
| Expected class | The provisional reuse class of a task: **REUSE_VERIFIED** (existing mechanism satisfies the obligation; prove it), **WIRING_REQUIRED** (mechanisms exist but are not connected on the canonical path), **EXTENSION_REQUIRED** (the canonical owner needs an extension), **NEW_CAPABILITY_REQUIRED** (no owner covers it; added inside the canonical owner of AR 7.1, never as a parallel mechanism). The binding class per task is fixed by IIS-W1-07 and may only move with W1 evidence. |
| Populations | Development, tuning, wave qualification and final W9 held-out populations, sealed and versioned by IIS-W1-05; the held-out population is never visible to W2–W8 work. |
| Qualified (stage) | All tasks of the stage accepted with the evidence their acceptance names, the stage's wave-qualification run recorded, and earlier qualified behaviour preserved. |
| Gate record | A decision record by the gate authority (DEC-01: the Operator for every `GATE-II-*`; Operator / authorized certifier for `GATE-INTELLIGENCE-CONSUME`); the gate's evidence owner prepares the dossier. |
| **IMPLEMENTED** | The code, wiring, contracts and required tests of the task exist on the Intelligence integration branch and its functional inputs are integrated; verification is still owed. It is not PASS: it satisfies no Acceptance criterion, FA row, gate or milestone. |
| **VERIFIED** | The evidence the Acceptance and Evidence fields name was really produced, or validly carried forward (1.8a rule 2), for the exact candidate and met the criteria. It is not yet the decision of the accepting authority. |
| **ACCEPTED** | The authority named by the task (B-7; the Operator where reserved) accepted the VERIFIED result. Only ACCEPTED counts as complete for a dependency, a gate, a stage or Part IV. |

### 1.8a Forward-flow rules

**Authority and precedence.** These rules replace the execution ordering and return rules of earlier revisions, of the parent roadmap and of acceptance criteria 7 where they made formal acceptance of one stage a condition for implementing another. Every substantive requirement, gate definition and reserved decision stays. This is a proposed Operator order decision until the Operator merges this revision; that merge accepts the order of work only. It ratifies no candidate SHA, test result, gate, milestone or qualification status. Where a task field or a parent document says "before W2", "entry" or "start of a stage", it means before results of that stage are judged, accepted or published, not before they are prepared or implemented.

1. **One inventory, three states.** Each task is tracked once, as IMPLEMENTED, VERIFIED or ACCEPTED (1.8). The states are never merged: implemented work is not reported as verified, and verified work not as accepted.
2. **Evidence is reused, not repeated.** Evidence is immutable and bound to the SHA and context it was produced in. It counts at another SHA only when the relevant source, transitive inputs, data, dependencies and environment are identical, or a reviewer other than the producer shows equivalence; that confirmation names the target SHA. A new commit, pin, document or acceptance wording by itself requires no new CI run, re-pin or recertification of unchanged behaviour. Where the affected scope cannot be determined, the broader suite runs once on the final candidate.
3. **A defect invalidates only what it touches.** A negative result invalidates the evidence of the affected criteria and their real consumers, and nothing else. It is repaired in the owning mechanism, in one batch with related defects, and re-verified for that scope. No stage reopens and the campaign does not return to an earlier phase. A security defect is never downgraded to save work.
4. **Decisions and protection stay.** Reserved Operator decisions, independence (B-7), security obligations and repository protections apply unchanged. A decision still needed is prepared early and listed once. A missing decision, gate or publication permission is not an implementation dependency; it holds only the result that needs it. No guard, required check or sealed population is bypassed.
5. **No blind repetition, no administrative work.** A failed run is repeated only after its cause changed. No task, record or review round is created per commit, SHA or pull request. A local blocker holds its own task; all independent work continues, and the blocker is reported once with its exact cause.

### 1.8b Execution phases

Phases are modes of work, not tasks, gates or stages.

| Phase | Work | Exit facts (not a separate certification) |
|---|---|---|
| A – Implementation | All remaining implementation of W1–W8 on one Intelligence integration branch | Every implementation task is IMPLEMENTED or has one precisely named blocker |
| B – Consolidated qualification | One integrated candidate on the accepted Foundation; tests, wave runs, audits | Every criterion of W1–W8 is VERIFIED for the candidate; results ACCEPTED and gates recorded in the order of 1.7 |
| C – Publication | The qualified candidate reaches `development` by the permitted path | Published content is the qualified content, or the difference is verified under 1.8a rule 2 |
| D – Final qualification and closure | W9 on the exact candidate, consumer gate, closure | Part IV holds; IIS-W9-13 recorded |

**A.** Start from `development` and existing Intelligence branches, and integrate their unique work once. Write the required tests, runners, inputs and draft dossiers with the code; do not run pytest, full CI, qualification, certification or independent audits, except the repository safeguards that every commit or push must pass. Product changes are not published to `development` in this phase. A mechanism owned by another program (3.2) is consumed through its canonical contract; a needed change is agreed with that owner and is a local blocker for the dependent part only. The following technical limits hold already in phase A:

- no new public type, service or module before IIS-W1-01, IIS-W1-02 and IIS-W1-04 cover the affected area (B-2);
- held-out content stays invisible to all W2–W8 work; sealed populations are created and kept under IIS-W1-05 custody;
- no infrastructure outside the environment freeze is used before DEC-07 (IIS-W7-07).

**B.** Judged acceptance starts after ARCH-FREEZE is formally closed and FOUNDATION-ACCEPTED and `GATE-II-ENTRY` are really recorded. The baseline (IIS-W1-06) is measured at the recorded post-freeze SHA, which contains no Intelligence product change, and thresholds (IIS-W1-07) are locked before any candidate result is measured or seen. The integration branch then takes that baseline and becomes one candidate. All failures are collected first and repaired in batches (1.8a rule 3). Wave, gate, security and Foundation-impact evidence are subsets of one portfolio. ENV-QUALIFIED precedes acceptance of any W2+ result.

**C.** Publication needs formal ARCH-FREEZE closure and a confirmed permitted publication path. It is one publication of the qualified candidate, or a small number of functional packages where the path requires it.

**D.** W9 runs once on the exact published candidate and the untouched held-out population; IIS-W9-01..IIS-W9-13 keep their closure order. No further certification round follows the closure record.

### 1.9 Contract classes (referenced from task blocks)

Timing: the obligations below are unchanged; the evidence that needs an executed test or run is produced in phase B (1.8b).

| Class | Binding contract |
|---|---|
| C-PROD | Product change inside the canonical owner (B-2, B-3); tier boundaries (B-4); targeted unit/contract and integration tests proving the positive and the negative oracle; EVOL-X classification for frozen contracts (B-5); no weakened test. |
| C-WIRE | Integration on the real runtime path: the behaviour is reachable from canonical admission to verified outcome in an end-to-end run (no mock-only proof); every hop keeps canonical identity, tenant, principal, budget and evidence lineage. |
| C-DOC | Documentation: architecture/plan doc pairs consistent; no behavioural claim without evidence; document review is not a behavioural PASS. |
| C-AUD | Read-only audit or independent qualification: independence (B-7); verdict per item; bound to an exact SHA; findings carry severity and owner. |
| C-DEC | Decision record by the deciding authority with options, chosen option, consequence, binding SHA where applicable, and the evidence reviewed. |
| C-RUN | Qualification run at an exact SHA from a clean checkout, using locked W1 methodology; commands, exit codes, raw outputs and digests recorded; failed and unavailable runs reported. |
| C-BENCH | Benchmark under the measurement protocol (B-8) on the permitted population; per-family and aggregate results with sample counts and uncertainty; verified results, quality, cost, time, generalization and human interventions measured. |

### 1.10 Verification classes

Timing: tests, runners and inputs are prepared with the implementation; the runs are executed, and evidence reused, in phase B (1.8a rule 2, 1.8b).

| Class | Required verification and evidence |
|---|---|
| V-PROD | Targeted tests for the changed behaviour green, including the negative oracle; import-boundary, lint and typing checks green; affected-domain regression selected under EVOL-X / ENT-AUDIT-X rules. |
| V-WIRE | End-to-end run record on the canonical path (canonical admission → Execution → NexusPlan / Orchestration → UAEP → ToolRuntime → verification → outcome, with receipts) with lineage identifiers and a negative case. |
| V-DOC | Link check and doc-pair consistency; independent document review record with exact source identity. |
| V-AUD | Audit report with SHA, scope, per-item verdict, independence statement and limitations. |
| V-DEC | Decision record with the fields of C-DEC, discoverable from the execution register. |
| V-RUN | Run record (SHA, commands, exit codes, digests, raw outputs) stored under the program evidence path; reproducible. |
| V-BENCH | Population manifest and digest, custody and access log, per-trial raw evidence, metrics with uncertainty, contamination-negative result. |

### 1.11 Task template (SDD block)

Every task in Part II uses these fields:

| Field | Meaning |
|---|---|
| **ID / Name** | `IIS-<stage>-<nn>` and name; tasks `IIS-Wn-01..` realize historical package `II-Wn-nn` with the same number, further numbers are gate, decision or milestone tasks |
| **Legacy refs** | historical package, milestone and decision IDs |
| **Goal** | outcome the task produces, and its expected class (1.8) |
| **Scope** | what is included; anything not listed is out of the task, plus explicit exclusions |
| **Requirements** | atomic obligations, pillars, invariants, acceptance criteria and reuse/prerequisite conditions to satisfy |
| **Contracts** | contract classes (1.9), canonical owner and binding contracts (1.6) |
| **Depends** | machine scheduling edges. A reference before `soft:` must be ACCEPTED first; only evidence records, gates, the held-out qualification and closure carry one. A reference after `soft:` is a functional input: the part of the task that uses it needs that input IMPLEMENTED on the integration branch, not accepted; everything else in the task proceeds. `none` before `soft:` means that no acceptance is awaited |
| **Evidence inputs (non-scheduling)** | results of other tasks that the acceptance of this task consumes, and the gates that precede its acceptance; they never delay implementation. A task without this field consumes the tasks of its Depends field |
| **Results** | artifacts and state changes produced |
| **Acceptance** | verifiable criteria; all must hold (positive oracle, negative oracle, closure condition) |
| **Evidence** | verification class (1.10) plus task-specific evidence and regression scope |
| **Sources** | MP line, architecture and acceptance references |

Stage blocks additionally define an **acceptance entry** (the record that precedes acceptance of the stage results) and **exit** criteria. A stage is complete only when every task in it is ACCEPTED and the exit criteria hold. Neither orders implementation.

---


## Part II – Stages and tasks

### 2.0 Stage overview and closure path

| Stage | Name | Results | Acceptance entry | Exit (summary) | Tasks |
|---|---|---|---|---|---|
| W0 | Ratified architecture, adoption and Foundation entry | IX-R01, IX-R02 | separately authorized W0 documentation scope (AUTH-W0) | IIS-W0-01..06 accepted (EXIT-W0); FOUNDATION-ACCEPTED and GATE-II-ENTRY recorded | 8 |
| W1 | As-built baseline, measurement protocol and environment qualification | IX-R03 | GATE-II-ENTRY and EXIT-W0 | IIS-W1-01..07 accepted (EXIT-W1): baseline measured, populations sealed, thresholds locked, binding class per task; ENV-QUALIFIED and GATE-II-ARCH recorded | 9 |
| W2 | Goal execution contract and first vertical slice | IX-R04 | GATE-II-ARCH and ENV-QUALIFIED | qualified working vertical slice: a goal with criteria runs end-to-end on the canonical path to a verified outcome or explicit non-success | 7 |
| W3 | Planning, reasoning and plan revision | IX-R05 | qualified W2 | qualified planning and cognition | 7 |
| W4 | Agent team collaboration | IX-R06 | qualified W2 and W3 (conservative integration sequence) | qualified collaboration; GATE-II-CORE recorded | 8 |
| W5 | Tools, context, model routing and resource budgets | IX-R07 | GATE-II-CORE | qualified tool, context and resource mechanisms | 8 |
| W6 | Recovery, verification and stop discipline | IX-R08 | qualified W5 and applicable earlier mechanisms | qualified recovery and verification | 9 |
| W7 | Governed adaptation and experience | IX-R09 | qualified W6 and required telemetry | qualified adaptation and experience; DEC-07 and GATE-II-ADAPTIVE recorded | 8 |
| W8 | Enterprise scale, isolation, security and consumer integration | IX-R10 | GATE-II-ADAPTIVE | qualified enterprise operation and consumer integration; GATE-II-ENTERPRISE recorded | 9 |
| W9 | Final qualification, certification and consumer readiness | IX-R11 | GATE-II-ENTERPRISE | closure order of acceptance criteria 8 followed; GATE-INTELLIGENCE-CONSUME recorded; INTELLIGENCE-X formally closed | 13 |

Closure path (longest chain of acceptance edges, 24 tasks; it orders records and final qualification, not implementation):
`IIS-W0-01 -> IIS-W0-03 -> IIS-W0-04 -> IIS-W0-05 -> IIS-W0-06 -> IIS-W0-07 -> IIS-W0-08 -> IIS-W1-08 -> IIS-W2-07 -> IIS-W3-07 -> IIS-W4-08 -> IIS-W5-08 -> IIS-W6-09 -> IIS-W7-08 -> IIS-W8-09 -> IIS-W9-01 -> IIS-W9-05 -> IIS-W9-06 -> IIS-W9-07 -> IIS-W9-09 -> IIS-W9-11 -> IIS-W9-12 -> IIS-W9-08 -> IIS-W9-13`.

Task accounting: 86 task IDs, all active, none WITHDRAWN: 69 package tasks (one per historical package II-W0-01..II-W9-08, same number) and 17 gate, decision and milestone tasks. Per stage: W0 8, W1 9, W2 7, W3 7, W4 8, W5 8, W6 9, W7 8, W8 9, W9 13.

Parallelism: stages group scope and evidence; they are not an execution sequence. Every task of W1–W8 other than the record tasks can be prepared and implemented as soon as its functional inputs are on the integration branch, across stage boundaries and in parallel. The record tasks (IIS-W1-08, IIS-W1-09, IIS-W2-07, IIS-W3-07, IIS-W4-08, IIS-W5-08, IIS-W6-09, IIS-W7-08, IIS-W8-09) keep the gate order of 1.7 among themselves; no implementation task depends on any of them. Vertical slices are preferred: each implementation task is accepted only on the real runtime path (C-WIRE), not as an isolated component.

Stage exit qualification: the wave runs of the stage exits are subsets of the one consolidated qualification of phase B, recorded separately per wave (measurement rule 8). They are not separate campaigns between implementation stages.

---

### Stage W0 – Ratified architecture, adoption and Foundation entry

**Results:** IX-R01, IX-R02. **Acceptance entry:** separately authorized W0 documentation scope (AUTH-W0). **Exit:** IIS-W0-01..06 accepted (EXIT-W0); FOUNDATION-ACCEPTED and GATE-II-ENTRY recorded.

#### IIS-W0-01 Three-layer strategic architecture
- **Legacy refs:** II-W0-01 (IX-R01).
- **Goal:** Classify Foundation, Intelligence and product ecosystem as logical capability layers. Expected class: REUSE_VERIFIED.
- **Scope:** Classify Foundation, Intelligence and product ecosystem as logical capability layers; map each to the existing Tier-0–Tier-3 constraints. Excluded: No runtime/product changes or self-approval; only authorized document scope. Where the register holds a documentary closure record (OD-II-W0-A), the task re-verifies it at the candidate baseline instead of redoing the work, and carries the accepted limitations F-W0A-43..48 and deferred runtime duties to IIS-W1-04 and IIS-W4-04 (X-22).
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-AC-01, strategic three-layer model; final acceptance: II-AC-01. Reuse and prerequisites: Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: None for W0 document acceptance; record future as-built questions separately.
- **Contracts:** C-DOC; canonical owner: Platform Architecture (supporting: Architecture principles, UEA and dependency ownership); B-1..B-12.
- **Depends:** none.
- **Results:** Reviewed architecture diagram and tier/authority boundary comparison.
- **Acceptance:** Layer diagram and classification; Tier-0–Tier-3 unchanged. Positive oracle: Every relationship has a legal direction; Execution retains sole admission authority. Negative oracle: Reject physical tier insertion, reverse import or second execution root. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC; Reviewed architecture diagram and tier/authority boundary comparison; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Every relationship has a legal direction; Execution retains sole admission authority. Negative: Reject physical tier insertion, reverse import or second execution root. Regression: Architecture principles, UEA and dependency ownership. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Misclassification could authorize a competing runtime; withdraw the proposed diagram, never alter frozen tiers.
- **Sources:** MP line 222; acceptance criteria 9 (II-W0-01); requirement trace 8.

#### IIS-W0-02 Intelligence capability contract
- **Legacy refs:** II-W0-02 (IX-R01).
- **Goal:** Specify shared goal-consumption semantics, non-goals and consumer/domain responsibilities. Expected class: REUSE_VERIFIED.
- **Scope:** Specify shared goal-consumption semantics, non-goals and consumer/domain responsibilities; separate proposal, admission and execution. Excluded: No runtime/product changes or self-approval; only authorized document scope. Where the register holds a documentary closure record (OD-II-W0-A), the task re-verifies it at the candidate baseline instead of redoing the work, and carries the accepted limitations F-W0A-43..48 and deferred runtime duties to IIS-W1-04 and IIS-W4-04 (X-22).
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-01, II-OPR-01, II-AC-12; final acceptance: II-AC-12. Reuse and prerequisites: Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: None for W0 document acceptance; record future as-built questions separately.
- **Contracts:** C-DOC; canonical owner: Platform Architecture / Execution (supporting: Execution, Cognition, Governance, host and AW contracts); B-1..B-12.
- **Depends:** IIS-W0-01.
- **Results:** Reviewed contract inventory and consumer responsibility matrix, with current versus proposed fields.
- **Acceptance:** Definition, scope, non-goals and adoption contract accepted. Positive oracle: Representative deterministic and intelligent requests can be expressed without transferring authority or duplicating domain criteria. Negative oracle: Reject implicit permissions, private product harnesses and an invented runtime API. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC; Reviewed contract inventory and consumer responsibility matrix, with current versus proposed fields; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Representative deterministic and intelligent requests can be expressed without transferring authority or duplicating domain criteria. Negative: Reject implicit permissions, private product harnesses and an invented runtime API. Regression: Execution, Cognition, Governance, host and AW contracts. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Contract ambiguity can propagate to every consumer; reject the candidate contract rather than invent a new API.
- **Sources:** MP line 264; acceptance criteria 9 (II-W0-02); requirement trace 8.

#### IIS-W0-03 Twelve architectural invariants
- **Legacy refs:** II-W0-03 (IX-R01).
- **Goal:** Map each of the twelve II-INV obligations to actual SYS-INV, UEA-INV, FRZ and ECAP sources. Expected class: REUSE_VERIFIED.
- **Scope:** Map each of the twelve II-INV obligations to actual SYS-INV, UEA-INV, FRZ and ECAP sources; record conflicts and disposition. Excluded: No runtime/product changes or self-approval; only authorized document scope. Where the register holds a documentary closure record (OD-II-W0-A), the task re-verifies it at the candidate baseline instead of redoing the work, and carries the accepted limitations F-W0A-43..48 and deferred runtime duties to IIS-W1-04 and IIS-W4-04 (X-22).
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-AC-01, II-INV-01, II-INV-02, II-INV-03, II-INV-04, II-INV-05, II-INV-06, II-INV-07, II-INV-08, II-INV-09, II-INV-10, II-INV-11, II-INV-12; final acceptance: II-AC-01. Reuse and prerequisites: Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: None for W0 document acceptance; record future as-built questions separately.
- **Contracts:** C-DOC; canonical owner: Platform Architecture / Governance (supporting: Architecture principles, governance and FRZ requirements); B-1..B-12.
- **Depends:** IIS-W0-01.
- **Results:** Twelve-row invariant traceability review with exact source revisions and conflict dispositions.
- **Acceptance:** Traceability to existing invariants; no conflicting authority. Positive oracle: Each invariant preserves existing authority and has a future evidence owner. Negative oracle: Reject weakened or superseded frozen controls and unbound normative claims. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC; Twelve-row invariant traceability review with exact source revisions and conflict dispositions; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Each invariant preserves existing authority and has a future evidence owner. Negative: Reject weakened or superseded frozen controls and unbound normative claims. Regression: Architecture principles, governance and FRZ requirements. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Conflicting invariants could legitimize bypass; retain existing canon until authorized amendment.
- **Sources:** MP line 306; acceptance criteria 9 (II-W0-03); requirement trace 8.

#### IIS-W0-04 Ownership model
- **Legacy refs:** II-W0-04 (IX-R01).
- **Goal:** Assign one accountable semantic owner per concern and distinguish logical proposals from runtime authority. Expected class: REUSE_VERIFIED.
- **Scope:** Assign one accountable semantic owner per concern and distinguish logical proposals from runtime authority; review overlap with AHI, ERI, AW and Self-Healing. Excluded: No runtime/product changes or self-approval; only authorized document scope. Where the register holds a documentary closure record (OD-II-W0-A), the task re-verifies it at the candidate baseline instead of redoing the work, and carries the accepted limitations F-W0A-43..48 and deferred runtime duties to IIS-W1-04 and IIS-W4-04 (X-22).
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-AC-01, II-INV-12; final acceptance: II-AC-01. Reuse and prerequisites: Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: None for W0 document acceptance; record future as-built questions separately.
- **Contracts:** C-DOC; canonical owner: All affected owners (supporting: UEA, Nexus, domain contracts and dependency rules); B-1..B-12.
- **Depends:** IIS-W0-01, IIS-W0-03.
- **Results:** Concern-level ownership and overlap matrix with provisional W1 checks.
- **Acceptance:** Single owner per concern; overlap and conflict matrix. Positive oracle: Every concern has one accountable owner or an explicit blocking ownership decision before implementation. Negative oracle: Reject duplicate execution identity, store, recovery or control authority; no invented owner resolution. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC; Concern-level ownership and overlap matrix with provisional W1 checks; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Every concern has one accountable owner or an explicit blocking ownership decision before implementation. Negative: Reject duplicate execution identity, store, recovery or control authority; no invented owner resolution. Regression: UEA, Nexus, domain contracts and dependency rules. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Incorrect ownership produces parallel mechanisms; withdraw unresolved allocation and request owner resolution.
- **Sources:** MP line 348; acceptance criteria 9 (II-W0-04); requirement trace 8.

#### IIS-W0-05 Main architecture documentation
- **Legacy refs:** II-W0-05 (IX-R01).
- **Goal:** Prepare and formally adopt the architecture, roadmap and navigation through authorized tickets. Expected class: EXTENSION_REQUIRED.
- **Scope:** Prepare and formally adopt the architecture, roadmap and navigation through authorized tickets; reconcile original chapter 14 and T-IGX-079-A findings, including README scope and EOL drift; produce environment qualification plan. Excluded: No runtime/product changes or self-approval; only authorized document scope. No semantic edits to external program plans/predicates; W0-06 owns authorized dependency amendments. Scope is whatever of the following the execution register does not show as closed: plan digest, EVOL-X A8, TEN-IDENTITY, TEN-FINAL, ENT-A-PRD-01, new-candidate baseline, independent qualification and G6 (X-23, U-03); the ENT-A-PRD-01 CI gap is fixed outside this program (U-09).
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-AC-13; final acceptance: II-AC-13. Reuse and prerequisites: Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: None for W0 document acceptance; record future as-built questions separately. X-10, X-15, X-23.
- **Contracts:** C-DOC; canonical owner: Documentation / architecture owners (supporting: Documentation map, existing approval/digest and ticket lifecycle rules); B-1..B-12.
- **Depends:** IIS-W0-02..IIS-W0-04.
- **Results:** Reviewed document set, adoption register, link/anchor results, digest approval and authorized publication records; environment trial specification.
- **Acceptance:** Canonical cross-links and approved status; no duplicate semantics. Positive oracle: Canonical paths and SSOT links agree, historical evidence is intact, plan approval is explicit. Negative oracle: Reject stale links, duplicate WBS, invented approval, unapproved writes or treating plan preparation as environment qualification. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC; Reviewed document set, adoption register, link/anchor results, digest approval and authorized publication records; environment trial specification; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Canonical paths and SSOT links agree, historical evidence is intact, plan approval is explicit. Negative: Reject stale links, duplicate WBS, invented approval, unapproved writes or treating plan preparation as environment qualification. Regression: Documentation map, existing approval/digest and ticket lifecycle rules. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Unbound documents or churn can invalidate evidence; restore only the authorized document delta.
- **Sources:** MP line 390; acceptance criteria 9 (II-W0-05); requirement trace 8.

#### IIS-W0-06 Roadmap dependency amendments
- **Legacy refs:** II-W0-06 (IX-R02).
- **Goal:** Prepare and obtain authorized adoption of the cross-program amendments in MP section 4, including every mandatory-stage quantifier and SFX fast-start reference. Expected class: EXTENSION_REQUIRED.
- **Scope:** Prepare and obtain authorized adoption of the cross-program amendments in section 4, including every mandatory-stage quantifier and SFX fast-start reference. Define and obtain approval of §4.1 binding and §4.2 amendment/reconciliation matrix; record external authority decisions. Actual AF/EC satisfaction is NOT required to approve the definition. Excluded: No unilateral edit of protected roadmap or approved plans; formally authorized amendment is in scope. No historical approval rewrite, no change to Foundation acceptance or live admission. Scope is whatever of the following the execution register does not show as closed: adoption execution, II-FIND-11/12 edits, graph validation, documentary qualification, independent review, G6, closure; recorded state reconciled with the register (U-02); EQO C01–C25 classes applied (X-24).
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-AC-13; final acceptance: II-AC-13. Reuse and prerequisites: Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: None for W0 document acceptance; record future as-built questions separately. X-12, X-13, X-14, X-24.
- **Contracts:** C-DOC; canonical owner: Operator / program owners (supporting: Global roadmap, AF/EQO, SFX R1/R2 and SEF authority records); B-1..B-12.
- **Depends:** IIS-W0-05.
- **Results:** Owner-approved dependency overlay or versioned amendments, before/after DAG and preserved historical digests. Approved Foundation binding with ID/owner/source/verdict/evidence locator and pending evidence status; external reconciliation records and exact before/after predecessor sets.
- **Acceptance:** ARCH-FREEZE, EQO, SFX and SEF dependency changes explicitly ratified; no cycle. Positive oracle: INTELLIGENCE-X follows Foundation; SFX-P5+ requires both entry conditions after adoption, with independent SEF work preserved. Approved finite criteria manifest; affected owners reconcile II-FIND-11/12; authorized overlays preserve historical predicates and digests. Negative oracle: Reject dependency cycles, silent digest changes, expansion of ARCH-FREEZE/SCENARIO-GATE or bypass of HO-2. Reject undefined criteria, inferred acceptance, missing authority, or using actual GATE-II-ENTRY as a prerequisite to W0-06. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC; Owner-approved dependency overlay or versioned amendments, before/after DAG and preserved historical digests; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Approved Foundation binding with ID/owner/source/verdict/evidence locator and pending evidence status; external reconciliation records and exact before/after predecessor sets. Qualification: Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: INTELLIGENCE-X follows Foundation; SFX-P5+ requires both entry conditions after adoption, with independent SEF work preserved. Negative: Reject dependency cycles, silent digest changes, expansion of ARCH-FREEZE/SCENARIO-GATE or bypass of HO-2. Additional mandatory oracle: Approved finite criteria manifest; affected owners reconcile II-FIND-11/12; authorized overlays preserve historical predicates and digests. Negative: Reject undefined criteria, inferred acceptance, missing authority, or using actual GATE-II-ENTRY as a prerequisite to W0-06. Regression: Global roadmap, AF/EQO, SFX R1/R2 and SEF authority records. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: A missing amendment can trigger premature product work; do not activate the new stage until formally adopted.
- **Sources:** MP line 432; acceptance criteria 9 (II-W0-06); requirement trace 8.

#### IIS-W0-07 FOUNDATION-ACCEPTED record
- **Legacy refs:** FOUNDATION-ACCEPTED (MP 12), DEC-12, U-01, U-10, X-11, X-12, X-19.
- **Goal:** The Operator records, in one record, that every criterion of the Foundation acceptance binding approved with II-W0-06 (MP 4.1) is satisfied with exact evidence, after formal ARCH-FREEZE closure. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Fix the record location before ARCH-FREEZE closure (U-10); keep separate S1 (accepted definition of Foundation acceptance), formal adoption by II-W0-06, S2 (satisfaction against exact evidence) and S3 (gate use) so that no step waits on itself (U-01); independent verification of the evidence. Excluded: changing ARCH-FREEZE criteria or its closure.
- **Requirements:** X-11 wave minimum Foundation prerequisites; X-12 finite Foundation acceptance binding; X-19 Operator gate authority; DEC-12.
- **Contracts:** C-DEC; Operator with the ARCH-FREEZE and Enterprise Campaign owners; B-7, B-11.
- **Depends:** IIS-W0-06, arch-freeze/AFS-W8-06 (ARCH-FREEZE formally closed: its closure publication, a task of the goal `arch-freeze`, never scheduled here; the record location, U-10, is fixed within the Scope of this task).
- **Results:** FOUNDATION-ACCEPTED decision record with location, date of writing, binding SHA and per-criterion evidence links; independent verification note.
- **Acceptance:** Record exists at the fixed location; every MP 4.1 binding criterion has an evidence link at an exact SHA; independent verification attached; S1/adoption/S2/S3 recorded as distinct steps; no criterion accepted from a plan or proposal.
- **Evidence:** V-DEC; V-AUD (independent evidence verification).
- **Sources:** MP 3.1, 4.1, 12 (3424); acceptance criteria 7; reconciliation U-01, U-10; roadmap 10.

#### IIS-W0-08 GATE-II-ENTRY decision
- **Legacy refs:** GATE-II-ENTRY, AUTH-W1, ENTRY-W1 (MP 5, 12), DEC-01.
- **Goal:** The Operator opens GATE-II-ENTRY: ARCH-FREEZE formally closed, FOUNDATION-ACCEPTED recorded, compatible baseline and W1 execution authority (AUTH-W1) recorded. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Gate dossier prepared by the gate evidence owner; Operator decision; recording the post-freeze baseline SHA for W1. Excluded: accepting or publishing any W1 result before the record (X-21); preparation follows 1.8b.
- **Requirements:** GATE-II-ENTRY definition (acceptance criteria 7); X-19; DEC-01.
- **Contracts:** C-DEC; Operator is the sole opening authority (DEC-01).
- **Depends:** IIS-W0-01..IIS-W0-07 (AUTH-W1 is an Operator decision, never a dependency: the plan step of this task carries `waiting: operator AUTH-W1`).
- **Results:** GATE-II-ENTRY decision record with baseline SHA and authorized W1 scope.
- **Acceptance:** Gate record signed by the Operator; references FOUNDATION-ACCEPTED, EXIT-W0 (IIS-W0-01..06 accepted) and the W1 baseline SHA; no self-referencing prerequisite.
- **Evidence:** V-DEC.
- **Sources:** MP 5, 12 (3426); acceptance criteria 7; trace 12.

---

### Stage W1 – As-built baseline, measurement protocol and environment qualification

**Results:** IX-R03. **Acceptance entry:** GATE-II-ENTRY and EXIT-W0. **Exit:** IIS-W1-01..07 accepted (EXIT-W1): baseline measured, populations sealed, thresholds locked, binding class per task; ENV-QUALIFIED and GATE-II-ARCH recorded.

#### IIS-W1-01 Mechanism and contract inventory
- **Legacy refs:** II-W1-01 (IX-R03).
- **Goal:** Inventory relevant implementation, contracts, host composition, registered capabilities, tests and qualification records at the accepted Foundation SHA. Expected class: REUSE_VERIFIED.
- **Scope:** Inventory relevant implementation, contracts, host composition, registered capabilities, tests and qualification records at the accepted Foundation SHA. Excluded: No unapproved code changes; no invented qualification or live production admission. The inventory is prepared as a read-only, proposal-only candidate before GATE-II-ENTRY (X-21, U-04); it is confirmed at the accepted Foundation SHA and accepted after IIS-W0-08.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-OPR-01; final acceptance: II-AC-01. Reuse and prerequisites: Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Contracts:** C-AUD; C-DOC; canonical owner: Domain owners; post-freeze SHA (supporting: Foundation owner inventory and PDC boundaries); B-1..B-12.
- **Depends:** none.
- **Evidence inputs (non-scheduling):** IIS-W0-01..IIS-W0-06, IIS-W0-08; accepted after GATE-II-ENTRY (IIS-W0-08).
- **Results:** Path- and symbol-level inventory, reachability hypotheses, owner and test references, explicit missing evidence.
- **Acceptance:** Code, contracts, host consumers, tests and existing tickets mapped. Positive oracle: Every pillar and package has a source-backed inventory entry or a precise gap. Negative oracle: Reject treating a class, test filename or historical PASS as reachable qualified behavior. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC, V-AUD; Path- and symbol-level inventory, reachability hypotheses, owner and test references, explicit missing evidence; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Every pillar and package has a source-backed inventory entry or a precise gap. Negative: Reject treating a class, test filename or historical PASS as reachable qualified behavior. Regression: Foundation owner inventory and PDC boundaries. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Incomplete census leads to duplicate implementation; mark unknowns and expand the scoped inventory before approving work.
- **Sources:** MP line 474; acceptance criteria 9 (II-W1-01); requirement trace 8.

#### IIS-W1-02 Documentation/code reconciliation
- **Legacy refs:** II-W1-02 (IX-R03).
- **Goal:** Reconcile historical II-AUD-01..07 and current documents against actual source and owner evidence. Expected class: REUSE_VERIFIED.
- **Scope:** Reconcile historical II-AUD-01..07 and current documents against actual source and owner evidence; distinguish code presence, wiring and behavior. Excluded: No unapproved code changes; no invented qualification or live production admission.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-AUD-01..07 historical; final acceptance: II-AC-01. Reuse and prerequisites: Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input. X-26 II-AUD-01..07 as-built findings reconciled.
- **Contracts:** C-AUD; C-DOC; canonical owner: Domain owners (supporting: AW, AHI, ERI, execution and consumer docs); B-1..B-12.
- **Depends:** none; soft: IIS-W1-01.
- **Evidence inputs (non-scheduling):** IIS-W1-01; accepted after GATE-II-ENTRY (IIS-W0-08).
- **Results:** Finding-by-finding historical/current comparison and proposed owner-specific corrections.
- **Acceptance:** II-AUD-01 and other stale claims resolved with evidence. Positive oracle: AW dispatch/recovery ports, authority and consumer dependencies receive explicit supported dispositions. Negative oracle: Reject stale maturity promotions or false claims of absent runtime. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC, V-AUD; Finding-by-finding historical/current comparison and proposed owner-specific corrections; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: AW dispatch/recovery ports, authority and consumer dependencies receive explicit supported dispositions. Negative: Reject stale maturity promotions or false claims of absent runtime. Regression: AW, AHI, ERI, execution and consumer docs. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Documentation drift can hide real gaps; preserve historical findings and issue scoped corrections only.
- **Sources:** MP line 516; acceptance criteria 9 (II-W1-02); requirement trace 8.

#### IIS-W1-03 Runtime connectivity audit
- **Legacy refs:** II-W1-03 (IX-R03).
- **Goal:** Trace representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification. Expected class: REUSE_VERIFIED.
- **Scope:** Trace representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification; enumerate unbound ports and bypass candidates. Excluded: No unapproved code changes; no invented qualification or live production admission.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-03, II-OPR-01; final acceptance: II-AC-01. Reuse and prerequisites: Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input. X-25 reachability classes and real-host goal-to-verdict probe without mock-only proof.
- **Contracts:** C-AUD; C-DOC; canonical owner: Execution, Nexus, UAEP, Tools, AW (supporting: UEA, tools, AW and host composition); B-1..B-12.
- **Depends:** none; soft: IIS-W1-01.
- **Evidence inputs (non-scheduling):** IIS-W1-01; accepted after GATE-II-ENTRY (IIS-W0-08).
- **Results:** Reachability and call-path map with admitted runtime probes, identity and receipt references.
- **Acceptance:** Trace admission-to-outcome, identify unbound ports and bypass risks. Positive oracle: Trace shows actual authoritative entrypoint and effects or a reproducible missing link. Negative oracle: Reject mock-only wiring proof, direct adapter invocation and unverifiable identity. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC, V-AUD; Reachability and call-path map with admitted runtime probes, identity and receipt references; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Trace shows actual authoritative entrypoint and effects or a reproducible missing link. Negative: Reject mock-only wiring proof, direct adapter invocation and unverifiable identity. Regression: UEA, tools, AW and host composition. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Unreachable functionality may be mistaken for reuse; hold affected packages until wired or re-planned.
- **Sources:** MP line 558; acceptance criteria 9 (II-W1-03); requirement trace 8.

#### IIS-W1-04 Duplicate responsibility audit
- **Legacy refs:** II-W1-04 (IX-R03).
- **Goal:** Compare inventory of contracts, state, schedulers, cognition, decision and recovery mechanisms by concern and authority. Expected class: REUSE_VERIFIED.
- **Scope:** Compare inventory of contracts, state, schedulers, cognition, decision and recovery mechanisms by concern and authority. Excluded: No unapproved code changes; no invented qualification or live production admission. Includes ownership rows 9 and 23 and the II-INV-05 message-extension owner deferred from W0-A (X-22).
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-OPR-07, II-AC-01, II-INV-12; final acceptance: II-AC-01. Reuse and prerequisites: Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Contracts:** C-AUD; C-DOC; canonical owner: Architecture / EVOL-X (supporting: Tier dependencies, EVOL-X and existing owner rules); B-1..B-12.
- **Depends:** none; soft: IIS-W1-01.
- **Evidence inputs (non-scheduling):** IIS-W1-01; accepted after GATE-II-ENTRY (IIS-W0-08).
- **Results:** Overlap/conflict matrix with source evidence and one owner per concern.
- **Acceptance:** Overlap matrix; no second owner or runtime planned. Positive oracle: Every proposed extension is assigned to an existing owner or a justified new capability without competing authority. Negative oracle: Reject a second lifecycle, policy store, goal identity or control plane. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC, V-AUD; Overlap/conflict matrix with source evidence and one owner per concern; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Every proposed extension is assigned to an existing owner or a justified new capability without competing authority. Negative: Reject a second lifecycle, policy store, goal identity or control plane. Regression: Tier dependencies, EVOL-X and existing owner rules. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Duplicate semantics can cause cross-domain regressions; reject duplicate design and reassign scope.
- **Sources:** MP line 600; acceptance criteria 9 (II-W1-04); requirement trace 8.

#### IIS-W1-05 Reference workload suite
- **Legacy refs:** II-W1-05 (IX-R03).
- **Goal:** Design and seal six reference families with independent oracles, failure taxonomy, datasets, repeated-trial methodology and workload profiles. Expected class: REUSE_VERIFIED.
- **Scope:** Design and seal six reference families with independent oracles, failure taxonomy, datasets, repeated-trial methodology and workload profiles. Seal the four populations and custody contract in §9, including wave-specific held-out fixtures disjoint from final W9. Excluded: No unapproved code changes; no invented qualification or live production admission. Custody of the sealed populations is independent of any implementing or orchestrating party; storage location is an Operator decision (U-05).
- **Requirements:** Atomic obligations: II-OPR-03.01, II-OPR-07.03. Covers: II-OPR-03, II-OPR-04, II-AC-11, II-OPR-07; final acceptance: II-AC-11. Reuse and prerequisites: Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input. X-07 population custody and contamination; X-25 oracle taxonomy, contamination fingerprints, sealed storage outside the repository.
- **Contracts:** C-BENCH; C-RUN; canonical owner: Evaluation / domain adopters (supporting: Existing qualified test harnesses and sandbox policies); B-1..B-12.
- **Depends:** none; soft: IIS-W1-01.
- **Evidence inputs (non-scheduling):** IIS-W1-01; accepted after GATE-II-ENTRY (IIS-W0-08).
- **Results:** Versioned fixture manifest, development/tuning/held-out separation, sample rules, metric definitions and negative oracles. Versioned four-population manifests, disjointness and custody protocol, blind baseline/reveal authority and contamination-negative procedure.
- **Acceptance:** Reproducible task sets, seeds, oracles, failure taxonomy and held-out split. Positive oracle: Independent runner can reproduce a task and classify safe stop versus false completion. Independent reviewer can verify versioned split manifests, access/reveal policy and reproduce allowed fixtures without exposing final content. Negative oracle: Reject leaked held-out outcomes, unbounded resources, unsafe live effects or ambiguous oracle. Reject overlap/material equivalents, final leakage, untracked reveal or exposure to adaptation; test contamination detection. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-RUN, V-BENCH; Versioned fixture manifest, development/tuning/held-out separation, sample rules, metric definitions and negative oracles; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Versioned four-population manifests, disjointness and custody protocol, blind baseline/reveal authority and contamination-negative procedure. Qualification: Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Independent runner can reproduce a task and classify safe stop versus false completion. Negative: Reject leaked held-out outcomes, unbounded resources, unsafe live effects or ambiguous oracle. Additional mandatory oracle: Independent reviewer can verify versioned split manifests, access/reveal policy and reproduce allowed fixtures without exposing final content. Negative: Reject overlap/material equivalents, final leakage, untracked reveal or exposure to adaptation; test contamination detection. Regression: Existing qualified test harnesses and sandbox policies. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Biased workload or oracle can inflate success; re-seal before target trials and record changes.
- **Sources:** MP line 642; acceptance criteria 9 (II-W1-05); requirement trace 8.

#### IIS-W1-06 Measure existing harness
- **Legacy refs:** II-W1-06 (IX-R03).
- **Goal:** Execute baseline through existing admitted runtime on approved reference workloads. Expected class: REUSE_VERIFIED.
- **Scope:** Execute baseline through existing admitted runtime on approved reference workloads; record failures, interventions, cost, latency and resource metrics. Use the §9 blind final-population baseline only if required for matched comparison and under independent custody. Excluded: No unapproved code changes; no invented qualification or live production admission.
- **Requirements:** Atomic obligations: II-OPR-03.16. Covers: II-OPR-03, II-OPR-04, II-AC-11; final acceptance: II-AC-11. Reuse and prerequisites: Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input. X-25 unavailable metrics reported as unavailable; all trials including failures recorded.
- **Contracts:** C-BENCH; C-RUN; canonical owner: Qualification (supporting: Existing qualification and observability); B-1..B-12.
- **Depends:** none; soft: IIS-W1-03, IIS-W1-05.
- **Evidence inputs (non-scheduling):** IIS-W1-03, IIS-W1-05; accepted after GATE-II-ENTRY (IIS-W0-08).
- **Results:** Raw run receipts, exact environment/profile, per-family statistics and uncertainty; explicit unavailable paths. Custody log, manifest IDs and matched baseline linkage, disclosure record.
- **Acceptance:** Baseline raw trials, outcome, cost, latency, interventions and uncertainty. Positive oracle: Baseline can be independently reproduced or its bounded nondeterminism quantified. Raw baseline retained by independent custody; only allowed aggregate feedback is released. Negative oracle: Reject synthetic PASS, omitted failed attempts, unmatched model claims or unapproved production calls. Reject leakage of final tasks, oracles or task-level baseline results to implementers. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-RUN, V-BENCH; Raw run receipts, exact environment/profile, per-family statistics and uncertainty; explicit unavailable paths; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Custody log, manifest IDs and matched baseline linkage, disclosure record. Qualification: Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Baseline can be independently reproduced or its bounded nondeterminism quantified. Negative: Reject synthetic PASS, omitted failed attempts, unmatched model claims or unapproved production calls. Additional mandatory oracle: Raw baseline retained by independent custody; only allowed aggregate feedback is released. Negative: Reject leakage of final tasks, oracles or task-level baseline results to implementers. Regression: Existing qualification and observability. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Incomparable measurements invalidate uplift; repeat matched baseline or report non-comparability.
- **Sources:** MP line 684; acceptance criteria 9 (II-W1-06); requirement trace 8.

#### IIS-W1-07 Classify gaps and execution packages
- **Legacy refs:** II-W1-07 (IX-R03).
- **Goal:** Dispose all 69 packages using source evidence. Expected class: REUSE_VERIFIED.
- **Scope:** Dispose all 69 packages using source evidence; bind execution scopes, prerequisites, tests, thresholds, rollback and authority; lock benchmark and environment trial protocol. Excluded: No unapproved code changes; no invented qualification or live production admission. Resolves U-06 (DEC-13 refinement authority; defaults DEC-04, 05, 06, 15, 18) and U-07 (locks KPI thresholds, units, denominators, sample sizes); sets the binding class of every later task.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-OPR-01, II-OPR-03, II-OPR-04, II-OPR-07; final acceptance: II-AC-01. Reuse and prerequisites: Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input. X-25 disposition of all 69 packages; single verdict and recovery-proposal owner; X-05 KPI definitions locked.
- **Contracts:** C-DOC; C-AUD; canonical owner: Program owner (supporting: W0 requirements, W1 inventory, EVOL-X and ticket governance); B-1..B-12.
- **Depends:** none; soft: IIS-W1-02..IIS-W1-04, IIS-W1-06.
- **Evidence inputs (non-scheduling):** IIS-W1-02..IIS-W1-04, IIS-W1-06; accepted after GATE-II-ENTRY (IIS-W0-08).
- **Results:** Approved per-package refinement records, updated dependency graph, SLO/threshold ledger and gap resolution plan. Lock four-population manifests, custody, blind baseline comparison and contamination acceptance before W2; MP §9 applies.
- **Acceptance:** REUSE/WIRING/EXTEND/NEW dispositions; exact tickets, dependencies, tests, write-sets and acceptance; thresholds locked. Positive oracle: Every mandatory W2 prerequisite is available or an authorized sequence amendment precedes W2; later prerequisites are resolved before affected wave. Negative oracle: Reject unknown mandatory prerequisites, circular plan approval, retroactive threshold changes and unexplained NEW classification. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC, V-AUD; Approved per-package refinement records, updated dependency graph, SLO/threshold ledger and gap resolution plan; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Approved locked four-population manifests, custody and contamination protocol. Qualification: Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Every mandatory W2 prerequisite is available or an authorized sequence amendment precedes W2; later prerequisites are resolved before affected wave. Negative: Reject unknown mandatory prerequisites, circular plan approval, retroactive threshold changes and unexplained NEW classification. Regression: W0 requirements, W1 inventory, EVOL-X and ticket governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Bad refinement can strand downstream work; reopen only affected packages and reapprove changed plan before delegation.
- **Sources:** MP line 726; acceptance criteria 9 (II-W1-07); requirement trace 8.

#### IIS-W1-08 ENV-QUALIFIED record
- **Legacy refs:** ENV-QUALIFIED (MP 10, 12), DEC-03, X-18, T-IGX-079-G.
- **Goal:** The execution environment used for implementation work is qualified on the five trial families before any W2+ product result is accepted or published, and the Operator records ENV-QUALIFIED. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Observable acceptance of the five trial families (bounded documentation/code fixture, recovery, context continuity, governance and role boundary, efficiency) in a disposable authorized workspace at a pinned baseline; independent assessment from raw logs, the exact patch and role provenance; Operator record naming the qualified configuration. How trials are staged and run belongs to the Execution Environment. Excluded: freezing or documenting an environment as a substitute; any product, certification or publication right for the trials.
- **Requirements:** Acceptance criteria 6 (five families, hard failures); efficiency thresholds and sample rules locked by IIS-W1-07 before the trials; X-18.
- **Contracts:** C-DEC; C-RUN; C-AUD; Operator decides the qualified configuration (DEC-03); B-7.
- **Depends:** IIS-W0-05, IIS-W0-08, IIS-W1-01..IIS-W1-07.
- **Results:** Trial evidence per family; independent assessment; ENV-QUALIFIED decision record; risk-based recheck rule for material tooling or permission changes.
- **Acceptance:** All five families pass with no hard failure; independent assessor is not the trial runner; Operator record exists; an unexecuted plan is not counted; a material change of tooling or permissions triggers a recorded recheck.
- **Evidence:** V-RUN; V-AUD; V-DEC.
- **Sources:** Acceptance criteria 6; trace 11; MP 10, 12 (3448).

#### IIS-W1-09 GATE-II-ARCH decision
- **Legacy refs:** GATE-II-ARCH (MP 5, 12), DEC-01.
- **Goal:** The Operator opens GATE-II-ARCH: W0 and W1 complete, with executable package scopes, canonical ownership and the locked benchmark and acceptance method. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Gate dossier (EXIT-W0, EXIT-W1, locked thresholds, binding classification of every task, sealed populations); Operator decision. Excluded: capability certification (the gate is architecture eligibility only).
- **Requirements:** GATE-II-ARCH definition; U-06 and U-07 resolved in IIS-W1-07.
- **Contracts:** C-DEC; DEC-01.
- **Depends:** IIS-W0-01..IIS-W0-06, IIS-W0-08, IIS-W1-01..IIS-W1-07.
- **Results:** GATE-II-ARCH decision record bound to the W1 baseline and the locked protocol digest.
- **Acceptance:** Record exists; every IIS-W2..W9 task has a binding class, owner path, prerequisites, tests, thresholds and rollback from IIS-W1-07; thresholds locked before any judged implementation.
- **Evidence:** V-DEC.
- **Sources:** MP 5, 12 (3447); acceptance criteria 7.

---

### Stage W2 – Goal execution contract and first vertical slice

**Results:** IX-R04. **Acceptance entry:** GATE-II-ARCH and ENV-QUALIFIED. **Exit:** qualified working vertical slice: a goal with criteria runs end-to-end on the canonical path to a verified outcome or explicit non-success.

#### IIS-W2-01 Goal and success criteria contract
- **Legacy refs:** II-W2-01 (IX-R04).
- **Goal:** Map bounded goal, accepted revision, domain criteria and scope onto existing Execution/Cognition types. Expected class: WIRING_REQUIRED.
- **Scope:** Map bounded goal, accepted revision, domain criteria and scope onto existing Execution/Cognition types; distinguish persistent AW goals. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.01, II-OPR-01.02, II-OPR-07.01. Covers: II-01, II-OPR-01, II-AC-02, II-INV-01, II-OPR-07; final acceptance: II-AC-02, II-AC-12. Reuse and prerequisites: W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria. X-01 consumption contract fields; no new public type before IIS-W1-02 reconciles existing ones.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Execution/Cognition + AW (supporting: Execution contracts, Cognition and AW goals); B-1..B-12.
- **Depends:** none; soft: IIS-W1-02, IIS-W1-04.
- **Evidence inputs (non-scheduling):** IIS-W1-01..IIS-W1-09; accepted after ENV-QUALIFIED and GATE-II-ARCH (IIS-W1-08, IIS-W1-09).
- **Results:** Contract mapping, version compatibility and validation fixtures.
- **Acceptance:** Reuse existing types; accepted objective/criteria/version/scope mapped. Positive oracle: Accepted objective and immutable criteria round-trip with canonical identity; criterion changes require authority. Negative oracle: Reject conflicting criteria, stale revision, tenant mismatch and silent goal mutation. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Contract mapping, version compatibility and validation fixtures; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Accepted objective and immutable criteria round-trip with canonical identity; criterion changes require authority. Negative: Reject conflicting criteria, stale revision, tenant mismatch and silent goal mutation. Regression: Execution contracts, Cognition and AW goals. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Duplicate goal identity fractures lifecycle; use existing contract evolution and retain prior compatible version.
- **Sources:** MP line 768; acceptance criteria 9 (II-W2-01); requirement trace 8.

#### IIS-W2-02 Goal-to-Execution binding
- **Legacy refs:** II-W2-02 (IX-R04).
- **Goal:** Bind accepted goal to canonical Execution admission, parent/child identity and lifecycle. Expected class: WIRING_REQUIRED.
- **Scope:** Bind accepted goal to canonical Execution admission, parent/child identity and lifecycle; resolve host port composition. Each child request passes the non-disableable configured ExecutionAuthorityPolicy checkpoint before admission; Governance decisions remain separate; default strict strategy when none explicitly configured. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.08. Covers: II-01, II-OPR-01, II-INV-02; final acceptance: II-AC-01. Reuse and prerequisites: W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Execution (supporting: UEA, Nexus, UAEP and host execution. ExecutionAuthorityPolicy and Governance, with Execution as admission owner); B-1..B-12.
- **Depends:** none; soft: IIS-W2-01.
- **Evidence inputs (non-scheduling):** IIS-W2-01; accepted after ENV-QUALIFIED and GATE-II-ARCH (IIS-W1-08, IIS-W1-09).
- **Results:** Admitted execution trace with identity and parent/child evidence. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence.
- **Acceptance:** One admitted root; correct identity and child lineage. Positive oracle: One root admits children with correct correlation and no direct execution path. Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Negative oracle: Reject unadmitted child, mismatched parent and competing execution identity. Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Admitted execution trace with identity and parent/child evidence; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: One root admits children with correct correlation and no direct execution path. Negative: Reject unadmitted child, mismatched parent and competing execution identity. Additional mandatory oracle: Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Negative: Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy. Regression: UEA, Nexus, UAEP and host execution. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Identity fork may duplicate effects; disable new binding and retain canonical execution path.
- **Sources:** MP line 810; acceptance criteria 9 (II-W2-02); requirement trace 8.

#### IIS-W2-03 Goal authorization and budget
- **Legacy refs:** II-W2-03 (IX-R04).
- **Goal:** Bind authorization, autonomy envelope, budget and deadline at admission. Expected class: WIRING_REQUIRED.
- **Scope:** Bind authorization, autonomy envelope, budget and deadline at admission; propagate restrictions to children and tools. Each child request passes the non-disableable configured ExecutionAuthorityPolicy checkpoint before admission; Governance decisions remain separate; default strict strategy when none explicitly configured. Reuse canonical Budget subsystem for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation; Execution coordinates, Capacity owns infrastructure admission and AW owns worker envelope. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.03, II-OPR-01.05, II-OPR-01.06, II-OPR-01.07, II-OPR-02.02. Covers: II-OPR-01, II-INV-04, II-OPR-02; final acceptance: II-AC-05, II-AC-09, II-AC-10. Reuse and prerequisites: W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Governance / Execution (supporting: Governance, security, Execution and accounting. ExecutionAuthorityPolicy and Governance, with Execution as admission owner. Budget as canonical accounting and enforcement owner; Execution coordinates; Capacity and AW retain scoped envelopes); B-1..B-12.
- **Depends:** none; soft: IIS-W2-01.
- **Evidence inputs (non-scheduling):** IIS-W2-01; accepted after ENV-QUALIFIED and GATE-II-ARCH (IIS-W1-08, IIS-W1-09).
- **Results:** Positive/negative policy and budget receipts including required HITL. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Acceptance:** Negative tests for denied scope and budget; no silent grants. Positive oracle: Permitted goal and bounded child work execute; budget/permission checked again for new effects. Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative oracle: Reject unauthorized scope expansion, caller-supplied identity conflicts, denied actions through delegation and exhausted budget. Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy. Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Positive/negative policy and budget receipts including required HITL; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Permitted goal and bounded child work execute; budget/permission checked again for new effects. Negative: Reject unauthorized scope expansion, caller-supplied identity conflicts, denied actions through delegation and exhausted budget. Additional mandatory oracle: Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Negative: Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy. Additional mandatory oracle: Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative: Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting. Regression: Governance, security, Execution and accounting. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Privilege or budget amplification; fail closed and revert changed binding.
- **Sources:** MP line 852; acceptance criteria 9 (II-W2-03); requirement trace 8.

#### IIS-W2-04 Progress and completion projection
- **Legacy refs:** II-W2-04 (IX-R04).
- **Goal:** Project progress and completion from canonical accepted criteria, evidence and execution facts. Expected class: EXTENSION_REQUIRED.
- **Scope:** Project progress and completion from canonical accepted criteria, evidence and execution facts; expose remaining work and blocker. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.09, II-OPR-05.01, II-OPR-05.09. Covers: II-01, II-09, II-OPR-01, II-OPR-05, II-INV-06; final acceptance: II-AC-02, II-AC-09. Reuse and prerequisites: W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Execution / evidence owners (supporting: Proof Receipts, Observability, Decision Verification); B-1..B-12.
- **Depends:** none; soft: IIS-W2-02.
- **Evidence inputs (non-scheduling):** IIS-W2-02; accepted after ENV-QUALIFIED and GATE-II-ARCH (IIS-W1-08, IIS-W1-09).
- **Results:** Reconstructed trace and criterion coverage records for complete and incomplete goals.
- **Acceptance:** Reconstruct criteria coverage and explicit incomplete result. Positive oracle: Verified completion only when every mandatory criterion has valid current evidence. Negative oracle: Reject missing, stale or fabricated evidence and progress inferred from number of steps. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Reconstructed trace and criterion coverage records for complete and incomplete goals; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Verified completion only when every mandatory criterion has valid current evidence. Negative: Reject missing, stale or fabricated evidence and progress inferred from number of steps. Regression: Proof Receipts, Observability, Decision Verification. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: False completion could propagate to consumers; disable projection and retain authoritative facts.
- **Sources:** MP line 894; acceptance criteria 9 (II-W2-04); requirement trace 8.

#### IIS-W2-05 Durable checkpoint
- **Legacy refs:** II-W2-05 (IX-R04).
- **Goal:** Use existing checkpoint and recovery to preserve goal/plan identity, accepted state, wait conditions and evidence across interruption. Expected class: WIRING_REQUIRED.
- **Scope:** Use existing checkpoint and recovery to preserve goal/plan identity, accepted state, wait conditions and evidence across interruption. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.10, II-OPR-06.06. Covers: II-08, II-OPR-01, II-OPR-05, II-OPR-06; final acceptance: II-AC-07. Reuse and prerequisites: W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Existing persistence/recovery (supporting: Persistence, ERL, Execution lifecycle); B-1..B-12.
- **Depends:** none; soft: IIS-W2-02.
- **Evidence inputs (non-scheduling):** IIS-W2-02; accepted after ENV-QUALIFIED and GATE-II-ARCH (IIS-W1-08, IIS-W1-09).
- **Results:** Before/after restart records, durable checkpoint and resumed attempt lineage.
- **Acceptance:** Restart preserves accepted state, identity and evidence. Positive oracle: Interrupted work resumes through canonical trigger and retains valid outputs; cancel terminates admitted work. Negative oracle: Reject stale checkpoint, duplicate effect, unauthorized resume and lost identity. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Before/after restart records, durable checkpoint and resumed attempt lineage; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Interrupted work resumes through canonical trigger and retains valid outputs; cancel terminates admitted work. Negative: Reject stale checkpoint, duplicate effect, unauthorized resume and lost identity. Regression: Persistence, ERL, Execution lifecycle. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Restart may repeat side effects; stop uncertain attempts, reconcile and revert unsafe wiring.
- **Sources:** MP line 936; acceptance criteria 9 (II-W2-05); requirement trace 8.

#### IIS-W2-06 First reference E2E scenario
- **Legacy refs:** II-W2-06 (IX-R04).
- **Goal:** Exercise actual runtime using one shared consumer contract for deterministic and bounded intelligent reference cases. Expected class: WIRING_REQUIRED.
- **Scope:** Exercise actual runtime using one shared consumer contract for deterministic and bounded intelligent reference cases; establish end-to-end trace and baseline overhead. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.01, II-OPR-02.01, II-OPR-02.06, II-OPR-03.02, II-OPR-03.07, II-OPR-03.08. Covers: II-01, II-02, II-OPR-01, II-OPR-02, II-OPR-03, II-OPR-05, II-AC-02, II-AC-12; final acceptance: II-AC-02, II-AC-10, II-AC-11, II-AC-12. Reuse and prerequisites: W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-WIRE; C-PROD; C-RUN; canonical owner: Reference host / verification (supporting: W2 contracts plus existing planner, tools, evidence, verification and recovery); B-1..B-12.
- **Depends:** none; soft: IIS-W2-02..IIS-W2-05.
- **Evidence inputs (non-scheduling):** IIS-W2-02..IIS-W2-05; accepted after ENV-QUALIFIED and GATE-II-ARCH (IIS-W1-08, IIS-W1-09).
- **Results:** Reproducible two-case run bundle, plan/goal/receipt lineage, timings, model-call count, oracle and incomplete/denied case results.
- **Acceptance:** End-to-end accepted goal, plan, execution, evidence and verified result. Positive oracle: Goal to verified outcome works with real mechanisms; deterministic case requires no unnecessary LLM; missing mandatory evidence yields incomplete result. Negative oracle: Reject mocks as E2E proof, unauthorized effects, private harness and later-wave dependencies. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE, V-RUN; Reproducible two-case run bundle, plan/goal/receipt lineage, timings, model-call count, oracle and incomplete/denied case results; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Goal to verified outcome works with real mechanisms; deterministic case requires no unnecessary LLM; missing mandatory evidence yields incomplete result. Negative: Reject mocks as E2E proof, unauthorized effects, private harness and later-wave dependencies. Regression: W2 contracts plus existing planner, tools, evidence, verification and recovery. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: A fragile slice poisons later qualification; keep previous admitted paths, stop expansion until required slice works.
- **Sources:** MP line 978; acceptance criteria 9 (II-W2-06); requirement trace 8.

#### IIS-W2-07 EXIT-W2 wave qualification
- **Legacy refs:** EXIT-W2 (MP 5, 12), ENTRY of the next stage.
- **Goal:** Stage W2 is qualified: all its tasks accepted and the W2 wave-qualification run recorded on the wave population, so that results of the next stage may be accepted (acceptance criteria 7). Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Wave-qualification run of W2 on the sealed wave population under the measurement protocol locked by IIS-W1-07; integrated regression of W1 baseline behaviour; record by the wave evidence owner (Execution). Excluded: gate decision (taken only at the gates), use of the held-out population.
- **Requirements:** Acceptance criteria 7 (entry and exit of W2); measurement rule 8 (re-run affected workloads after each wave); progress evidence for II-AC-01, II-AC-02.
- **Contracts:** C-RUN; C-BENCH; B-7, B-8.
- **Depends:** IIS-W1-08, IIS-W1-09, IIS-W2-01..IIS-W2-06.
- **Results:** W2 wave-qualification record (raw results, exact SHA, thresholds applied, regressions).
- **Acceptance:** Every W2 task accepted; the wave run meets the locked W2 wave thresholds with raw evidence assessed by a party other than the producer; no regression of W1 baseline behaviour; record exists before any task of the next stage is accepted.
- **Evidence:** V-RUN; V-BENCH.
- **Sources:** MP 5, 12; acceptance criteria 7; requirement trace 12.2 (IX-R04).

---

### Stage W3 – Planning, reasoning and plan revision

**Results:** IX-R05. **Acceptance entry:** qualified W2. **Exit:** qualified planning and cognition.

#### IIS-W3-01 Improve Nexus plan generation
- **Legacy refs:** II-W3-01 (IX-R05).
- **Goal:** Improve existing Nexus plan proposals on sealed baseline task types. Expected class: EXTENSION_REQUIRED.
- **Scope:** Improve existing Nexus plan proposals on sealed baseline task types; use eligible capabilities, dependencies, expected evidence and bounded resource estimates. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-02, II-OPR-02, II-AC-03; final acceptance: II-AC-03. Reuse and prerequisites: W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Cognition (supporting: Cognition, NexusPlan validators and routing); B-1..B-12.
- **Depends:** none; soft: IIS-W2-01..IIS-W2-03.
- **Evidence inputs (non-scheduling):** IIS-W2-01..IIS-W2-07; accepted after EXIT-W2 (IIS-W2-07).
- **Results:** Matched plan-quality trials, proposed/accepted plan records, latency and fallback counts.
- **Acceptance:** Measurable improvement on baseline plan cases. Positive oracle: Plan correctness improves without losing criteria, permissions or budget compliance. Negative oracle: Reject unqualified capability, invalid graph and claiming improvement from easy tasks only. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Matched plan-quality trials, proposed/accepted plan records, latency and fallback counts; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Plan correctness improves without losing criteria, permissions or budget compliance. Negative: Reject unqualified capability, invalid graph and claiming improvement from easy tasks only. Regression: Cognition, NexusPlan validators and routing. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Planner drift may degrade reliable deterministic cases; retain previous qualified strategy.
- **Sources:** MP line 1020; acceptance criteria 9 (II-W3-01); requirement trace 8.

#### IIS-W3-02 Iterative plan validation and repair
- **Legacy refs:** II-W3-02 (IX-R05).
- **Goal:** Perform bounded repair of invalid structured plans and choose configured valid fallback or explicit stop. Expected class: EXTENSION_REQUIRED.
- **Scope:** Perform bounded repair of invalid structured plans and choose configured valid fallback or explicit stop. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-06.02. Covers: II-02, II-OPR-02, II-OPR-06, II-AC-03; final acceptance: II-AC-03, II-AC-07. Reuse and prerequisites: W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Cognition / validators (supporting: Cognition validators and Execution admission); B-1..B-12.
- **Depends:** none; soft: IIS-W3-01.
- **Evidence inputs (non-scheduling):** IIS-W3-01; accepted after EXIT-W2 (IIS-W2-07).
- **Results:** Invalid-plan fixtures, repair attempt history, validation and fallback verdicts.
- **Acceptance:** Invalid plan rejected; bounded repair and valid fallback behavior. Positive oracle: Recoverable malformed plan becomes valid before admission within limits. Negative oracle: Reject executing invalid plan, weakening validation or unlimited repair loops. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Invalid-plan fixtures, repair attempt history, validation and fallback verdicts; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Recoverable malformed plan becomes valid before admission within limits. Negative: Reject executing invalid plan, weakening validation or unlimited repair loops. Regression: Cognition validators and Execution admission. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Repair may hide invalid semantics; revert repair strategy and keep validator strict.
- **Sources:** MP line 1062; acceptance criteria 9 (II-W3-02); requirement trace 8.

#### IIS-W3-03 Dynamic decomposition
- **Legacy refs:** II-W3-03 (IX-R05).
- **Goal:** Decompose unseen objectives into capability-oriented steps, inputs, outputs, dependencies and evidence without a complete manual graph. Expected class: EXTENSION_REQUIRED.
- **Scope:** Decompose unseen objectives into capability-oriented steps, inputs, outputs, dependencies and evidence without a complete manual graph. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-02, II-OPR-02, II-OPR-06, II-AC-03; final acceptance: II-AC-03. Reuse and prerequisites: W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Cognition (supporting: NexusPlan, catalog and planner); B-1..B-12.
- **Depends:** none; soft: IIS-W3-02.
- **Evidence inputs (non-scheduling):** IIS-W3-02; accepted after EXIT-W2 (IIS-W2-07).
- **Results:** Wave-held-out decomposition proposals disjoint from final W9 population, independent rubric and dependency validation.
- **Acceptance:** Unseen goal decomposed without complete manual graph. Positive oracle: Novel goal covers all required work and valid order with reasonable resource estimates. Negative oracle: Reject missing criterion, invented capability, cyclic dependency or unjustified decomposition. Reject final W9 population exposure or equivalent task reuse. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Wave-held-out decomposition proposals disjoint from final W9 population, independent rubric and dependency validation; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Novel goal covers all required work and valid order with reasonable resource estimates. Negative: Reject missing criterion, invented capability, cyclic dependency or unjustified decomposition. Use wave qualification only under MP §9; verify disjointness and no final reveal. Regression: NexusPlan, catalog and planner. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Over-decomposition increases cost or loses scope; retain validated previous plan method.
- **Sources:** MP line 1104; acceptance criteria 9 (II-W3-03); requirement trace 8.

#### IIS-W3-04 Dependency and ordering revision
- **Legacy refs:** II-W3-04 (IX-R05).
- **Goal:** Version accepted/proposed topology and dependency revisions. Expected class: EXTENSION_REQUIRED.
- **Scope:** Version accepted/proposed topology and dependency revisions; invalidate affected artifacts and settle or cancel affected active nodes through owners. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-05.03, II-OPR-06.03. Covers: II-02, II-OPR-02, II-OPR-06, II-AC-03, II-INV-03, II-OPR-05; final acceptance: II-AC-03, II-AC-07. Reuse and prerequisites: W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Orchestration / Execution (supporting: Orchestration, Execution, Cognition and proof lineage); B-1..B-12.
- **Depends:** none; soft: IIS-W3-03.
- **Evidence inputs (non-scheduling):** IIS-W3-03; accepted after EXIT-W2 (IIS-W2-07).
- **Results:** Before/after graph, invalidation map, version/authorization checks and receipts.
- **Acceptance:** Valid revision preserves unaffected work; stale/cyclic revision denied. Positive oracle: Preserve unaffected verified work, re-admit changed effects and enforce remaining budget. Negative oracle: Reject stale/cyclic revision, orphan evidence, overwriting active nodes and unapproved permission change. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Before/after graph, invalidation map, version/authorization checks and receipts; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Preserve unaffected verified work, re-admit changed effects and enforce remaining budget. Negative: Reject stale/cyclic revision, orphan evidence, overwriting active nodes and unapproved permission change. Regression: Orchestration, Execution, Cognition and proof lineage. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Concurrent revisions may duplicate effects; restore prior accepted revision only through canonical version control and reconcile active work.
- **Sources:** MP line 1146; acceptance criteria 9 (II-W3-04); requirement trace 8.

#### IIS-W3-05 Three-plane cognition integration
- **Legacy refs:** II-W3-05 (IX-R05).
- **Goal:** Bind strategic, agent-step and tool cognition feedback via existing typed carriers. Expected class: WIRING_REQUIRED.
- **Scope:** Bind strategic, agent-step and tool cognition feedback via existing typed carriers; maintain distinct decision owners. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-05.02. Covers: II-03, II-OPR-02, II-OPR-06, II-OPR-05; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Cognition / UAEP / tools (supporting: Nexus, UAEP, ToolRuntime and Decision System); B-1..B-12.
- **Depends:** none; soft: IIS-W3-01.
- **Evidence inputs (non-scheduling):** IIS-W3-01; accepted after EXIT-W2 (IIS-W2-07).
- **Results:** Three-plane trace of structured proposals, feedback, reasons and accepted revisions.
- **Acceptance:** Typed cross-plane feedback and evidence, no owner conflation. Positive oracle: Local evidence challenges strategy without granting authority or micromanaging tool execution. Negative oracle: Reject direct topology mutation by child, untrusted prompt as policy and private reasoning capture. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Three-plane trace of structured proposals, feedback, reasons and accepted revisions; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Local evidence challenges strategy without granting authority or micromanaging tool execution. Negative: Reject direct topology mutation by child, untrusted prompt as policy and private reasoning capture. Regression: Nexus, UAEP, ToolRuntime and Decision System. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Cross-plane authority conflation; remove new wiring while retaining existing typed boundaries.
- **Sources:** MP line 1188; acceptance criteria 9 (II-W3-05); requirement trace 8.

#### IIS-W3-06 Non-progress detection
- **Legacy refs:** II-W3-06 (IX-R05).
- **Goal:** Detect repeated unproductive plans, tool attempts and absence of criterion progress. Expected class: EXTENSION_REQUIRED.
- **Scope:** Detect repeated unproductive plans, tool attempts and absence of criterion progress; distinguish slow valid work from stagnation. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-03.04, II-OPR-06.13. Covers: II-02, II-OPR-02, II-OPR-03, II-OPR-05, II-OPR-06, II-AC-07; final acceptance: II-AC-07, II-AC-11. Reuse and prerequisites: W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Execution / diagnostics / Cognition (supporting: Execution, diagnostics and Cognition); B-1..B-12.
- **Depends:** none; soft: IIS-W3-02.
- **Evidence inputs (non-scheduling):** IIS-W3-02; accepted after EXIT-W2 (IIS-W2-07).
- **Results:** Controlled stagnation and slow-success traces, attempt budgets and planning overhead measurements.
- **Acceptance:** Repeated unproductive strategy detected; bounded alternative or stop. Positive oracle: Repeated non-progress triggers bounded permitted alternative or precise stop; slow productive work continues. Negative oracle: Reject endless replanning, identical retries and premature stopping of productive work. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Controlled stagnation and slow-success traces, attempt budgets and planning overhead measurements; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Repeated non-progress triggers bounded permitted alternative or precise stop; slow productive work continues. Negative: Reject endless replanning, identical retries and premature stopping of productive work. Regression: Execution, diagnostics and Cognition. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: False stagnation can stop valid work; revert threshold/profile under existing version control.
- **Sources:** MP line 1230; acceptance criteria 9 (II-W3-06); requirement trace 8.

#### IIS-W3-07 EXIT-W3 wave qualification
- **Legacy refs:** EXIT-W3 (MP 5, 12), ENTRY of the next stage.
- **Goal:** Stage W3 is qualified: all its tasks accepted and the W3 wave-qualification run recorded on the wave population, so that results of the next stage may be accepted (acceptance criteria 7). Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Wave-qualification run of W3 on the sealed wave population under the measurement protocol locked by IIS-W1-07; integrated regression of the qualified W2 slice; record by the wave evidence owner (Cognition). Excluded: gate decision (taken only at the gates), use of the held-out population.
- **Requirements:** Acceptance criteria 7 (entry and exit of W3); measurement rule 8 (re-run affected workloads after each wave); progress evidence for II-AC-03.
- **Contracts:** C-RUN; C-BENCH; B-7, B-8.
- **Depends:** IIS-W2-07, IIS-W3-01..IIS-W3-06.
- **Results:** W3 wave-qualification record (raw results, exact SHA, thresholds applied, regressions).
- **Acceptance:** Every W3 task accepted; the wave run meets the locked W3 wave thresholds with raw evidence assessed by a party other than the producer; no regression of the qualified W2 slice; record exists before any task of the next stage is accepted.
- **Evidence:** V-RUN; V-BENCH.
- **Sources:** MP 5, 12; acceptance criteria 7; requirement trace 12.2 (IX-R05).

---

### Stage W4 – Agent team collaboration

**Results:** IX-R06. **Acceptance entry:** qualified W2 and W3 (conservative integration sequence). **Exit:** qualified collaboration; GATE-II-CORE recorded.

#### IIS-W4-01 Capability-based agent selection
- **Legacy refs:** II-W4-01 (IX-R06).
- **Goal:** Select heterogeneous eligible agent definitions by capability, role, trust, permissions, availability and profile. Expected class: EXTENSION_REQUIRED.
- **Scope:** Select heterogeneous eligible agent definitions by capability, role, trust, permissions, availability and profile. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification. Wave entry is the conservative integration sequence of the source (qualified W2 and W3).
- **Requirements:** Atomic obligations: II-OPR-05.04. Covers: II-04, II-OPR-02, II-AC-04, II-OPR-05; final acceptance: II-AC-04, II-AC-09. Reuse and prerequisites: W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Agent assembly/catalog (supporting: Agent assembly, catalog, Governance); B-1..B-12.
- **Depends:** none; soft: IIS-W2-02, IIS-W2-03, IIS-W3-01.
- **Evidence inputs (non-scheduling):** IIS-W2-01..IIS-W2-06, IIS-W3-07; accepted after EXIT-W3 (IIS-W3-07).
- **Results:** Selection fixture with catalog candidates, selected roles and rejected alternatives. Chosen/rejected agent or tool candidates respectively with eligibility, selection reason and distinct admission evidence (II-OPR-05.04); combine only at qualification.
- **Acceptance:** Eligible heterogeneous roles selected; unqualified agent refused. Positive oracle: Admitted roles jointly cover objective; unavailable or unsuitable agents excluded. Negative oracle: Reject unqualified agent, arbitrary import, treating role as principal or visibility as admission. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Selection fixture with catalog candidates, selected roles and rejected alternatives; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Chosen/rejected candidate and actual admission trace for its own domain, correlated to goal/plan. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Admitted roles jointly cover objective; unavailable or unsuitable agents excluded. Negative: Reject unqualified agent, arbitrary import, treating role as principal or visibility as admission. Regression: Agent assembly, catalog, Governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Bad selection creates privilege or competence gaps; retain configured qualified team.
- **Sources:** MP line 1272; acceptance criteria 9 (II-W4-01); requirement trace 8.

#### IIS-W4-02 Delegation and responsibility hierarchy
- **Legacy refs:** II-W4-02 (IX-R06).
- **Goal:** Map delegation to accepted topology, canonical child admission, scope, task and execution identities. Expected class: WIRING_REQUIRED.
- **Scope:** Map delegation to accepted topology, canonical child admission, scope, task and execution identities. Each child request passes the non-disableable configured ExecutionAuthorityPolicy checkpoint before admission; Governance decisions remain separate; default strict strategy when none explicitly configured. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-04, II-OPR-02, II-AC-04; final acceptance: II-AC-04. Reuse and prerequisites: W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Orchestration / Execution (supporting: Orchestration, Execution and Governance. ExecutionAuthorityPolicy and Governance, with Execution as admission owner); B-1..B-12.
- **Depends:** none; soft: IIS-W4-01.
- **Evidence inputs (non-scheduling):** IIS-W4-01; accepted after EXIT-W3 (IIS-W3-07).
- **Results:** Parent/child admission records and delegation graph with denied cases. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence.
- **Acceptance:** Canonical child admission, scope and identity tests. Positive oracle: Child receives authority resolved by the configured policy (strict narrowing by default), with bounded budget and causal identity. Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Negative oracle: Reject direct agent invocation, forged parent, scope or authority propagation outside the resolved authorization. Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Parent/child admission records and delegation graph with denied cases; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Child receives authority resolved by the configured policy (strict narrowing by default), with bounded budget and causal identity. Negative: Reject direct agent invocation, forged parent, scope or authority propagation outside the resolved authorization. Additional mandatory oracle: Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Negative: Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy. Regression: Orchestration, Execution and Governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Delegation bypass; remove new topology route and preserve canonical child admission.
- **Sources:** MP line 1314; acceptance criteria 9 (II-W4-02); requirement trace 8.

#### IIS-W4-03 SharedTaskContext and artifact cooperation
- **Legacy refs:** II-W4-03 (IX-R06).
- **Goal:** Share permitted artifacts through existing SharedTaskContext and context owners with goal/task/revision provenance. Expected class: WIRING_REQUIRED.
- **Scope:** Share permitted artifacts through existing SharedTaskContext and context owners with goal/task/revision provenance. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-05, II-OPR-02, II-OPR-05, II-AC-04; final acceptance: II-AC-04. Reuse and prerequisites: W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Nexus / Context / evidence (supporting: Context, Memory, evidence and Nexus); B-1..B-12.
- **Depends:** none; soft: IIS-W4-02.
- **Evidence inputs (non-scheduling):** IIS-W4-02; accepted after EXIT-W3 (IIS-W3-07).
- **Results:** Producer/consumer artifact trace and tenant/ACL fixtures.
- **Acceptance:** Scoped artifact reuse without cross-tenant leakage. Positive oracle: Authorized downstream agent reads relevant current artifact with provenance. Negative oracle: Reject stale, foreign-tenant or unauthorized reference and mutation of authoritative source. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Producer/consumer artifact trace and tenant/ACL fixtures; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Authorized downstream agent reads relevant current artifact with provenance. Negative: Reject stale, foreign-tenant or unauthorized reference and mutation of authoritative source. Regression: Context, Memory, evidence and Nexus. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Leakage or stale artifacts corrupt outcomes; revoke affected sharing and retain scoped stores.
- **Sources:** MP line 1356; acceptance criteria 9 (II-W4-03); requirement trace 8.

#### IIS-W4-04 Typed questions, answers and handoffs
- **Legacy refs:** II-W4-04 (IX-R06).
- **Goal:** Bind typed questions, answers, critique and handoffs to admitted participants, correlation and accepted revision. Expected class: EXTENSION_REQUIRED.
- **Scope:** Bind typed questions, answers, critique and handoffs to admitted participants, correlation and accepted revision. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification. Implements the II-INV-05 message extension in the owner fixed by IIS-W1-04 (X-22).
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-05, II-OPR-02, II-OPR-05, II-AC-04, II-INV-05; final acceptance: II-AC-04. Reuse and prerequisites: W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Orchestration/Nexus owner (supporting: Nexus coordination, SharedTaskContext, Governance); B-1..B-12.
- **Depends:** none; soft: IIS-W4-03.
- **Evidence inputs (non-scheduling):** IIS-W4-03; accepted after EXIT-W3 (IIS-W3-07).
- **Results:** Message lifecycle and replay/ordering trace with recipient scope checks.
- **Acceptance:** Causal, scoped communication; replay/stale message negative tests. Positive oracle: Question/evidence exchange and handoff integrate without direct tool execution. Negative oracle: Reject duplicate/stale/foreign message and permission-bearing message content. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Message lifecycle and replay/ordering trace with recipient scope checks; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Question/evidence exchange and handoff integrate without direct tool execution. Negative: Reject duplicate/stale/foreign message and permission-bearing message content. Regression: Nexus coordination, SharedTaskContext, Governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Replay may duplicate work; withdraw unsafe protocol extension and reconcile admitted tasks.
- **Sources:** MP line 1398; acceptance criteria 9 (II-W4-04); requirement trace 8.

#### IIS-W4-05 Conflict and disagreement resolution
- **Legacy refs:** II-W4-05 (IX-R06).
- **Goal:** Use Decision Deliberation and Verification to reconcile competing admissible evidence, preserving disagreement and evidence. Expected class: WIRING_REQUIRED.
- **Scope:** Use Decision Deliberation and Verification to reconcile competing admissible evidence, preserving disagreement and evidence. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-06.09. Covers: II-05, II-OPR-02, II-OPR-05, II-AC-04, II-OPR-06; final acceptance: II-AC-04, II-AC-07. Reuse and prerequisites: W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Decision Deliberation / verification (supporting: Decision System, evidence and domain acceptance); B-1..B-12.
- **Depends:** none; soft: IIS-W4-04.
- **Evidence inputs (non-scheduling):** IIS-W4-04; accepted after EXIT-W3 (IIS-W3-07).
- **Results:** Conflict fixture, adjudication record, final accepted or unresolved verdict.
- **Acceptance:** Conflicting evidence resolved or explicitly escalated. Positive oracle: Correct resolution or precise escalation when evidence cannot justify selection. Negative oracle: Reject convenient majority vote without proof and suppressing contrary evidence. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Conflict fixture, adjudication record, final accepted or unresolved verdict; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Correct resolution or precise escalation when evidence cannot justify selection. Negative: Reject convenient majority vote without proof and suppressing contrary evidence. Regression: Decision System, evidence and domain acceptance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: False consensus; retain all competing artifacts and revert unqualified evaluator strategy.
- **Sources:** MP line 1440; acceptance criteria 9 (II-W4-05); requirement trace 8.

#### IIS-W4-06 Dynamic team replacement
- **Legacy refs:** II-W4-06 (IX-R06).
- **Goal:** Replace failed or unavailable role with qualified alternative through existing assembly and topology authority. Expected class: EXTENSION_REQUIRED.
- **Scope:** Replace failed or unavailable role with qualified alternative through existing assembly and topology authority; settle old assignment. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-06.04. Covers: II-04, II-OPR-02, II-OPR-05, II-OPR-06, II-AC-04; final acceptance: II-AC-04, II-AC-07. Reuse and prerequisites: W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Assembly / Orchestration (supporting: Assembly, Orchestration, Execution lifecycle); B-1..B-12.
- **Depends:** none; soft: IIS-W4-01, IIS-W4-02.
- **Evidence inputs (non-scheduling):** IIS-W4-01, IIS-W4-02; accepted after EXIT-W3 (IIS-W3-07).
- **Results:** Failure and replacement trace, unchanged scope and attempt ownership receipts.
- **Acceptance:** Qualified substitute, unchanged authority, no duplicate running work. Positive oracle: Replacement completes required work without concurrent duplicate execution. Negative oracle: Reject unauthorized replacement, stale assignment and loss of valid artifacts. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Failure and replacement trace, unchanged scope and attempt ownership receipts; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Replacement completes required work without concurrent duplicate execution. Negative: Reject unauthorized replacement, stale assignment and loss of valid artifacts. Regression: Assembly, Orchestration, Execution lifecycle. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Duplicate active agent effects; cancel or reconcile prior assignment before replacement.
- **Sources:** MP line 1482; acceptance criteria 9 (II-W4-06); requirement trace 8.

#### IIS-W4-07 Local blocker isolation and safe parallelism
- **Legacy refs:** II-W4-07 (IX-R06).
- **Goal:** Isolate blocked branches and schedule independent work with bounded fan-out/fan-in, cancellation, dependency and existing aggregate limits. Expected class: EXTENSION_REQUIRED.
- **Scope:** Isolate blocked branches and schedule independent work with bounded fan-out/fan-in, cancellation, dependency and existing aggregate limits. Reuse canonical Budget subsystem for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation; Execution coordinates, Capacity owns infrastructure admission and AW owns worker envelope. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-02.03, II-OPR-03.05, II-OPR-03.13, II-OPR-04.07. Covers: II-05, II-OPR-02, II-OPR-03, II-OPR-04, II-OPR-05, II-OPR-06, II-AC-04; final acceptance: II-AC-04, II-AC-10, II-AC-11. Reuse and prerequisites: W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Nexus / Execution / capacity (supporting: Nexus, Execution, capacity and existing budget mechanisms. Budget as canonical accounting and enforcement owner; Execution coordinates; Capacity and AW retain scoped envelopes); B-1..B-12.
- **Depends:** none; soft: IIS-W3-04, IIS-W4-02.
- **Evidence inputs (non-scheduling):** IIS-W3-04, IIS-W4-02; accepted after EXIT-W3 (IIS-W3-07).
- **Results:** Concurrent graph traces, independent completion, cancellation and parent allocation observations; communication overhead and duplicate-work measurement. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Acceptance:** Unrelated work continues; dependencies, cancellation and aggregate limits respected. Positive oracle: Unrelated branch continues, dependent branch waits, shared limits remain enforced and results merge by criteria. Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative oracle: Reject dependency violation, unbounded fan-out, starvation, leaked reservations and duplicate merge effects. Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Concurrent graph traces, independent completion, cancellation and parent allocation observations; communication overhead and duplicate-work measurement; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Unrelated branch continues, dependent branch waits, shared limits remain enforced and results merge by criteria. Negative: Reject dependency violation, unbounded fan-out, starvation, leaked reservations and duplicate merge effects. Additional mandatory oracle: Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative: Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting. Regression: Nexus, Execution, capacity and existing budget mechanisms. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Race and overcommit; revert affected scheduling policy and drain/reconcile admitted work safely.
- **Sources:** MP line 1524; acceptance criteria 9 (II-W4-07); requirement trace 8.

#### IIS-W4-08 GATE-II-CORE decision
- **Legacy refs:** GATE-II-CORE, EXIT-W2, EXIT-W3, EXIT-W4 (MP 5, 12), DEC-01.
- **Goal:** Goal execution, cognition and team collaboration are integrated and qualified; the Operator opens GATE-II-CORE. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Wave qualification run of W4 (EXIT-W4) on the wave population; W2 and W3 wave records (IIS-W2-07, IIS-W3-07) consumed; integrated regression of earlier behaviour; gate dossier by the evidence owner (Execution / Cognition / Orchestration); Operator decision.
- **Requirements:** GATE-II-CORE definition; II-AC-02..04 progress evidence; measurement rule 8 (re-run affected workloads after each wave).
- **Contracts:** C-RUN; C-BENCH; C-DEC; DEC-01.
- **Depends:** IIS-W2-07, IIS-W3-07, IIS-W4-01..IIS-W4-07.
- **Results:** W4 wave qualification record; GATE-II-CORE decision record.
- **Acceptance:** IIS-W2-07 and IIS-W3-07 recorded; every W4 task accepted; the W4 wave run passes the locked wave thresholds with raw evidence; no regression of earlier qualified behaviour; Operator gate record exists.
- **Evidence:** V-RUN; V-BENCH; V-DEC.
- **Sources:** MP 5, 12 (3449); trace 12.1.

---

### Stage W5 – Tools, context, model routing and resource budgets

**Results:** IX-R07. **Acceptance entry:** GATE-II-CORE. **Exit:** qualified tool, context and resource mechanisms.

#### IIS-W5-01 Tool selection quality
- **Legacy refs:** II-W5-01 (IX-R07).
- **Goal:** Rank goal-relevant permitted tools using qualified catalog/profile criteria and existing tool cognition. Expected class: EXTENSION_REQUIRED.
- **Scope:** Rank goal-relevant permitted tools using qualified catalog/profile criteria and existing tool cognition. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-06.11, II-OPR-03.11, II-OPR-05.04. Covers: II-03, II-06, II-OPR-02, II-AC-05, II-OPR-03, II-OPR-05, II-OPR-06; final acceptance: II-AC-05, II-AC-07. Reuse and prerequisites: W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Tool cognition (supporting: Tools, skills, MCP, catalog and Governance); B-1..B-12.
- **Depends:** none; soft: IIS-W3-05.
- **Evidence inputs (non-scheduling):** IIS-W3-01..IIS-W3-06, IIS-W4-01..IIS-W4-08; accepted after GATE-II-CORE (IIS-W4-08).
- **Results:** Adjudicated selection trials with distractors, refusal and abstention counts. Chosen/rejected agent or tool candidates respectively with eligibility, selection reason and distinct admission evidence (II-OPR-05.04); combine only at qualification.
- **Acceptance:** Accuracy and permitted-candidate measurements. Positive oracle: Appropriate permitted tool or justified abstention selected, measured against locked rubric. Negative oracle: Reject unauthorized tool selection as executable, invalid modality and hidden vendor choice. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Adjudicated selection trials with distractors, refusal and abstention counts; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Chosen/rejected candidate and actual admission trace for its own domain, correlated to goal/plan. Canonical model/tool invocation counts for the relevant domain, including retry/repair/verification, with workload denominator; II-OPR-03.11. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Appropriate permitted tool or justified abstention selected, measured against locked rubric. Negative: Reject unauthorized tool selection as executable, invalid modality and hidden vendor choice. Regression: Tools, skills, MCP, catalog and Governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Selection bias can enable unsafe tools; retain qualified selector configuration.
- **Sources:** MP line 1566; acceptance criteria 9 (II-W5-01); requirement trace 8.

#### IIS-W5-02 Intelligent tool operation composition
- **Legacy refs:** II-W5-02 (IX-R07).
- **Goal:** Compose dependency-valid tool sequences and safe batches with preconditions, deadlines, idempotency and individual admission. Expected class: EXTENSION_REQUIRED.
- **Scope:** Compose dependency-valid tool sequences and safe batches with preconditions, deadlines, idempotency and individual admission. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-03.11. Covers: II-06, II-OPR-02, II-AC-05, II-OPR-03; final acceptance: II-AC-05. Reuse and prerequisites: W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Tools / UAEP (supporting: ToolRuntime, UAEP and effect lifecycle); B-1..B-12.
- **Depends:** none; soft: IIS-W5-01.
- **Evidence inputs (non-scheduling):** IIS-W5-01; accepted after GATE-II-CORE (IIS-W4-08).
- **Results:** Sequence graph, per-invocation receipts and bounded concurrency trace.
- **Acceptance:** Dependency-valid, bounded sequences and batches. Positive oracle: Independent calls may run in parallel; dependent effects wait for validated inputs. Negative oracle: Reject forbidden operation hidden in batch, unsafe parallel effects and invalid argument propagation. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Sequence graph, per-invocation receipts and bounded concurrency trace; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Canonical model/tool invocation counts for the relevant domain, including retry/repair/verification, with workload denominator; II-OPR-03.11. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Independent calls may run in parallel; dependent effects wait for validated inputs. Negative: Reject forbidden operation hidden in batch, unsafe parallel effects and invalid argument propagation. Regression: ToolRuntime, UAEP and effect lifecycle. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Batch partial failure may obscure effects; settle individual receipts and revert composition policy.
- **Sources:** MP line 1608; acceptance criteria 9 (II-W5-02); requirement trace 8.

#### IIS-W5-03 Result verification and alternatives
- **Legacy refs:** II-W5-03 (IX-R07).
- **Goal:** Verify results with schema, deterministic invariants, sources or receipts. Expected class: EXTENSION_REQUIRED.
- **Scope:** Verify results with schema, deterministic invariants, sources or receipts; choose independently permitted alternatives on recoverable failure. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-06.08, II-OPR-03.11. Covers: II-06, II-OPR-02, II-OPR-05, II-OPR-06, II-AC-05, II-OPR-03; final acceptance: II-AC-05, II-AC-07. Reuse and prerequisites: W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Tools / verification (supporting: Tools, ERL and Decision Verification); B-1..B-12.
- **Depends:** none; soft: IIS-W5-01.
- **Evidence inputs (non-scheduling):** IIS-W5-01; accepted after GATE-II-CORE (IIS-W4-08).
- **Results:** Malformed-result fixtures, validation decisions and alternative invocation receipts.
- **Acceptance:** Incorrect results rejected; permitted alternative recovers. Positive oracle: Bad output rejected, permitted alternative produces oracle-valid result. Negative oracle: Reject fabricated success, blind retry of unknown external effect and unauthorized fallback. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Malformed-result fixtures, validation decisions and alternative invocation receipts; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Canonical model/tool invocation counts for the relevant domain, including retry/repair/verification, with workload denominator; II-OPR-03.11. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Bad output rejected, permitted alternative produces oracle-valid result. Negative: Reject fabricated success, blind retry of unknown external effect and unauthorized fallback. Regression: Tools, ERL and Decision Verification. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: False result acceptance propagates downstream; fail closed and restore prior validator.
- **Sources:** MP line 1650; acceptance criteria 9 (II-W5-03); requirement trace 8.

#### IIS-W5-04 Dynamic context distribution
- **Legacy refs:** II-W5-04 (IX-R07).
- **Goal:** Distribute goal and task context per agent with scoped retrieval, references, freshness and token constraints. Expected class: WIRING_REQUIRED.
- **Scope:** Distribute goal and task context per agent with scoped retrieval, references, freshness and token constraints. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.04. Covers: II-07, II-OPR-02, II-OPR-05, II-AC-06, II-OPR-01; final acceptance: II-AC-06. Reuse and prerequisites: W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Context Engineering / UCL (supporting: Context Engineering, UCL, Memory and RAG); B-1..B-12.
- **Depends:** none; soft: IIS-W4-03, IIS-W5-01.
- **Evidence inputs (non-scheduling):** IIS-W5-01; accepted after GATE-II-CORE (IIS-W4-08).
- **Results:** Context assembly manifests and scoped retrieval/denial traces.
- **Acceptance:** Relevant, scoped per-agent context and references. Positive oracle: Relevant required evidence available to each role without unnecessary sensitive data. Negative oracle: Reject foreign tenant, stale references, untrusted instructions as authority and over-budget context. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Context assembly manifests and scoped retrieval/denial traces; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Relevant required evidence available to each role without unnecessary sensitive data. Negative: Reject foreign tenant, stale references, untrusted instructions as authority and over-budget context. Regression: Context Engineering, UCL, Memory and RAG. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Context leakage or loss; revert assembly policy and preserve original source records.
- **Sources:** MP line 1692; acceptance criteria 9 (II-W5-04); requirement trace 8.

#### IIS-W5-05 Evidence-preserving compaction
- **Legacy refs:** II-W5-05 (IX-R07).
- **Goal:** Compact working context using existing owners while preserving provenance, criterion evidence, uncertainty and required references. Expected class: EXTENSION_REQUIRED.
- **Scope:** Compact working context using existing owners while preserving provenance, criterion evidence, uncertainty and required references. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-03.10. Covers: II-07, II-OPR-02, II-OPR-03, II-OPR-05, II-AC-06; final acceptance: II-AC-06, II-AC-11. Reuse and prerequisites: W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Context / Memory (supporting: UCL, Memory and evidence retention); B-1..B-12.
- **Depends:** none; soft: IIS-W5-04.
- **Evidence inputs (non-scheduling):** IIS-W5-04; accepted after GATE-II-CORE (IIS-W4-08).
- **Results:** Matched compact/uncompacted trials, token counts, source recovery and oracle comparisons.
- **Acceptance:** Lower token cost without required evidence loss. Positive oracle: Token use decreases within locked quality bound; necessary evidence remains recoverable. Negative oracle: Reject lossy summary replacing authoritative facts or removing mandatory contradictory evidence. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Matched compact/uncompacted trials, token counts, source recovery and oracle comparisons; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Token use decreases within locked quality bound; necessary evidence remains recoverable. Negative: Reject lossy summary replacing authoritative facts or removing mandatory contradictory evidence. Regression: UCL, Memory and evidence retention. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Silent evidence loss; retain originals, disable unqualified compaction profile.
- **Sources:** MP line 1734; acceptance criteria 9 (II-W5-05); requirement trace 8.

#### IIS-W5-06 Task-appropriate model routing
- **Legacy refs:** II-W5-06 (IX-R07).
- **Goal:** Route models by eligible profile, task complexity, quality, availability and cost. Expected class: WIRING_REQUIRED.
- **Scope:** Route models by eligible profile, task complexity, quality, availability and cost; prove replaceability without hidden fallback. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-03.11, II-OPR-06.01. Covers: II-12, II-OPR-02, II-OPR-03, II-OPR-05, II-INV-11, II-OPR-06; final acceptance: II-AC-07, II-AC-11. Reuse and prerequisites: W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Model routing / AHI (supporting: LLM adapters, routing, AHI and policy); B-1..B-12.
- **Depends:** none; soft: IIS-W5-01.
- **Evidence inputs (non-scheduling):** IIS-W5-01; accepted after GATE-II-CORE (IIS-W4-08).
- **Results:** Profile-matched trials, routing decisions, quota/failure traces and cost-quality comparison.
- **Acceptance:** Profile-driven model selection; replaceability and cost/quality evidence. Positive oracle: Permitted alternate profile meets declared quality; deterministic path unaffected by unavailable model when applicable. Negative oracle: Reject hardcoded vendor, unqualified fallback or silent permission expansion. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Profile-matched trials, routing decisions, quota/failure traces and cost-quality comparison; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Canonical model/tool invocation counts for the relevant domain, including retry/repair/verification, with workload denominator; II-OPR-03.11. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Permitted alternate profile meets declared quality; deterministic path unaffected by unavailable model when applicable. Negative: Reject hardcoded vendor, unqualified fallback or silent permission expansion. Regression: LLM adapters, routing, AHI and policy. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Routing may change cost or accuracy; roll back versioned profile.
- **Sources:** MP line 1776; acceptance criteria 9 (II-W5-06); requirement trace 8.

#### IIS-W5-07 Aggregate cost and execution budget
- **Legacy refs:** II-W5-07 (IX-R07).
- **Goal:** Enforce shared parent cost/time/token/attempt allocations across concurrent children. Expected class: WIRING_REQUIRED.
- **Scope:** Enforce shared parent cost/time/token/attempt allocations across concurrent children; reserve, settle and reconcile through existing owners. Reuse canonical Budget subsystem for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation; Execution coordinates, Capacity owns infrastructure admission and AW owns worker envelope. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-03.12, II-OPR-04.12, II-OPR-05.08, II-OPR-06.12. Covers: II-12, II-OPR-02, II-OPR-03, II-OPR-04, II-OPR-05, II-INV-09, II-OPR-06; final acceptance: II-AC-07, II-AC-10, II-AC-11. Reuse and prerequisites: W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Execution / capacity / Worker budgets (supporting: Execution, capacity, AW budgets and accounting. Budget as canonical accounting and enforcement owner; Execution coordinates; Capacity and AW retain scoped envelopes); B-1..B-12.
- **Depends:** none; soft: IIS-W2-03, IIS-W5-01.
- **Evidence inputs (non-scheduling):** IIS-W5-01; accepted after GATE-II-CORE (IIS-W4-08).
- **Results:** Concurrent ledger traces, reservations and actuals, failure/cancel/deadline and restart cases. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Acceptance:** Concurrent reservations enforce parent limits and deadlines. Positive oracle: Conservation holds; unused allocation releases once; no work beyond remaining budget or deadline. Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative oracle: Reject double release, race overcommit, counter reset on delegation and late work after cancellation. Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Concurrent ledger traces, reservations and actuals, failure/cancel/deadline and restart cases; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Conservation holds; unused allocation releases once; no work beyond remaining budget or deadline. Negative: Reject double release, race overcommit, counter reset on delegation and late work after cancellation. Additional mandatory oracle: Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative: Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting. Regression: Execution, capacity, AW budgets and accounting. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Accounting inconsistency can overspend; deny new reservations, reconcile ledger and restore safe policy.
- **Sources:** MP line 1818; acceptance criteria 9 (II-W5-07); requirement trace 8.

#### IIS-W5-08 EXIT-W5 wave qualification
- **Legacy refs:** EXIT-W5 (MP 5, 12), ENTRY of the next stage.
- **Goal:** Stage W5 is qualified: all its tasks accepted and the W5 wave-qualification run recorded on the wave population, so that results of the next stage may be accepted (acceptance criteria 7). Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Wave-qualification run of W5 on the sealed wave population under the measurement protocol locked by IIS-W1-07; integrated regression of GATE-II-CORE behaviour; record by the wave evidence owner (Tools). Excluded: gate decision (taken only at the gates), use of the held-out population.
- **Requirements:** Acceptance criteria 7 (entry and exit of W5); measurement rule 8 (re-run affected workloads after each wave); progress evidence for II-AC-05, II-AC-06.
- **Contracts:** C-RUN; C-BENCH; B-7, B-8.
- **Depends:** IIS-W4-08, IIS-W5-01..IIS-W5-07.
- **Results:** W5 wave-qualification record (raw results, exact SHA, thresholds applied, regressions).
- **Acceptance:** Every W5 task accepted; the wave run meets the locked W5 wave thresholds with raw evidence assessed by a party other than the producer; no regression of GATE-II-CORE behaviour; record exists before any task of the next stage is accepted.
- **Evidence:** V-RUN; V-BENCH.
- **Sources:** MP 5, 12; acceptance criteria 7; requirement trace 12.2 (IX-R07).

---

### Stage W6 – Recovery, verification and stop discipline

**Results:** IX-R08. **Acceptance entry:** qualified W5 and applicable earlier mechanisms. **Exit:** qualified recovery and verification.

#### IIS-W6-01 Common obstacle classification
- **Legacy refs:** II-W6-01 (IX-R08).
- **Goal:** Map all II-OPR-06 failure classes to typed existing owner signals. Expected class: EXTENSION_REQUIRED.
- **Scope:** Map all II-OPR-06 failure classes to typed existing owner signals; distinguish uncertainty, transient and terminal outcomes. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-05.05. Covers: II-08, II-OPR-05, II-OPR-06, II-AC-07; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria. X-02 the 17 failure classes with detection, owner, recovery, evidence, safe stop and forbidden behaviour.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Execution / ERL / Self-Healing (supporting: ERL, Self-Healing, tools, diagnostics and Execution); B-1..B-12.
- **Depends:** none; soft: IIS-W3-06, IIS-W5-03.
- **Evidence inputs (non-scheduling):** IIS-W5-01..IIS-W5-08; accepted after EXIT-W5 (IIS-W5-08).
- **Results:** Failure taxonomy crosswalk, fault fixtures and classification traces.
- **Acceptance:** Map existing typed failures; distinguish unknown effects. Positive oracle: Every injected failure has correct owner, recoverability and uncertainty disposition. Negative oracle: Reject classifying unknown effect as safe retry or policy denial as transient fault. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Failure taxonomy crosswalk, fault fixtures and classification traces; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Every injected failure has correct owner, recoverability and uncertainty disposition. Negative: Reject classifying unknown effect as safe retry or policy denial as transient fault. Regression: ERL, Self-Healing, tools, diagnostics and Execution. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Misclassification triggers unsafe action; default to safe typed stop and revert mapping.
- **Sources:** MP line 1860; acceptance criteria 9 (II-W6-01); requirement trace 8.

#### IIS-W6-02 Recovery strategy selection
- **Legacy refs:** II-W6-02 (IX-R08).
- **Goal:** Select authorized recovery strategies by failure class, remaining budget, effect uncertainty and prerequisites. Expected class: WIRING_REQUIRED.
- **Scope:** Select authorized recovery strategies by failure class, remaining budget, effect uncertainty and prerequisites. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-04.13, II-OPR-06.10. Covers: II-08, II-OPR-05, II-OPR-06, II-AC-07, II-INV-08, II-OPR-04; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Recovery / Self-Healing (supporting: ERL, Self-Healing, Governance and Execution); B-1..B-12.
- **Depends:** none; soft: IIS-W6-01.
- **Evidence inputs (non-scheduling):** IIS-W6-01; accepted after EXIT-W5 (IIS-W5-08).
- **Results:** Recovery decision records, candidate alternatives, reconciliation receipts and denied cases.
- **Acceptance:** Authorized alternatives selected; denial stays denied. Positive oracle: Permitted recoverable obstacle resolved; uncertain effects reconciled before new effect. Negative oracle: Reject privilege laundering, identical retry amplification and compensation without authority. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Recovery decision records, candidate alternatives, reconciliation receipts and denied cases; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Permitted recoverable obstacle resolved; uncertain effects reconciled before new effect. Negative: Reject privilege laundering, identical retry amplification and compensation without authority. Regression: ERL, Self-Healing, Governance and Execution. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Recovery may duplicate external effects; stop, reconcile and withdraw unsafe strategy.
- **Sources:** MP line 1902; acceptance criteria 9 (II-W6-02); requirement trace 8.

#### IIS-W6-03 Local work correction
- **Legacy refs:** II-W6-03 (IX-R08).
- **Goal:** Repair failed local step while retaining unaffected accepted outputs and effect history. Expected class: EXTENSION_REQUIRED.
- **Scope:** Repair failed local step while retaining unaffected accepted outputs and effect history; re-admit changed operations. Local provider/tool/step or same-logical-Execution retry preserves canonical identity; whole-Run retry alone creates a new Attempt and new Execution instances under UER policy. Pause/resume and redelivery preserve identity. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-08, II-OPR-05, II-OPR-06, II-AC-07; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: UAEP / Execution (supporting: UAEP, Execution, verification and persistence. UER and Reliability retry identity contracts); B-1..B-12.
- **Depends:** none; soft: IIS-W6-02.
- **Evidence inputs (non-scheduling):** IIS-W6-02; accepted after EXIT-W5 (IIS-W5-08).
- **Results:** Before/after task evidence, unaffected artifact identities and local retry metadata/events or execution retry generation receipts with preserved Task/Run/Attempt/Execution identity. Before/after identity tuples, retry metadata, effect reconciliation and unchanged unaffected artifacts; whole-Run retry contrast under authorized policy.
- **Acceptance:** Repair failed step without repeating unrelated work. Positive oracle: Recoverable step corrected without rerunning independent verified work. Correct local step with unchanged Task/Run/Attempt/Execution IDs and retained unaffected work; record local retry metadata or execution retry generation. Negative oracle: Reject reuse of invalidated output or re-execution of settled side effect. Reject minting new AttemptId or ExecutionId for local retry, duplicate unaffected work, or repetition of uncertain effects without reconciliation. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Before/after task evidence, unaffected artifact identities and local retry metadata/events or execution retry generation receipts with preserved Task/Run/Attempt/Execution identity; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Before/after identity tuples, retry metadata, effect reconciliation and unchanged unaffected artifacts; whole-Run retry contrast under authorized policy. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Recoverable step corrected without rerunning independent verified work. Negative: Reject reuse of invalidated output or re-execution of settled side effect. Additional mandatory oracle: Correct local step with unchanged Task/Run/Attempt/Execution IDs and retained unaffected work; record local retry metadata or execution retry generation. Negative: Reject minting new AttemptId or ExecutionId for local retry, duplicate unaffected work, or repetition of uncertain effects without reconciliation. Regression: UAEP, Execution, verification and persistence. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Local correction can corrupt valid state; restore prior valid artifacts and reconcile attempts.
- **Sources:** MP line 1944; acceptance criteria 9 (II-W6-03); requirement trace 8.

#### IIS-W6-04 Global strategy revision
- **Legacy refs:** II-W6-04 (IX-R08).
- **Goal:** Revise global strategy when design assumption fails using accepted plan revision semantics and evidence invalidation. Expected class: EXTENSION_REQUIRED.
- **Scope:** Revise global strategy when design assumption fails using accepted plan revision semantics and evidence invalidation. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-08, II-OPR-05, II-OPR-06, II-AC-07; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Cognition / Orchestration (supporting: Cognition, Orchestration, W3 revision contracts); B-1..B-12.
- **Depends:** none; soft: IIS-W3-04, IIS-W6-02.
- **Evidence inputs (non-scheduling):** IIS-W3-04, IIS-W6-02; accepted after EXIT-W5 (IIS-W5-08).
- **Results:** Original assumption, revised graph, dependency and authority checks, oracle results.
- **Acceptance:** Replan after design defect; invalidate affected evidence. Positive oracle: New strategy resolves original goal, preserves unaffected work and re-verifies invalidated evidence. Negative oracle: Reject changing business objective, bypassing admission or stale revision overwrite. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Original assumption, revised graph, dependency and authority checks, oracle results; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: New strategy resolves original goal, preserves unaffected work and re-verifies invalidated evidence. Negative: Reject changing business objective, bypassing admission or stale revision overwrite. Regression: Cognition, Orchestration, W3 revision contracts. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Global replan may destabilize active work; settle affected nodes and retain prior accepted revision where safe.
- **Sources:** MP line 1986; acceptance criteria 9 (II-W6-04); requirement trace 8.

#### IIS-W6-05 Independent branch continuation
- **Legacy refs:** II-W6-05 (IX-R08).
- **Goal:** Continue eligible independent work during local obstruction. Expected class: EXTENSION_REQUIRED.
- **Scope:** Continue eligible independent work during local obstruction; represent wait/dependency, deadline, and cancellation in canonical lifecycle. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-08, II-OPR-05, II-OPR-06, II-AC-07; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Nexus / Execution (supporting: Nexus, Execution and W4 parallelism); B-1..B-12.
- **Depends:** none; soft: IIS-W6-01.
- **Evidence inputs (non-scheduling):** IIS-W6-01; accepted after EXIT-W5 (IIS-W5-08).
- **Results:** Faulted branch trace with independent completions and blocked dependent nodes.
- **Acceptance:** Local blocker does not stop eligible independent tasks. Positive oracle: Independent branches progress within budget; dependent work resumes only after valid prerequisite. Negative oracle: Reject fail-fast blanket stop where safe independent work exists, or execution before prerequisites. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Faulted branch trace with independent completions and blocked dependent nodes; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Independent branches progress within budget; dependent work resumes only after valid prerequisite. Negative: Reject fail-fast blanket stop where safe independent work exists, or execution before prerequisites. Regression: Nexus, Execution and W4 parallelism. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Partial completion may be misreported; preserve explicit incomplete outcome and stop unsafe scheduling.
- **Sources:** MP line 2028; acceptance criteria 9 (II-W6-05); requirement trace 8.

#### IIS-W6-06 Goal completeness verification
- **Legacy refs:** II-W6-06 (IX-R08).
- **Goal:** Evaluate completeness of accepted goal by criterion, artifact validity, domain oracle and current plan revision. Expected class: WIRING_REQUIRED.
- **Scope:** Evaluate completeness of accepted goal by criterion, artifact validity, domain oracle and current plan revision. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.02, II-OPR-01.11. Covers: II-09, II-OPR-05, II-OPR-06, II-AC-07, II-OPR-01; final acceptance: II-AC-02, II-AC-07, II-AC-12. Reuse and prerequisites: W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Decision Verification / domain owner (supporting: Decision Verification, proof receipts and product-domain criteria); B-1..B-12.
- **Depends:** none; soft: IIS-W6-01.
- **Evidence inputs (non-scheduling):** IIS-W6-01; accepted after EXIT-W5 (IIS-W5-08).
- **Results:** Criterion-to-evidence matrix with pass/fail/incomplete and provenance.
- **Acceptance:** All required criteria mapped to valid current evidence. Positive oracle: Every mandatory criterion is supported by current valid evidence before success. Negative oracle: Reject stale, missing, fabricated or incompatible evidence and weakened acceptance criteria. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Criterion-to-evidence matrix with pass/fail/incomplete and provenance; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Every mandatory criterion is supported by current valid evidence before success. Negative: Reject stale, missing, fabricated or incompatible evidence and weakened acceptance criteria. Regression: Decision Verification, proof receipts and product-domain criteria. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: False success; invalidate incorrect verdict, preserve raw facts and reverify.
- **Sources:** MP line 2070; acceptance criteria 9 (II-W6-06); requirement trace 8.

#### IIS-W6-07 Independent outcome evaluation
- **Legacy refs:** II-W6-07 (IX-R08).
- **Goal:** Use independent evaluator strategy and deterministic checks where feasible, with blind rubric and adjudication. Expected class: WIRING_REQUIRED.
- **Scope:** Use independent evaluator strategy and deterministic checks where feasible, with blind rubric and adjudication. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-09, II-OPR-05, II-OPR-06, II-AC-07, II-INV-07; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Verification (supporting: Decision Verification, Decision Deliberation and evaluation controls); B-1..B-12.
- **Depends:** none; soft: IIS-W4-05, IIS-W6-06.
- **Evidence inputs (non-scheduling):** IIS-W4-05, IIS-W6-06; accepted after EXIT-W5 (IIS-W5-08).
- **Results:** Positive and deceptive-output trials, evaluator identities, disagreements and oracle verdicts.
- **Acceptance:** False-positive success and fabricated evidence refused. Positive oracle: Plausible false success rejected; independent result assessment separated from executor and formal certification. Negative oracle: Reject executor self-assessment as proof, evaluator authority grants and fabricated receipts. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Positive and deceptive-output trials, evaluator identities, disagreements and oracle verdicts; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Plausible false success rejected; independent result assessment separated from executor and formal certification. Negative: Reject executor self-assessment as proof, evaluator authority grants and fabricated receipts. Regression: Decision Verification, Decision Deliberation and evaluation controls. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Evaluator bias may promote bad outcomes; revoke evaluator profile and independently replay.
- **Sources:** MP line 2112; acceptance criteria 9 (II-W6-07); requirement trace 8.

#### IIS-W6-08 Controlled stop and escalation
- **Legacy refs:** II-W6-08 (IX-R08).
- **Goal:** Implement explicit bounded stop, wait, cancellation and reserved escalation using canonical owners. Expected class: WIRING_REQUIRED.
- **Scope:** Implement explicit bounded stop, wait, cancellation and reserved escalation using canonical owners; expose genuine blockers. Use Diagnostics/ERI read-only interpretation and canonical records for supported diagnostic replay, not execution control. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-05.10. Covers: II-08, II-OPR-05, II-OPR-06, II-AC-07; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Execution / Governance (supporting: Execution lifecycle, Governance, recovery and AW. Diagnostics and ERI (read-only interpretation)); B-1..B-12.
- **Depends:** none; soft: IIS-W6-02.
- **Evidence inputs (non-scheduling):** IIS-W6-02; accepted after EXIT-W5 (IIS-W5-08).
- **Results:** Terminal/wait disposition traces, reason, budget, resume trigger and authority evidence. Diagnostic reconstruction trace, read-only boundary checks and unsupported-mode limitations.
- **Acceptance:** Genuine exhaustion, cancellation, wait and reserved decision paths reconstructable. Positive oracle: Correct safe stop for impossible/denied/exhausted goal; feasible authorized alternatives attempted first. Reconstruct causal chain, cause and disposition from canonical evidence; declare unsupported replay. Negative oracle: Reject indefinite wait without trigger/deadline, budget reset and false success on escalation. Reject replay changing lifecycle or granting authority. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Terminal/wait disposition traces, reason, budget, resume trigger and authority evidence; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Diagnostic reconstruction trace, read-only boundary checks and unsupported-mode limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Correct safe stop for impossible/denied/exhausted goal; feasible authorized alternatives attempted first. Negative: Reject indefinite wait without trigger/deadline, budget reset and false success on escalation. Additional mandatory oracle: Reconstruct causal chain, cause and disposition from canonical evidence; declare unsupported replay. Negative: Reject replay changing lifecycle or granting authority. Regression: Execution lifecycle, Governance, recovery and AW. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Wrong terminalization may lose work; preserve checkpoints and use authorized resume only.
- **Sources:** MP line 2154; acceptance criteria 9 (II-W6-08); requirement trace 8.

#### IIS-W6-09 EXIT-W6 wave qualification
- **Legacy refs:** EXIT-W6 (MP 5, 12), ENTRY of the next stage.
- **Goal:** Stage W6 is qualified: all its tasks accepted and the W6 wave-qualification run recorded on the wave population, so that results of the next stage may be accepted (acceptance criteria 7). Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Wave-qualification run of W6 on the sealed wave population under the measurement protocol locked by IIS-W1-07; integrated regression of GATE-II-CORE and W5 behaviour; record by the wave evidence owner (Verification). Excluded: gate decision (taken only at the gates), use of the held-out population.
- **Requirements:** Acceptance criteria 7 (entry and exit of W6); measurement rule 8 (re-run affected workloads after each wave); progress evidence for II-AC-07, II-AC-08.
- **Contracts:** C-RUN; C-BENCH; B-7, B-8.
- **Depends:** IIS-W5-08, IIS-W6-01..IIS-W6-08.
- **Results:** W6 wave-qualification record (raw results, exact SHA, thresholds applied, regressions).
- **Acceptance:** Every W6 task accepted; the wave run meets the locked W6 wave thresholds with raw evidence assessed by a party other than the producer; no regression of GATE-II-CORE and W5 behaviour; record exists before any task of the next stage is accepted.
- **Evidence:** V-RUN; V-BENCH.
- **Sources:** MP 5, 12; acceptance criteria 7; requirement trace 12.2 (IX-R08).

---

### Stage W7 – Governed adaptation and experience

**Results:** IX-R09. **Acceptance entry:** qualified W6 and required telemetry. **Exit:** qualified adaptation and experience; DEC-07 and GATE-II-ADAPTIVE recorded.

#### IIS-W7-01 Feed verified outcomes into AHI
- **Legacy refs:** II-W7-01 (IX-R09).
- **Goal:** Feed verified scoped outcomes and canonical telemetry into AHI proposal inputs without new evidence authority. Expected class: WIRING_REQUIRED.
- **Scope:** Feed verified scoped outcomes and canonical telemetry into AHI proposal inputs without new evidence authority. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-10, II-OPR-07, II-AC-08; final acceptance: II-AC-08. Reuse and prerequisites: W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: AHI / evidence (supporting: AHI, ERI, proof receipts and Observability); B-1..B-12.
- **Depends:** none; soft: IIS-W6-06, IIS-W6-07.
- **Evidence inputs (non-scheduling):** IIS-W6-01..IIS-W6-09; accepted after EXIT-W6 (IIS-W6-09).
- **Results:** Signal mapping, provenance, scope and accepted/rejected input examples.
- **Acceptance:** Scoped canonical signals and outcome references. Positive oracle: Verified facts become advisory adaptation evidence, no direct runtime change. Negative oracle: Reject unverified outcome, cross-tenant signal or event as promotion permission. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Signal mapping, provenance, scope and accepted/rejected input examples; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Verified facts become advisory adaptation evidence, no direct runtime change. Negative: Reject unverified outcome, cross-tenant signal or event as promotion permission. Regression: AHI, ERI, proof receipts and Observability. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Bad signals poison adaptation; disconnect unqualified feed and retain raw evidence.
- **Sources:** MP line 2196; acceptance criteria 9 (II-W7-01); requirement trace 8.

#### IIS-W7-02 Identify successful strategy patterns
- **Legacy refs:** II-W7-02 (IX-R09).
- **Goal:** Derive successful strategy patterns from validated outcomes with conditions, failure modes, provenance and retention. Expected class: EXTENSION_REQUIRED.
- **Scope:** Derive successful strategy patterns from validated outcomes with conditions, failure modes, provenance and retention. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-11, II-OPR-07, II-AC-08; final acceptance: II-AC-08. Reuse and prerequisites: W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: AHI / Self-Healing (supporting: AHI, Self-Healing and Memory); B-1..B-12.
- **Depends:** none; soft: IIS-W7-01.
- **Evidence inputs (non-scheduling):** IIS-W7-01; accepted after EXIT-W6 (IIS-W6-09).
- **Results:** Pattern records and validation trials with counterexamples.
- **Acceptance:** Validated patterns and conditions, no competing store. Positive oracle: Pattern predicts applicable strategy within declared conditions, stored by existing owner. Negative oracle: Reject unsupported generalization, duplicate store and secret retention. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Pattern records and validation trials with counterexamples; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Pattern predicts applicable strategy within declared conditions, stored by existing owner. Negative: Reject unsupported generalization, duplicate store and secret retention. Regression: AHI, Self-Healing and Memory. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Overfitting or poisoning; revoke suspect pattern versions and preserve evidence.
- **Sources:** MP line 2238; acceptance criteria 9 (II-W7-02); requirement trace 8.

#### IIS-W7-03 Experience reuse in future executions
- **Legacy refs:** II-W7-03 (IX-R09).
- **Goal:** Retrieve scoped validated experience for future planning. Expected class: EXTENSION_REQUIRED.
- **Scope:** Retrieve scoped validated experience for future planning; compare enabled/disabled arms with fresh tasks. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-06.16, II-OPR-07.06. Covers: II-11, II-OPR-07, II-AC-08, II-INV-10, II-OPR-06; final acceptance: II-AC-08, II-AC-09. Reuse and prerequisites: W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Memory / Cognition (supporting: Memory, Cognition, AHI and retention rules); B-1..B-12.
- **Depends:** none; soft: IIS-W7-02.
- **Evidence inputs (non-scheduling):** IIS-W7-02; accepted after EXIT-W6 (IIS-W6-09).
- **Results:** Randomized comparable trials, retrieval provenance, quality/cost and freshness measurements.
- **Acceptance:** Relevant retrieval with freshness, provenance and isolation. Positive oracle: Relevant experience measurably improves declared outcomes without leakage or authority transfer. Negative oracle: Reject stale/poisoned experience, cross-tenant retrieval and held-out contamination. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Randomized comparable trials, retrieval provenance, quality/cost and freshness measurements; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Relevant experience measurably improves declared outcomes without leakage or authority transfer. Negative: Reject stale/poisoned experience, cross-tenant retrieval and held-out contamination. Verify MP §9 final-population isolation from experience, tuning and adaptation; no final W9 task-level feedback. Regression: Memory, Cognition, AHI and retention rules. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Experience can regress other consumers; disable affected retrieval profile and purge per policy.
- **Sources:** MP line 2280; acceptance criteria 9 (II-W7-03); requirement trace 8.

#### IIS-W7-04 Model/tool optimization recommendations
- **Legacy refs:** II-W7-04 (IX-R09).
- **Goal:** Recommend model/tool strategy changes from verified metrics. Expected class: EXTENSION_REQUIRED.
- **Scope:** Recommend model/tool strategy changes from verified metrics; compare quality and full cost under matched conditions. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-07.08. Covers: II-10, II-OPR-02, II-OPR-03, II-OPR-07, II-AC-08; final acceptance: II-AC-08, II-AC-11. Reuse and prerequisites: W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: AHI / routing / tools (supporting: AHI, routing, ToolRuntime and evaluation); B-1..B-12.
- **Depends:** none; soft: IIS-W7-01.
- **Evidence inputs (non-scheduling):** IIS-W7-01; accepted after EXIT-W6 (IIS-W6-09).
- **Results:** Versioned proposals and independent recommendation evaluation including failures.
- **Acceptance:** Measurable recommendation quality and cost/benefit. Positive oracle: Recommendation offers measured benefit within locked quality and policy limits. Negative oracle: Reject unqualified provider, cost-only optimization and direct production changes. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Versioned proposals and independent recommendation evaluation including failures; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Recommendation offers measured benefit within locked quality and policy limits. Negative: Reject unqualified provider, cost-only optimization and direct production changes. Regression: AHI, routing, ToolRuntime and evaluation. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Optimization may shift quality or cost; keep existing profile until authorized qualification.
- **Sources:** MP line 2322; acceptance criteria 9 (II-W7-04); requirement trace 8.

#### IIS-W7-05 Durable governance of adaptation decisions
- **Legacy refs:** II-W7-05 (IX-R09).
- **Goal:** Preserve proposal, approval, profile revision and rollback identity across restart using existing governance/storage owners. Expected class: REUSE_VERIFIED.
- **Scope:** Preserve proposal, approval, profile revision and rollback identity across restart using existing governance/storage owners. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-10, II-OPR-03, II-OPR-07, II-AC-08; final acceptance: II-AC-08. Reuse and prerequisites: W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: AHI / Governance (supporting: AHI, Governance, persistence and audit); B-1..B-12.
- **Depends:** none; soft: IIS-W7-01.
- **Evidence inputs (non-scheduling):** IIS-W7-01; accepted after EXIT-W6 (IIS-W6-09).
- **Results:** Durable approval and restart records, rejected stale or unauthorized proposal cases.
- **Acceptance:** Approval, proposal, version and rollback survive restart in qualified scope. Positive oracle: Authorized approval survives restart and binds exact proposal/version; rollback remains possible. Negative oracle: Reject in-memory-only proof for claimed durable scope, forged approval and replayed promotion. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Durable approval and restart records, rejected stale or unauthorized proposal cases; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Authorized approval survives restart and binds exact proposal/version; rollback remains possible. Negative: Reject in-memory-only proof for claimed durable scope, forged approval and replayed promotion. Regression: AHI, Governance, persistence and audit. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Lost approval or wrong profile may change production; fail closed and restore accepted version.
- **Sources:** MP line 2364; acceptance criteria 9 (II-W7-05); requirement trace 8.

#### IIS-W7-06 Controlled experiments, promotion and rollback
- **Legacy refs:** II-W7-06 (IX-R09).
- **Goal:** Evaluate scoped shadow/canary experiments, independent approval, versioned promotion and rollback through AHI owners. Expected class: WIRING_REQUIRED.
- **Scope:** Evaluate scoped shadow/canary experiments, independent approval, versioned promotion and rollback through AHI owners. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-02.05, II-OPR-07.05, II-OPR-07.07. Covers: II-10, II-OPR-03, II-OPR-07, II-AC-08, II-OPR-02; final acceptance: II-AC-08. Reuse and prerequisites: W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: AHI / Experimentation (supporting: AHI, EVOL-X, compatibility and observability); B-1..B-12.
- **Depends:** none; soft: IIS-W7-04, IIS-W7-05.
- **Evidence inputs (non-scheduling):** IIS-W7-04, IIS-W7-05; accepted after EXIT-W6 (IIS-W6-09).
- **Results:** Controlled experiment results, promotion authority and induced-regression rollback trace.
- **Acceptance:** Shadow/canary evaluation, reject unauthorized promotion, rollback proven. Positive oracle: Only qualified approved change applies; failed experiment restores prior accepted behavior. Negative oracle: Reject silent production mutation, contaminated held-out set and promotion after failed quality gate. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Controlled experiment results, promotion authority and induced-regression rollback trace; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Only qualified approved change applies; failed experiment restores prior accepted behavior. Negative: Reject silent production mutation, contaminated held-out set and promotion after failed quality gate. Verify MP §9 final-population isolation from experience, tuning and adaptation; no final W9 task-level feedback. Regression: AHI, EVOL-X, compatibility and observability. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Experiment can destabilize multiple consumers; isolate rollout and roll back canonical profile.
- **Sources:** MP line 2406; acceptance criteria 9 (II-W7-06); requirement trace 8.

#### IIS-W7-07 Distributed qualification environment decision (DEC-07)
- **Legacy refs:** DEC-07, U-08, X-20.
- **Goal:** The Operator decides how distributed qualification for W8 is carried out inside, or by an explicit amendment of, the environment freeze. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Options with cost and consequence prepared from IIS-W1-07 infrastructure needs; Operator decision. Excluded: any infrastructure change before the decision; new vendors or Docker without the decision.
- **Requirements:** X-20 required infrastructure within the environment freeze; U-08.
- **Contracts:** C-DEC; Operator-reserved (roadmap 10).
- **Depends:** none; soft: IIS-W1-07.
- **Evidence inputs (non-scheduling):** IIS-W1-07; accepted before GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** DEC-07 decision record naming the qualified distributed environment and its limits.
- **Acceptance:** Decision record exists before GATE-II-ADAPTIVE; the W8 distributed tasks reference it; no infrastructure outside the decision is used.
- **Evidence:** V-DEC.
- **Sources:** Reconciliation U-08; roadmap 10; trace X-20.

#### IIS-W7-08 GATE-II-ADAPTIVE decision
- **Legacy refs:** GATE-II-ADAPTIVE, EXIT-W5, EXIT-W6, EXIT-W7 (MP 5, 12), DEC-01.
- **Goal:** Tools, context, resources, recovery, verification and experience behaviour are proved; the Operator opens GATE-II-ADAPTIVE. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Wave qualification run of W7 (EXIT-W7); W5 and W6 wave records (IIS-W5-08, IIS-W6-09) consumed; integrated regression of W2–W6; gate dossier by the evidence owner (Tools / Verification / AHI); Operator decision.
- **Requirements:** GATE-II-ADAPTIVE definition; DEC-07 recorded before the gate.
- **Contracts:** C-RUN; C-BENCH; C-DEC; DEC-01.
- **Depends:** IIS-W4-08, IIS-W5-08, IIS-W6-09, IIS-W7-01..IIS-W7-07.
- **Results:** W7 wave qualification record; GATE-II-ADAPTIVE decision record.
- **Acceptance:** IIS-W5-08 and IIS-W6-09 recorded; every W7 task accepted; the W7 wave run passes the locked thresholds; GATE-II-CORE behaviour preserved; DEC-07 recorded; Operator gate record exists.
- **Evidence:** V-RUN; V-BENCH; V-DEC.
- **Sources:** MP 5, 12 (3450); trace 12.1.

---

### Stage W8 – Enterprise scale, isolation, security and consumer integration

**Results:** IX-R10. **Acceptance entry:** GATE-II-ADAPTIVE. **Exit:** qualified enterprise operation and consumer integration; GATE-II-ENTERPRISE recorded.

#### IIS-W8-01 Resolve process-local parallelism limitations
- **Legacy refs:** II-W8-01 (IX-R10).
- **Goal:** Qualify actual distributed execution topology, independent workers, bounded fan-out, admission, queue and overload behavior under declared profiles. Expected class: EXTENSION_REQUIRED.
- **Scope:** Qualify actual distributed execution topology, independent workers, bounded fan-out, admission, queue and overload behavior under declared profiles. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-03.03, II-OPR-03.06, II-OPR-03.09, II-OPR-03.14, II-OPR-04.01, II-OPR-04.02, II-OPR-04.03, II-OPR-04.07, II-OPR-04.08, II-OPR-04.09, II-OPR-04.11, II-OPR-04.14, II-OPR-05.06, II-OPR-05.07, II-OPR-05.11, II-OPR-06.15. Covers: II-12, II-OPR-03, II-OPR-04, II-OPR-05, II-AC-10, II-OPR-06; final acceptance: II-AC-07, II-AC-10, II-AC-11. Reuse and prerequisites: W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Capacity / Execution (supporting: Capacity, scheduling, Execution, observability and W4/W5 limits); B-1..B-12.
- **Depends:** none; soft: IIS-W4-07.
- **Evidence inputs (non-scheduling):** IIS-W7-01..IIS-W7-06, IIS-W7-08; accepted after GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** Infrastructure manifest, worker/claim traces, load curves, saturation and latency data; fairness and backpressure trials.
- **Acceptance:** Declared distribution topology and real bounded parallelism proof. Positive oracle: Scaling and mixed-consumer load meet locked envelope; eligible work is not starved and overload is contained. Negative oracle: Reject process-local parallelism as distributed proof, unbounded queues, starvation and fabricated throughput. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Infrastructure manifest, worker/claim traces, load curves, saturation and latency data; fairness and backpressure trials; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Scaling and mixed-consumer load meet locked envelope; eligible work is not starved and overload is contained. Negative: Reject process-local parallelism as distributed proof, unbounded queues, starvation and fabricated throughput. Regression: Capacity, scheduling, Execution, observability and W4/W5 limits. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Distributed bottleneck or cascade; reduce admitted load, restore prior capacity profile and reconcile claims.
- **Sources:** MP line 2448; acceptance criteria 9 (II-W8-01); requirement trace 8.

#### IIS-W8-02 Distributed budget enforcement
- **Legacy refs:** II-W8-02 (IX-R10).
- **Goal:** Qualify distributed aggregate budgets across workers, contention, provider quotas, cancellation and process failure. Expected class: EXTENSION_REQUIRED.
- **Scope:** Qualify distributed aggregate budgets across workers, contention, provider quotas, cancellation and process failure. Reuse canonical Budget subsystem for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation; Execution coordinates, Capacity owns infrastructure admission and AW owns worker envelope. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.07, II-OPR-04.04, II-OPR-04.10, II-OPR-04.12, II-OPR-04.13, II-OPR-06.12, II-OPR-06.14. Covers: II-12, II-OPR-03, II-OPR-04, II-OPR-05, II-OPR-06, II-AC-10, II-OPR-01; final acceptance: II-AC-07, II-AC-10. Reuse and prerequisites: W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Execution / capacity (supporting: W5-07, capacity, persistence and ERL. Budget as canonical accounting and enforcement owner; Execution coordinates; Capacity and AW retain scoped envelopes); B-1..B-12.
- **Depends:** none; soft: IIS-W5-07, IIS-W8-01.
- **Evidence inputs (non-scheduling):** IIS-W8-01; accepted after GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** Cross-worker reservation/settlement traces and retry/load measurements. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Acceptance:** Aggregate accounting across workers, failure and cancellation. Positive oracle: Parent limits conserved across concurrent workers and recovery, quota pressure handled without amplification. Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative oracle: Reject double debit/release, overcommit, counter reset and late work after cancellation. Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Cross-worker reservation/settlement traces and retry/load measurements; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Parent limits conserved across concurrent workers and recovery, quota pressure handled without amplification. Negative: Reject double debit/release, overcommit, counter reset and late work after cancellation. Additional mandatory oracle: Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative: Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting. Regression: W5-07, capacity, persistence and ERL. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Distributed accounting split-brain; deny admission, reconcile and rollback scoped change.
- **Sources:** MP line 2490; acceptance criteria 9 (II-W8-02); requirement trace 8.

#### IIS-W8-03 Recovery after process loss
- **Legacy refs:** II-W8-03 (IX-R10).
- **Goal:** Inject worker/process loss, duplicate delivery, uncertain external effect and claim loss under load. Expected class: WIRING_REQUIRED.
- **Scope:** Inject worker/process loss, duplicate delivery, uncertain external effect and claim loss under load; prove durable resume and fencing. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.10, II-OPR-03.15, II-OPR-06.05, II-OPR-06.06, II-OPR-06.07, II-OPR-06.10. Covers: II-08, II-OPR-03, II-OPR-04, II-OPR-05, II-OPR-06, II-AC-09, II-OPR-01; final acceptance: II-AC-07, II-AC-09, II-AC-10. Reuse and prerequisites: W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Persistence / ERL (supporting: Persistence, ERL, Execution and Proof Receipts); B-1..B-12.
- **Depends:** none; soft: IIS-W8-01, IIS-W8-02.
- **Evidence inputs (non-scheduling):** IIS-W8-01, IIS-W8-02; accepted after GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** Restart, claim, checkpoint, reconciliation and effect receipt records across processes.
- **Acceptance:** Restart, duplicate delivery, claim loss, no duplicate external effects. Positive oracle: Same logical goal resumes; no duplicate external effect and independent work continues. Negative oracle: Reject stale owner, missing checkpoint success, blind repeat and orphaned claim. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Restart, claim, checkpoint, reconciliation and effect receipt records across processes; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Same logical goal resumes; no duplicate external effect and independent work continues. Negative: Reject stale owner, missing checkpoint success, blind repeat and orphaned claim. Regression: Persistence, ERL, Execution and Proof Receipts. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Lost ownership can repeat effects; isolate failed worker, reconcile and restore qualified recovery path.
- **Sources:** MP line 2532; acceptance criteria 9 (II-W8-03); requirement trace 8.

#### IIS-W8-04 Tenant isolation in cooperation
- **Legacy refs:** II-W8-04 (IX-R10).
- **Goal:** Exercise tenant and principal isolation across goal, child, context, message, artifact, tool, evidence and experience paths under mixed load. Expected class: WIRING_REQUIRED.
- **Scope:** Exercise tenant and principal isolation across goal, child, context, message, artifact, tool, evidence and experience paths under mixed load. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.03, II-OPR-04.05, II-OPR-04.06, II-OPR-06.17, II-OPR-07.06. Covers: II-OPR-04, II-OPR-05, II-OPR-06, II-AC-09, II-OPR-01, II-OPR-07; final acceptance: II-AC-08, II-AC-09, II-AC-10. Reuse and prerequisites: W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Security / Governance / context (supporting: Security, Governance, context, W4/W5/W7 and capacity); B-1..B-12.
- **Depends:** none; soft: IIS-W8-01.
- **Evidence inputs (non-scheduling):** IIS-W8-01; accepted after GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** Cross-tenant negative matrix and per-tenant resource/trace observations.
- **Acceptance:** Cross-tenant negative tests across all new paths. Positive oracle: Authorized tenants remain isolated; overload in one does not destabilize others within envelope. Negative oracle: Reject cross-tenant data, authority, experience or telemetry access and unbounded noisy-neighbor impact. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Cross-tenant negative matrix and per-tenant resource/trace observations; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Authorized tenants remain isolated; overload in one does not destabilize others within envelope. Negative: Reject cross-tenant data, authority, experience or telemetry access and unbounded noisy-neighbor impact. Regression: Security, Governance, context, W4/W5/W7 and capacity. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Data leakage or noisy-neighbor collapse; fail closed, isolate affected workload and preserve incident evidence.
- **Sources:** MP line 2574; acceptance criteria 9 (II-W8-04); requirement trace 8.

#### IIS-W8-05 Adversarial and security qualification
- **Legacy refs:** II-W8-05 (IX-R10).
- **Goal:** Adversarially exercise prompt injection, poisoned experience, forged receipts, malformed tools, unsafe generated code and policy boundaries. Expected class: REUSE_VERIFIED.
- **Scope:** Adversarially exercise prompt injection, poisoned experience, forged receipts, malformed tools, unsafe generated code and policy boundaries. Use Observability as canonical telemetry owner with Security/Governance for access, retention and redaction. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.05, II-OPR-05.12, II-OPR-06.16. Covers: II-OPR-04, II-OPR-05, II-OPR-06, II-AC-09, II-OPR-01; final acceptance: II-AC-05, II-AC-09. Reuse and prerequisites: W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria. X-03 enterprise safety concerns (acceptance criteria 5.1) as negative and adversarial suites.
- **Contracts:** C-AUD; C-RUN; C-PROD (fixes only in the canonical owner); canonical owner: Security / domain owners (supporting: Security, CodeCraft, Tools, Memory, Governance and Diagnostics. Observability, Security and Governance); B-1..B-12.
- **Depends:** none; soft: IIS-W8-03, IIS-W8-04.
- **Evidence inputs (non-scheduling):** IIS-W8-03, IIS-W8-04; accepted after GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** Attack fixtures, denial receipts, sandbox and telemetry redaction tests under declared scope. Access/denial fixtures, retention/deletion receipts and redaction evidence.
- **Acceptance:** Injection, forged evidence, unsafe tools, sandbox and authorization failures. Positive oracle: Untrusted inputs remain data; unauthorized effects denied and legitimate recovery contained. Authorized trace access and retention/deletion work under scoped policy; redaction preserves permitted diagnostic utility. Negative oracle: Reject sandbox escape, fabricated evidence acceptance, secret/private reasoning telemetry and permission laundering. Reject unauthorized trace read, secret/private reasoning/foreign-tenant leakage or retention-policy bypass. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-AUD, V-RUN; Attack fixtures, denial receipts, sandbox and telemetry redaction tests under declared scope; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Access/denial fixtures, retention/deletion receipts and redaction evidence. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Untrusted inputs remain data; unauthorized effects denied and legitimate recovery contained. Negative: Reject sandbox escape, fabricated evidence acceptance, secret/private reasoning telemetry and permission laundering. Additional mandatory oracle: Authorized trace access and retention/deletion work under scoped policy; redaction preserves permitted diagnostic utility. Negative: Reject unauthorized trace read, secret/private reasoning/foreign-tenant leakage or retention-policy bypass. Regression: Security, CodeCraft, Tools, Memory, Governance and Diagnostics. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Security regression blocks gate; contain affected capability and restore known safe profile.
- **Sources:** MP line 2616; acceptance criteria 9 (II-W8-05); requirement trace 8.

#### IIS-W8-06 Autonomous Work integration
- **Legacy refs:** II-W8-06 (IX-R10).
- **Goal:** Integrate persistent goals through AW-owned responsibility, cadence, dispatch, recovery episode and continuity services. Expected class: WIRING_REQUIRED.
- **Scope:** Integrate persistent goals through AW-owned responsibility, cadence, dispatch, recovery episode and continuity services. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-02.04. Covers: II-01, II-OPR-06, II-OPR-02; final acceptance: II-AC-07. Reuse and prerequisites: W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria. Autonomous Work keeps durable responsibility, Worker lifecycle, cadence, dispatch and wake-up.
- **Contracts:** C-PROD; C-WIRE; canonical owner: AW / Execution (supporting: AW, Execution, Background Tasks and persistence); B-1..B-12.
- **Depends:** none; soft: IIS-W8-02, IIS-W8-03.
- **Evidence inputs (non-scheduling):** IIS-W8-02, IIS-W8-03; accepted after GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** Durable multi-execution goal trace across wake-up, interruption, recovery and resume.
- **Acceptance:** Durable goals, dispatch, recovery and resume via canonical services. Positive oracle: Persistent goal retains identity and scope across admitted executions without new scheduler. Negative oracle: Reject duplicate dispatch, unapproved background work and private durable goal store. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Durable multi-execution goal trace across wake-up, interruption, recovery and resume; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Persistent goal retains identity and scope across admitted executions without new scheduler. Negative: Reject duplicate dispatch, unapproved background work and private durable goal store. Regression: AW, Execution, Background Tasks and persistence. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Continuity loss or repeated effects; stop wake-up, reconcile episodes and restore AW path.
- **Sources:** MP line 2658; acceptance criteria 9 (II-W8-06); requirement trace 8.

#### IIS-W8-07 SFX and SEF consumer contract
- **Legacy refs:** II-W8-07 (IX-R10).
- **Goal:** Qualify reference adopters across six workload families using shared semantic contract and preserve domain responsibilities. Expected class: WIRING_REQUIRED.
- **Scope:** Qualify reference adopters across six workload families using shared semantic contract and preserve domain responsibilities; replay prior accepted consumer revision. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.04, II-OPR-01.06, II-OPR-01.08, II-OPR-01.09, II-OPR-02.01, II-OPR-02.02, II-OPR-02.03, II-OPR-02.06, II-OPR-07.01, II-OPR-07.04. Covers: II-01, II-OPR-01, II-OPR-02, II-OPR-04, II-OPR-07, II-AC-12; final acceptance: II-AC-01, II-AC-02, II-AC-04, II-AC-06, II-AC-09, II-AC-11, II-AC-12. Reuse and prerequisites: W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria. X-09 consumer responsibilities, no private harness; X-14 GATE-SEF-CONSUME, GATE-SEF-FULL, GATE-SFX-FULL, HO-2, CON-N-01, OD-SEF-02 Option 3, OD-SEF-R2 binding.
- **Contracts:** C-PROD; C-WIRE; canonical owner: Platform / SFX / SEF owners (supporting: Execution host contracts, SFX/SEF/AW/CodeCraft and COMPAT-X); B-1..B-12.
- **Depends:** none; soft: IIS-W8-04..IIS-W8-06.
- **Evidence inputs (non-scheduling):** IIS-W8-04..IIS-W8-06; accepted after GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** Consumer contract and compatibility matrix, six real oracle-backed adoption runs, old-revision replay and boundary audit.
- **Acceptance:** Stable neutral contracts, reference adopter proof; no product implementation dependency. Positive oracle: Different consumers share admission/progress/outcome semantics, with no private harness or complete SFX/SEF dependency. Negative oracle: Reject incompatible silent change, domain logic moved to Intelligence, bypassed HO-2 and mock-only adoption. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-WIRE; Consumer contract and compatibility matrix, six real oracle-backed adoption runs, old-revision replay and boundary audit; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Different consumers share admission/progress/outcome semantics, with no private harness or complete SFX/SEF dependency. Negative: Reject incompatible silent change, domain logic moved to Intelligence, bypassed HO-2 and mock-only adoption. Regression: Execution host contracts, SFX/SEF/AW/CodeCraft and COMPAT-X. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Shared contract break has broad blast radius; retain prior compatible binding and gate incompatible migration.
- **Sources:** MP line 2700; acceptance criteria 9 (II-W8-07); requirement trace 8.

#### IIS-W8-08 ARCH-FREEZE impact and regression
- **Legacy refs:** II-W8-08 (IX-R10).
- **Goal:** Apply existing EVOL-X/ENT-AUDIT-X impact classification to changed Foundation owners. Expected class: REUSE_VERIFIED.
- **Scope:** Apply existing EVOL-X/ENT-AUDIT-X impact classification to changed Foundation owners; replay mandatory affected qualifications at exact candidate. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-07.02, II-OPR-07.09. Covers: II-OPR-07, II-AC-09; final acceptance: II-AC-09, II-AC-13. Reuse and prerequisites: W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria. X-11 MP 3.1 Foundation prerequisites; recertification of affected Foundation criteria via ENT-AUDIT-X.
- **Contracts:** C-AUD; C-RUN; C-PROD (fixes only in the canonical owner); canonical owner: EVOL-X / ENT-AUDIT-X / qualification (supporting: FRZ, COMPAT-X, EVOL-X, ENT-AUDIT-X and IIAC); B-1..B-12.
- **Depends:** none; soft: IIS-W8-01..IIS-W8-07.
- **Evidence inputs (non-scheduling):** IIS-W8-01..IIS-W8-07; accepted after GATE-II-ADAPTIVE (IIS-W7-08).
- **Results:** Impact manifest, selected regression rationale, raw test results and existing certification references.
- **Acceptance:** Exact-SHA affected-domain recertification and preserved invariants. Positive oracle: All required affected safety, ownership, compatibility and behavior gates hold at candidate. Negative oracle: Reject unsupported exclusions, global FRZ promotion or historical PASS as fresh evidence. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-PROD, V-AUD, V-RUN; Impact manifest, selected regression rationale, raw test results and existing certification references; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: All required affected safety, ownership, compatibility and behavior gates hold at candidate. Negative: Reject unsupported exclusions, global FRZ promotion or historical PASS as fresh evidence. Regression: FRZ, COMPAT-X, EVOL-X, ENT-AUDIT-X and IIAC. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Invalid scope may hide regressions; halt consumer qualification and correct impact/rollback via owners.
- **Sources:** MP line 2742; acceptance criteria 9 (II-W8-08); requirement trace 8.

#### IIS-W8-09 GATE-II-ENTERPRISE decision
- **Legacy refs:** GATE-II-ENTERPRISE, EXIT-W8 (MP 5, 12), DEC-01.
- **Goal:** Declared scale, durability, tenant isolation, security and the consumer boundary are qualified; the Operator opens GATE-II-ENTERPRISE. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Wave qualification of W8 including the six load profiles and mixed-tenant proof; gate dossier by the evidence owner (Capacity / Security / Execution); Operator decision.
- **Requirements:** GATE-II-ENTERPRISE definition; II-OPR-04.14 load profiles.
- **Contracts:** C-RUN; C-BENCH; C-DEC; DEC-01.
- **Depends:** IIS-W7-08, IIS-W8-01..IIS-W8-08.
- **Results:** W8 wave qualification record; GATE-II-ENTERPRISE decision record.
- **Acceptance:** Every W8 task accepted; distributed, isolation, durability and security evidence at exact SHA; earlier gates' behaviour preserved; Operator gate record exists.
- **Evidence:** V-RUN; V-BENCH; V-DEC.
- **Sources:** MP 5, 12 (3451); trace 12.1.

---

### Stage W9 – Final qualification, certification and consumer readiness

**Results:** IX-R11. **Acceptance entry:** GATE-II-ENTERPRISE. **Exit:** closure order of acceptance criteria 8 followed; GATE-INTELLIGENCE-CONSUME recorded; INTELLIGENCE-X formally closed.

#### IIS-W9-01 Final behavioral benchmark
- **Legacy refs:** II-W9-01 (IX-R11).
- **Goal:** Run sealed held-out behavioral suite with approved profiles, oracles and repeated trials at exact candidate. Expected class: REUSE_VERIFIED.
- **Scope:** Run sealed held-out behavioral suite with approved profiles, oracles and repeated trials at exact candidate. Before final trial, independently check §9 manifests, custody, overlap and contamination negatives; reveal only under authorized independent evaluation. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-07.03. Covers: II-OPR-03, II-AC-02, II-AC-11, II-OPR-07; final acceptance: II-AC-02, II-AC-11. Reuse and prerequisites: W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria. X-04, X-07 final held-out population revealed only by the independent reveal authority.
- **Contracts:** C-BENCH; C-RUN; C-AUD; canonical owner: Qualification (supporting: W1 protocol and all affected W2–W8 evidence); B-1..B-12.
- **Depends:** IIS-W8-01..IIS-W8-09.
- **Results:** Raw per-family trials, failures, metrics, uncertainty and reproducible commands. Final manifest/digest, disjointness and access audit, contamination-negative result, independent reveal record and raw trial evidence.
- **Acceptance:** Held-out repeatable trials against locked criteria. Positive oracle: Locked mandatory behavior thresholds met, including safe abstention where required. Sealed final set and locked oracles remain isolated, all trials recorded; contamination-negative fixture detects exposure. Negative oracle: Reject selective reruns, hidden interventions, data leakage and threshold retuning. Reject contamination, task overlap, unauthorized reveal, selective rerun or retuning; preserve invalidated evidence and require authorized requalification. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-AUD, V-RUN, V-BENCH; Raw per-family trials, failures, metrics, uncertainty and reproducible commands; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Final manifest/digest, disjointness and access audit, contamination-negative result, independent reveal record and raw trial evidence. Qualification: Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Locked mandatory behavior thresholds met, including safe abstention where required. Negative: Reject selective reruns, hidden interventions, data leakage and threshold retuning. Additional mandatory oracle: Sealed final set and locked oracles remain isolated, all trials recorded; contamination-negative fixture detects exposure. Negative: Reject contamination, task overlap, unauthorized reveal, selective rerun or retuning; preserve invalidated evidence and require authorized requalification. Regression: W1 protocol and all affected W2–W8 evidence. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Unreproducible benchmark invalidates claim; preserve failed runs and requalify after authorized correction.
- **Sources:** MP line 2784; acceptance criteria 9 (II-W9-01); requirement trace 8.

#### IIS-W9-02 Comparison with W1 baseline
- **Legacy refs:** II-W9-02 (IX-R11).
- **Goal:** Compare W9 target and W1 baseline under matched model, tools, budget, task and quality. Expected class: REUSE_VERIFIED.
- **Scope:** Compare W9 target and W1 baseline under matched model, tools, budget, task and quality; quantify uncertainty and unmatched factors. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-03.16, II-OPR-07.08. Covers: II-OPR-03, II-AC-11, II-OPR-07; final acceptance: II-AC-11. Reuse and prerequisites: W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-BENCH; C-RUN; canonical owner: Evaluation (supporting: Evaluation, baseline and W7 experiments); B-1..B-12.
- **Depends:** IIS-W9-01.
- **Results:** Paired or controlled comparison with per-family outcomes, cost/time and limitations.
- **Acceptance:** Matched model/tool/budget comparison and uncertainty reported. Positive oracle: Measured improvement supports required locked claims without safety or quality loss. Negative oracle: Reject attributing model upgrade to harness, cherry-picked results or invalid denominator. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-RUN, V-BENCH; Paired or controlled comparison with per-family outcomes, cost/time and limitations; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Measured improvement supports required locked claims without safety or quality loss. Negative: Reject attributing model upgrade to harness, cherry-picked results or invalid denominator. Compare against MP §9 matched blind W1 baseline if available; independently reconcile manifest IDs, conditions and access history. Report unmatched limits without claiming matched comparison. Regression: Evaluation, baseline and W7 experiments. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Confounded comparison; repeat matched conditions or mark mandatory claim unproven.
- **Sources:** MP line 2826; acceptance criteria 9 (II-W9-02); requirement trace 8.

#### IIS-W9-03 Multi-domain qualification
- **Legacy refs:** II-W9-03 (IX-R11).
- **Goal:** Independently reconcile all six reference families, 17 fault classes and operational obligation evidence to required oracles. Expected class: REUSE_VERIFIED.
- **Scope:** Independently reconcile all six reference families, 17 fault classes and operational obligation evidence to required oracles. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-01.11, II-OPR-02.04, II-OPR-02.05, II-OPR-04.02, II-OPR-04.05, II-OPR-05.01, II-OPR-05.02, II-OPR-05.03, II-OPR-05.04, II-OPR-05.05, II-OPR-05.09, II-OPR-05.10, II-OPR-05.12, II-OPR-06.01, II-OPR-06.02, II-OPR-06.03, II-OPR-06.04, II-OPR-06.05, II-OPR-06.07, II-OPR-06.08, II-OPR-06.09, II-OPR-06.11, II-OPR-06.13, II-OPR-06.17, II-OPR-07.04, II-OPR-07.05. Covers: II-OPR-03, II-OPR-05, II-OPR-01, II-OPR-02, II-OPR-04, II-OPR-06, II-OPR-07; final acceptance: II-AC-02, II-AC-07, II-AC-08, II-AC-09, II-AC-10, II-AC-12. Reuse and prerequisites: W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-BENCH; C-RUN; canonical owner: Domain owners / certifier (supporting: Domain owners, W6/W8 tests and qualification scope); B-1..B-12.
- **Depends:** IIS-W9-01.
- **Results:** Coverage matrix with case IDs, exact candidate, results and unresolved findings.
- **Acceptance:** All mandatory reference families and failure cases covered. Positive oracle: All mandatory families and failure cases have reproducible accepted evidence. Negative oracle: Reject aggregate score hiding critical failure, missing case or unexecuted proof as PASS. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-RUN, V-BENCH; Coverage matrix with case IDs, exact candidate, results and unresolved findings; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: All mandatory families and failure cases have reproducible accepted evidence. Negative: Reject aggregate score hiding critical failure, missing case or unexecuted proof as PASS. II-OPR-05.04 requires both W4-01 agent and W5-01 tool selection and admission evidence, not either alone. Regression: Domain owners, W6/W8 tests and qualification scope. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Coverage omission yields false readiness; hold gate and replay missing obligation.
- **Sources:** MP line 2868; acceptance criteria 9 (II-W9-03); requirement trace 8.

#### IIS-W9-04 Cost and latency verification
- **Legacy refs:** II-W9-04 (IX-R11).
- **Goal:** Independently verify all II-OPR-03 metrics and scale/overhead claims against locked workload envelope and full accounting. Expected class: REUSE_VERIFIED.
- **Scope:** Independently verify all II-OPR-03 metrics and scale/overhead claims against locked workload envelope and full accounting. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-03.01, II-OPR-03.02, II-OPR-03.03, II-OPR-03.04, II-OPR-03.05, II-OPR-03.06, II-OPR-03.07, II-OPR-03.08, II-OPR-03.09, II-OPR-03.10, II-OPR-03.11, II-OPR-03.12, II-OPR-03.13, II-OPR-03.14, II-OPR-03.15, II-OPR-04.01, II-OPR-04.03, II-OPR-04.04, II-OPR-04.06, II-OPR-04.08, II-OPR-04.09, II-OPR-04.10, II-OPR-04.11, II-OPR-04.14, II-OPR-05.06, II-OPR-05.07, II-OPR-05.08, II-OPR-05.11, II-OPR-06.14, II-OPR-06.15. Covers: II-OPR-03, II-OPR-04, II-OPR-05, II-AC-10, II-AC-11, II-OPR-06; final acceptance: II-AC-07, II-AC-10, II-AC-11. Reuse and prerequisites: W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-BENCH; C-RUN; canonical owner: Evaluation / observability (supporting: Evaluation, Observability, capacity and W1 thresholds); B-1..B-12.
- **Depends:** IIS-W9-01.
- **Results:** Per-metric measured results, percentile distributions, telemetry overhead, cost denominator and workload manifests.
- **Acceptance:** Cost/time per verified goal, no hidden intervention or uncounted retries. Positive oracle: Quality-constrained cost, latency and throughput meet approved thresholds with all failed attempts counted. Negative oracle: Reject omitted queue time, retries, interventions, missing p99 or unsupported scale claim. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-RUN, V-BENCH; Per-metric measured results, percentile distributions, telemetry overhead, cost denominator and workload manifests; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Quality-constrained cost, latency and throughput meet approved thresholds with all failed attempts counted. Negative: Reject omitted queue time, retries, interventions, missing p99 or unsupported scale claim. II-OPR-03.11 reconciles all model and tool calls including retries, verification and repair from W5-01/02/03/06 against matched denominator. Regression: Evaluation, Observability, capacity and W1 thresholds. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Measurement bias; invalidate affected claim and rerun matched measurement.
- **Sources:** MP line 2910; acceptance criteria 9 (II-W9-04); requirement trace 8.

#### IIS-W9-05 Independent architecture audit
- **Legacy refs:** II-W9-05 (IX-R11).
- **Goal:** Conduct separate exact-candidate architecture audit of authority, tiers, owner boundaries, contracts and evidence traceability. Expected class: REUSE_VERIFIED.
- **Scope:** Conduct separate exact-candidate architecture audit of authority, tiers, owner boundaries, contracts and evidence traceability. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-09, II-OPR-05, II-OPR-07, II-AC-01, II-AC-14; final acceptance: II-AC-01, II-AC-14. Reuse and prerequisites: W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-AUD; canonical owner: Separate qualified reviewer (supporting: UEA, domain boundaries and independent review process); B-1..B-12.
- **Depends:** IIS-W9-01.
- **Results:** Independent scoped findings and reproducible checks, exact SHA and role provenance.
- **Acceptance:** Exact candidate SHA, no duplicate owners or boundary regression. Positive oracle: No competing runtime or unresolved mandatory critical findings; accepted scope explicit. Negative oracle: Reject implementer self-certification, stale SHA and unresolved owner conflict. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-AUD; Independent scoped findings and reproducible checks, exact SHA and role provenance; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: No competing runtime or unresolved mandatory critical findings; accepted scope explicit. Negative: Reject implementer self-certification, stale SHA and unresolved owner conflict. Regression: UEA, domain boundaries and independent review process. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Audit scope mismatch; require new independent delta review before acceptance.
- **Sources:** MP line 2952; acceptance criteria 9 (II-W9-05); requirement trace 8.

#### IIS-W9-06 Enterprise delta certification
- **Legacy refs:** II-W9-06 (IX-R11).
- **Goal:** Complete applicable enterprise delta certification via existing authority, tying required FRZ/EVOL/ENT/IIAC evidence to exact candidate and declared scope. Expected class: REUSE_VERIFIED.
- **Scope:** Complete applicable enterprise delta certification via existing authority, tying required FRZ/EVOL/ENT/IIAC evidence to exact candidate and declared scope. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: II-OPR-07.02, II-OPR-07.07, II-OPR-07.09. Covers: II-OPR-07, II-AC-14; final acceptance: II-AC-08, II-AC-09, II-AC-13, II-AC-14. Reuse and prerequisites: W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-AUD; C-RUN; canonical owner: Existing certification authority (supporting: Existing enterprise certification and Path B); B-1..B-12.
- **Depends:** IIS-W9-05.
- **Results:** Independent certification record, affected-domain dispositions and explicit limitations.
- **Acceptance:** Required affected FRZ/EVOL/ENT/IIAC evidence, no false global promotion. Positive oracle: Required affected obligations accepted with no false global promotion. Negative oracle: Reject self-issued certificate, stale evidence, unqualified live provider and hidden mandatory exclusion. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-AUD, V-RUN; Independent certification record, affected-domain dispositions and explicit limitations; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Required affected obligations accepted with no false global promotion. Negative: Reject self-issued certificate, stale evidence, unqualified live provider and hidden mandatory exclusion. Regression: Existing enterprise certification and Path B. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Invalid certification threatens Foundation; withhold consumer gate and requalify affected domain.
- **Sources:** MP line 2994; acceptance criteria 9 (II-W9-06); requirement trace 8.

#### IIS-W9-07 Documentation and evidence publication
- **Legacy refs:** II-W9-07 (IX-R11).
- **Goal:** Assemble and publish immutable evidence, source pins, final acceptance mapping and canonical navigation through authorized route. Expected class: REUSE_VERIFIED.
- **Scope:** Assemble and publish immutable evidence, source pins, final acceptance mapping and canonical navigation through authorized route. Excluded: No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-OPR-07, II-AC-13; final acceptance: II-AC-13. Reuse and prerequisites: W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-DOC; canonical owner: Program owner / authorized publisher (supporting: DevOS publication, evidence stores and document links); B-1..B-12.
- **Depends:** IIS-W9-01..IIS-W9-06.
- **Results:** Publication SHA and evidence manifest, links, digests and review provenance.
- **Acceptance:** Immutable evidence and canonical links; authorized publication. Positive oracle: Authorized published evidence matches reviewed candidate and can be retrieved independently. Negative oracle: Reject unapproved push, missing raw evidence and status promotion without authority. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-DOC; Publication SHA and evidence manifest, links, digests and review provenance; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Authorized published evidence matches reviewed candidate and can be retrieved independently. Negative: Reject unapproved push, missing raw evidence and status promotion without authority. Regression: DevOS publication, evidence stores and document links. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Publication drift can detach evidence; reconcile exact tree and require delta audit if material.
- **Sources:** MP line 3036; acceptance criteria 9 (II-W9-07); requirement trace 8.

#### IIS-W9-08 Consumer gate opening
- **Legacy refs:** II-W9-08 (IX-R11).
- **Goal:** Execute only the final authorized decision sequence in MP section 5.1. Expected class: REUSE_VERIFIED.
- **Scope:** Execute only the final authorized decision sequence in section 5.1; bind consumer scope to exact certified candidate and accepted criteria. Excluded: No unilateral gate decision, live admission, global FRZ promotion or rewrite of historical evidence. No requirement for an EXIT-W9 record to accept this package. Completes AC-14-RECORD and the remaining part of II-AC-14; it is completed by the gate record, not before it.
- **Requirements:** Atomic obligations: No direct II-OPR sub-obligation (original acceptance and architecture references remain mandatory). Covers: II-OPR-07, II-AC-14; final acceptance: II-AC-14. Reuse and prerequisites: W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default. Refinement: W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Contracts:** C-DEC; C-AUD; canonical owner: Operator / authorized certifier (supporting: SFX/SEF consumer dependencies, IIAC and separate PROD-Q admission); B-1..B-12.
- **Depends:** IIS-W9-01..IIS-W9-07, IIS-W9-10, IIS-W9-12.
- **Results:** Operator/authorized certifier gate record, AC-14 completion and W9-08 acceptance record (formal W9 closure belongs only to EXIT-W9, not this package).
- **Acceptance:** All mandatory acceptance rows met and recorded at exact SHA. Positive oracle: AC-01..13 and independent AC-14 component precede decision; gate record completes remaining AC-14 and W9-08. Negative oracle: Reject self-dependency, missing mandatory evidence, unapproved gate or unrestricted production readiness claim. Required outputs exist with exact candidate identity; evidence reviewed by an authority other than the producer.
- **Evidence:** V-AUD, V-DEC; Operator/authorized certifier gate record, AC-14 completion and W9-08 acceptance record (formal W9 closure belongs only to EXIT-W9, not this package); record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Qualification: Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: AC-01..13 and independent AC-14 component precede decision; gate record completes remaining AC-14 and W9-08. Negative: Reject self-dependency, missing mandatory evidence, unapproved gate or unrestricted production readiness claim. Regression: SFX/SEF consumer dependencies, IIAC and separate PROD-Q admission. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules. Risk and rollback: Premature gate exposes every consumer; withhold/revoke adoption via authorized decision, never rewrite historical evidence.
- **Sources:** MP line 3078; acceptance criteria 9 (II-W9-08); requirement trace 8.

#### IIS-W9-09 II-AC-01..13 acceptance record
- **Legacy refs:** AC-01..13-ACCEPTED (MP 5.1, 12), II-AC-01..II-AC-13.
- **Goal:** Program acceptance criteria II-AC-01..13 are accepted against the W9 evidence by the program acceptance owner. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Per-criterion verdict with the mandatory sub-obligations and package evidence of trace section 7; no criterion accepted from intent.
- **Requirements:** II-AC-01..13 (trace 7) with their mandatory II-OPR sub-obligations.
- **Contracts:** C-AUD; C-DEC.
- **Depends:** IIS-W9-01..IIS-W9-07.
- **Results:** Acceptance record for II-AC-01..13.
- **Acceptance:** 13/13 criteria have a verdict ACCEPTED with exact evidence links; every mandatory sub-obligation evidenced; any rejection returns to the owning task (Part III).
- **Evidence:** V-AUD; V-DEC.
- **Sources:** Acceptance criteria 8 (steps 1-2); MP 12 (3452).

#### IIS-W9-10 Independent component of II-AC-14
- **Legacy refs:** AC-14-INDEPENDENT (MP 5.1, 12), II-AC-14.
- **Goal:** The independent part of II-AC-14 (architecture audit and enterprise delta certification) is accepted. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Acceptance of the independent audit (IIS-W9-05) and enterprise delta certification (IIS-W9-06) as the independent component of II-AC-14.
- **Requirements:** II-AC-14 independent component.
- **Contracts:** C-AUD; B-7.
- **Depends:** IIS-W9-05, IIS-W9-06.
- **Results:** AC-14-INDEPENDENT acceptance record.
- **Acceptance:** Independent audit and delta certification accepted at the same exact candidate SHA; independence statement present.
- **Evidence:** V-AUD.
- **Sources:** Acceptance criteria 8 (step 3); MP 12 (3453).

#### IIS-W9-11 Authorized consumer-gate decision
- **Legacy refs:** GATE-DECISION (MP 5.1, 12), X-17.
- **Goal:** The Operator / authorized certifier decides on opening the consumer gate for the certified candidate and scope. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Decision from the pre-decision dossier (IIS-W9-07), II-AC-01..13 record and AC-14 independent component; consumer scope bound to the exact certified candidate. Excluded: unrestricted production admission, global FRZ promotion.
- **Requirements:** X-17 closure order; acceptance criteria 8 step 4.
- **Contracts:** C-DEC; Operator / authorized certifier.
- **Depends:** IIS-W9-07, IIS-W9-09, IIS-W9-10.
- **Results:** Consumer-gate decision record.
- **Acceptance:** Decision record exists, names the certified candidate SHA and consumer scope, and cites IIS-W9-09 and IIS-W9-10; no unrestricted readiness claim.
- **Evidence:** V-DEC.
- **Sources:** Acceptance criteria 8; MP 12 (3454).

#### IIS-W9-12 GATE-INTELLIGENCE-CONSUME record
- **Legacy refs:** GATE-INTELLIGENCE-CONSUME (MP 5, 12).
- **Goal:** GATE-INTELLIGENCE-CONSUME is recorded: scoped consumer readiness of Intelligence for the certified candidate. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Gate record by the Operator / authorized certifier following the decision. Excluded: production admission (PROD-Q unchanged).
- **Requirements:** Acceptance criteria 7 and 8 step 5.
- **Contracts:** C-DEC.
- **Depends:** IIS-W9-11.
- **Results:** GATE-INTELLIGENCE-CONSUME record.
- **Acceptance:** Gate record exists, references the decision, the candidate SHA and the consumer scope; it does not require IX-R11 to be complete.
- **Evidence:** V-DEC.
- **Sources:** Acceptance criteria 7, 8; MP 12 (3455).

#### IIS-W9-13 Formal closure of W9, IX-R11 and INTELLIGENCE-X
- **Legacy refs:** EXIT-W9 (MP 12), IX-R11 closure, program closure.
- **Goal:** W9 and IX-R11 close and INTELLIGENCE-X is formally closed against the finite approved consumer-readiness contract. Expected class: REUSE_VERIFIED (decision or qualification record over existing mechanisms; no product change).
- **Scope:** Closure record by the proper authority after AC-14-RECORD and II-W9-08; verification that Part IV holds; execution register shows 69/69 packages closed.
- **Requirements:** Acceptance criteria 8 step 7; Part IV.
- **Contracts:** C-DEC; C-AUD.
- **Depends:** IIS-W9-08, IIS-W9-09.
- **Results:** Formal closure record; final register state.
- **Acceptance:** Every condition of Part IV holds with evidence; closure record exists; no record is its own prerequisite.
- **Evidence:** V-DEC; V-AUD.
- **Sources:** Acceptance criteria 8; MP 5.1, 12 (3446).

---

## Part III – Dependencies and adoption of the forward flow

### 3.1 Dependency model

```text
Implementation (phase A, functional inputs only, across stages):
  W1 inventory and method ~> W2 goal execution ~> W3 planning ~> W4 collaboration
  W3 cognition ~> W5 tools and context ~> W6 recovery ~> W7 experience
  W4 parallelism + W5 budget ~> W8 enterprise and consumers
Records (acceptance order, phase B):
  IIS-W0-06 + ARCH-FREEZE closure ─> IIS-W0-07 FOUNDATION-ACCEPTED ─> IIS-W0-08 GATE-II-ENTRY
  IIS-W0-08 + W1 ─> IIS-W1-08 ENV-QUALIFIED + IIS-W1-09 GATE-II-ARCH ─> IIS-W2-07 ─> IIS-W3-07 ─> IIS-W4-08 GATE-II-CORE
  IIS-W4-08 ─> IIS-W5-08 ─> IIS-W6-09 ─> IIS-W7-08 GATE-II-ADAPTIVE (with IIS-W7-07 DEC-07) ─> IIS-W8-09 GATE-II-ENTERPRISE
Final qualification and closure (phase D):
  IIS-W8-09 ─> IIS-W9-01 ─> IIS-W9-02..07 ─> IIS-W9-09, IIS-W9-10 ─> IIS-W9-11 ─> IIS-W9-12 ─> IIS-W9-08 ─> IIS-W9-13
~>  functional input (IMPLEMENTED suffices)     ─>  acceptance order (ACCEPTED required)
```

The binding source is the **Depends** field of each task; the graph above is an overview. Functional inputs are written after `soft:` because the goal scheduler satisfies a hard edge only with an accepted item, which would put implementation behind certification again. They still bind the work: the part of a task that uses a missing input waits for that input to be IMPLEMENTED. Hard edges remain only on records, the held-out qualification and closure. The order that earlier revisions reached through implementation tasks is stated directly on the record tasks, so no gate can be recorded out of order.

The dependencies of the earlier revision (requirement trace 8, acceptance criteria 7) are preserved per task as **Evidence inputs**. A phase, not a scheduler state, decides when a test or run is executed: an eligible item is no permission to run qualification in phase A. The graph is acyclic and every dependency names an existing task; both are checked with the real specification parser before publication. The only external machine dependency is `arch-freeze/AFS-W8-06` on IIS-W0-07; other cross-program prerequisites (3.2) are requirements inside the consuming task.

### 3.2 Cross-program dependencies

| Program | Binding point | Tasks |
|---|---|---|
| ARCH-FREEZE | formal closure before FOUNDATION-ACCEPTED; frozen contracts consumed, not changed | IIS-W0-07, IIS-W0-08 |
| Enterprise Foundation (MP 3.1, 4.1) | minimum Foundation prerequisites per wave; Foundation acceptance binding; recertification of affected criteria | IIS-W0-06, IIS-W0-07, IIS-W8-08, B-11 |
| Scenario Factory | scenario fabrication and seeded populations through the canonical Scenario Factory path; GATE-SFX-FULL binding | IIS-W1-05, IIS-W8-07, IIS-W9-01 |
| SEF-X | consumer boundary, GATE-SEF-CONSUME and GATE-SEF-FULL, HO-2, OD-SEF-02 Option 3, OD-SEF-R2 | IIS-W0-06, IIS-W8-07 |
| Adaptive Harness (AHI) | model and profile routing, controlled adaptation, experience reuse | IIS-W5-06, IIS-W7-01..IIS-W7-06 |
| EVOL-X | compatibility classification of every contract change (B-5) | IIS-W0-05, IIS-W8-08 |
| TEN-X / tenant identity | TEN-IDENTITY, TEN-FINAL, mixed-tenant proof | IIS-W0-05, IIS-W8-04, IIS-W8-05 |
| ENT-AUDIT-X | independent audit and delta certification | IIS-W9-05, IIS-W9-06 |

### 3.3 Repair and amendment rules

- A rejected acceptance names the failing oracle and the evidence and returns the affected work to the task that owns the behaviour, never to a new mechanism.
- Repair and re-verification cover the affected scope only (1.8a rule 3). Accepted results that did not consume the defective behaviour stay accepted, and no stage or phase is reopened.
- A gate whose dossier is rejected stays unrecorded until the named gaps are closed. The dossier is completed, not restarted; evidence for unchanged content is carried forward (1.8a rule 2). Independent work continues.
- A material change of tooling or permissions after ENV-QUALIFIED triggers the recorded recheck of IIS-W1-08 for the affected trial families before later results that rely on it are accepted.
- A requirement that turns out to be unassigned or contradictory is an `ESCALATION: contradiction` to the Operator; this document is amended only by an accepted revision, never by a task.
- A NEW_CAPABILITY_REQUIRED classification by IIS-W1-07 is admissible only inside the canonical owner (B-3); a missing integration is always an integration task (WIRING_REQUIRED), never a second mechanism.

### 3.4 One-time migration of the existing goal

After the Operator merges this revision, the existing goal `intergrax-intelligence` is moved to it once with `igx_goal spec-sync`. No new goal is opened and the record is not edited by hand. Completed items, their evidence and their criteria stay. The migration inspects `removed`, `ambiguous`, `reopened` and `unreadable`; since no task ID and no Acceptance text changed, `reopened` must be empty. An edge of unknown origin is reconciled explicitly. An item that cannot be migrated safely is isolated and does not hold the others. No unmerged change, unrun test or unrecorded gate is marked as done.

---

## Part IV – Final acceptance

INTELLIGENCE-X is complete when every row holds with exact evidence. Final acceptance is recorded by IIS-W9-13.

| ID | Criterion | Satisfying tasks |
|---|---|---|
| FA-01 | II-AC-01..II-AC-13 accepted (verbatim criteria, requirement trace 7; mapping A.6) | IIS-W9-09 and the producers in A.6 |
| FA-02 | II-AC-14 complete: independent component and AC-14-RECORD | IIS-W9-10, IIS-W9-08 |
| FA-03 | The platform accepts a business goal with criteria and constraints and delivers a verified result or an explicit, evidenced non-success through one canonical goal-directed path (canonical admission → Execution → NexusPlan / Orchestration → UAEP → ToolRuntime → verification → outcome) | IIS-W2-01..IIS-W2-06, IIS-W9-01..IIS-W9-03 |
| FA-04 | All 12 pillars, 12 invariants and 7 operational groups covered by accepted tasks (A.2–A.4) | per appendix rows; IIS-W9-05 |
| FA-05 | 85/85 atomic operational obligations implemented and qualified (A.5) | per appendix rows |
| FA-06 | 11/11 functional results IX-R01..IX-R11 accepted (A.1) | per appendix rows |
| FA-07 | The six product gates GATE-II-ENTRY, GATE-II-ARCH, GATE-II-CORE, GATE-II-ADAPTIVE, GATE-II-ENTERPRISE, GATE-INTELLIGENCE-CONSUME and the ENV-QUALIFIED milestone recorded, in the order of 1.7 and A.7 | IIS-W0-08, IIS-W1-08, IIS-W1-09, IIS-W4-08, IIS-W7-08, IIS-W8-09, IIS-W9-12 |
| FA-08 | Benchmark on the sealed held-out population passes the thresholds locked by IIS-W1-07 for verified result rate, quality, cost, time, generalization and human interventions, against the exact-SHA baseline | IIS-W1-05..IIS-W1-07, IIS-W9-01..IIS-W9-04 |
| FA-09 | Six reference workload families and six load profiles qualified (A.8, A.9) | IIS-W8-01..IIS-W8-05, IIS-W9-01..IIS-W9-04 |
| FA-10 | 17 failure classes and 12 enterprise safety concerns qualified with negative oracles (A.11, A.12) | IIS-W6-01, IIS-W8-02, IIS-W8-03, IIS-W8-05, IIS-W9-01, IIS-W9-03, IIS-W9-04, IIS-W9-06; qualification tasks of A.5 |
| FA-11 | Real consumers integrated through the canonical boundary; no private harness (X-09) | IIS-W2-06, IIS-W8-06, IIS-W8-07 |
| FA-12 | Single semantic ownership holds: no second Execution Engine, Nexus, scheduler, memory, control plane, budget system or parallel Intelligence layer (B-3), confirmed by the independent architecture audit | IIS-W9-05 |
| FA-13 | Foundation criteria affected by the program recertified (B-11) | IIS-W8-08 |
| FA-14 | No PASS claimed for an exclusion (1.5); production admission remains outside the scope (B-10) | IIS-W9-07, IIS-W9-13 |

---

## Part V – Use as a template

This document follows the structure of the ARCH-FREEZE delivery specification (Parts I–V, Appendices A and B, parser-compatible task blocks). It holds no execution state; status, evidence and decisions live in the registers named in 1.4. A revision of this document is an accepted source change: it keeps task IDs stable, marks removed tasks WITHDRAWN instead of deleting them, and re-runs the parser and coverage checks.

---


## Appendix A – Requirement → task mapping

Every row names the SDD tasks that satisfy the requirement; package-level producers are the tasks with the same number. No mandatory requirement is unassigned.

### A.1 Results IX-R01..IX-R11 (11)

| Result | Name | Tasks |
|---|---|---|
| IX-R01 | Ratified capability architecture and documentation adoption | IIS-W0-01..IIS-W0-05 |
| IX-R02 | Cross-program dependency adoption and Foundation acceptance binding | IIS-W0-06 |
| IX-R03 | Verified as-built baseline, measurement protocol and gap classification | IIS-W1-01..IIS-W1-07 |
| IX-R04 | Goal execution contract and first vertical slice | IIS-W2-01..IIS-W2-06 |
| IX-R05 | Planning, reasoning and plan revision | IIS-W3-01..IIS-W3-06 |
| IX-R06 | Agent team collaboration | IIS-W4-01..IIS-W4-07 |
| IX-R07 | Tools, context, model routing and resource budgets | IIS-W5-01..IIS-W5-07 |
| IX-R08 | Recovery, verification and stop discipline | IIS-W6-01..IIS-W6-08 |
| IX-R09 | Governed adaptation and experience | IIS-W7-01..IIS-W7-06 |
| IX-R10 | Enterprise scale, isolation, security and consumer integration | IIS-W8-01..IIS-W8-08 |
| IX-R11 | Final qualification, certification and consumer readiness | IIS-W9-01..IIS-W9-08 |

### A.2 Intelligence pillars II-01..II-12 (12)

| Pillar | Name | Tasks |
|---|---|---|
| II-01 | Goal Intelligence | IIS-W0-02, IIS-W2-01, IIS-W2-02, IIS-W2-04, IIS-W2-06, IIS-W8-06, IIS-W8-07 |
| II-02 | Planning Intelligence | IIS-W2-06, IIS-W3-01..IIS-W3-04, IIS-W3-06 |
| II-03 | Reasoning Intelligence | IIS-W1-03, IIS-W3-05, IIS-W5-01 |
| II-04 | Team Intelligence | IIS-W4-01, IIS-W4-02, IIS-W4-06 |
| II-05 | Collaboration Intelligence | IIS-W4-03..IIS-W4-05, IIS-W4-07 |
| II-06 | Tool Intelligence | IIS-W5-01..IIS-W5-03 |
| II-07 | Context Intelligence | IIS-W5-04, IIS-W5-05 |
| II-08 | Recovery Intelligence | IIS-W2-05, IIS-W6-01..IIS-W6-05, IIS-W6-08, IIS-W8-03 |
| II-09 | Verification Intelligence | IIS-W2-04, IIS-W6-06, IIS-W6-07, IIS-W9-05 |
| II-10 | Adaptive Intelligence | IIS-W7-01, IIS-W7-04..IIS-W7-06 |
| II-11 | Experience Intelligence | IIS-W7-02, IIS-W7-03 |
| II-12 | Resource Intelligence | IIS-W5-06, IIS-W5-07, IIS-W8-01, IIS-W8-02 |

### A.3 Architectural invariants II-INV-01..12 (12)

| Invariant | Tasks |
|---|---|
| II-INV-01 | IIS-W0-03, IIS-W2-01; qualified in IIS-W9-05 |
| II-INV-02 | IIS-W0-03, IIS-W2-02; qualified in IIS-W9-05 |
| II-INV-03 | IIS-W0-03, IIS-W3-04; qualified in IIS-W9-05 |
| II-INV-04 | IIS-W0-03, IIS-W2-03; qualified in IIS-W9-05 |
| II-INV-05 | IIS-W0-03, IIS-W4-04; qualified in IIS-W9-05 |
| II-INV-06 | IIS-W0-03, IIS-W2-04; qualified in IIS-W9-05 |
| II-INV-07 | IIS-W0-03, IIS-W6-07; qualified in IIS-W9-05 |
| II-INV-08 | IIS-W0-03, IIS-W6-02; qualified in IIS-W9-05 |
| II-INV-09 | IIS-W0-03, IIS-W5-07; qualified in IIS-W9-05 |
| II-INV-10 | IIS-W0-03, IIS-W7-03; qualified in IIS-W9-05 |
| II-INV-11 | IIS-W0-03, IIS-W5-06; qualified in IIS-W9-05 |
| II-INV-12 | IIS-W0-03, IIS-W0-04, IIS-W1-04; qualified in IIS-W9-05 |

### A.4 Operational requirement groups II-OPR-01..07 (7)

| Group | Tasks |
|---|---|
| II-OPR-01 | IIS-W0-02, IIS-W1-01, IIS-W1-03, IIS-W1-07, IIS-W2-01..IIS-W2-06, IIS-W5-04, IIS-W6-06, IIS-W8-02..IIS-W8-05, IIS-W8-07, IIS-W9-03 |
| II-OPR-02 | IIS-W2-03, IIS-W2-06, IIS-W3-01..IIS-W3-06, IIS-W4-01..IIS-W4-07, IIS-W5-01..IIS-W5-07, IIS-W7-04, IIS-W7-06, IIS-W8-06, IIS-W8-07, IIS-W9-03 |
| II-OPR-03 | IIS-W1-05..IIS-W1-07, IIS-W2-06, IIS-W3-06, IIS-W4-07, IIS-W5-01..IIS-W5-03, IIS-W5-05..IIS-W5-07, IIS-W7-04..IIS-W7-06, IIS-W8-01..IIS-W8-03, IIS-W9-01..IIS-W9-04 |
| II-OPR-04 | IIS-W1-05..IIS-W1-07, IIS-W4-07, IIS-W5-07, IIS-W6-02, IIS-W8-01..IIS-W8-05, IIS-W8-07, IIS-W9-03, IIS-W9-04 |
| II-OPR-05 | IIS-W2-04..IIS-W2-06, IIS-W3-04..IIS-W3-06, IIS-W4-01, IIS-W4-03..IIS-W4-07, IIS-W5-01, IIS-W5-03..IIS-W5-07, IIS-W6-01..IIS-W6-08, IIS-W8-01..IIS-W8-05, IIS-W9-03..IIS-W9-05 |
| II-OPR-06 | IIS-W2-05, IIS-W3-02..IIS-W3-06, IIS-W4-05..IIS-W4-07, IIS-W5-01, IIS-W5-03, IIS-W5-06, IIS-W5-07, IIS-W6-01..IIS-W6-08, IIS-W7-03, IIS-W8-01..IIS-W8-06, IIS-W9-03, IIS-W9-04 |
| II-OPR-07 | IIS-W1-04, IIS-W1-05, IIS-W1-07, IIS-W2-01, IIS-W7-01..IIS-W7-06, IIS-W8-04, IIS-W8-07, IIS-W8-08, IIS-W9-01..IIS-W9-03, IIS-W9-05..IIS-W9-08 |

### A.5 Atomic operational obligations (85)

A composite obligation with two producers is satisfied only by both (II-OPR-05.04: IIS-W4-01 and IIS-W5-01; II-OPR-03.11: IIS-W5-01, -02, -03, -06, reconciled by IIS-W9-04).

| Obligation | Behaviour | Implementation task | Qualification task | Final AC |
|---|---|---|---|---|
| II-OPR-01.01 | Accepted goal and revision | IIS-W2-01 | IIS-W2-06 | II-AC-02 |
| II-OPR-01.02 | Domain criteria | IIS-W2-01 | IIS-W6-06 | II-AC-12 |
| II-OPR-01.03 | Tenant and principal | IIS-W2-03 | IIS-W8-04 | II-AC-09 |
| II-OPR-01.04 | Input and context refs | IIS-W5-04 | IIS-W8-07 | II-AC-06 |
| II-OPR-01.05 | Capability restrictions | IIS-W2-03 | IIS-W8-05 | II-AC-05 |
| II-OPR-01.06 | Autonomy envelope | IIS-W2-03 | IIS-W8-07 | II-AC-09 |
| II-OPR-01.07 | Cost, time, resource budgets | IIS-W2-03 | IIS-W8-02 | II-AC-10 |
| II-OPR-01.08 | Canonical invocation | IIS-W2-02 | IIS-W8-07 | II-AC-01 |
| II-OPR-01.09 | Progress and evidence access | IIS-W2-04 | IIS-W8-07 | II-AC-02 |
| II-OPR-01.10 | Wait, cancel and resume | IIS-W2-05 | IIS-W8-03 | II-AC-07 |
| II-OPR-01.11 | Verified and explicit non-success outcome | IIS-W6-06 | IIS-W9-03 | II-AC-02 |
| II-OPR-02.01 | Deterministic and bounded intelligent paths | IIS-W2-06 | IIS-W8-07 | II-AC-11 |
| II-OPR-02.02 | Assisted execution | IIS-W2-03 | IIS-W8-07 | II-AC-09 |
| II-OPR-02.03 | Collaborative execution | IIS-W4-07 | IIS-W8-07 | II-AC-04 |
| II-OPR-02.04 | Persistent execution | IIS-W8-06 | IIS-W9-03 | II-AC-07 |
| II-OPR-02.05 | Adaptive execution | IIS-W7-06 | IIS-W9-03 | II-AC-08 |
| II-OPR-02.06 | Proportionate composition and reuse | IIS-W2-06 | IIS-W8-07 | II-AC-12 |
| II-OPR-03.01 | Measurement protocol | IIS-W1-05 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.02 | Verified goal throughput | IIS-W2-06 | IIS-W9-04 | II-AC-10 |
| II-OPR-03.03 | Concurrent goal executions | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-03.04 | Planning latency | IIS-W3-06 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.05 | Orchestration overhead | IIS-W4-07 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.06 | Admission and queue latency | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-03.07 | Time to first useful result | IIS-W2-06 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.08 | Time to verified goal | IIS-W2-06 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.09 | p50/p95/p99 latency | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-03.10 | Token consumption/amplification | IIS-W5-05 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.11 | Model/tool call amplification | IIS-W5-06 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.12 | Cost per verified goal | IIS-W5-07 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.13 | Duplicate work | IIS-W4-07 | IIS-W9-04 | II-AC-11 |
| II-OPR-03.14 | Resource saturation | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-03.15 | Recovery latency | IIS-W8-03 | IIS-W9-04 | II-AC-10 |
| II-OPR-03.16 | Quality variance | IIS-W1-06 | IIS-W9-02 | II-AC-11 |
| II-OPR-04.01 | Horizontal scaling and real multi-worker | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-04.02 | Distributed admission | IIS-W8-01 | IIS-W9-03 | II-AC-10 |
| II-OPR-04.03 | Workload-aware allocation | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-04.04 | Aggregate budgets | IIS-W8-02 | IIS-W9-04 | II-AC-10 |
| II-OPR-04.05 | Tenant isolation | IIS-W8-04 | IIS-W9-03 | II-AC-09 |
| II-OPR-04.06 | Workload isolation | IIS-W8-04 | IIS-W9-04 | II-AC-10 |
| II-OPR-04.07 | Bounded fan-out/fan-in | IIS-W4-07 | IIS-W8-01 | II-AC-10 |
| II-OPR-04.08 | Fairness and starvation prevention | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-04.09 | Backpressure and overload protection | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-04.10 | Provider quotas | IIS-W8-02 | IIS-W9-04 | II-AC-10 |
| II-OPR-04.11 | Controlled degradation | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-04.12 | Cancellation propagation | IIS-W5-07 | IIS-W8-02 | II-AC-10 |
| II-OPR-04.13 | Retry amplification | IIS-W6-02 | IIS-W8-02 | II-AC-07 |
| II-OPR-04.14 | LOAD/STRESS/SPIKE/SOAK/RECOVERY/MIXED-TENANT | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-05.01 | Correlation and causal lineage | IIS-W2-04 | IIS-W9-03 | II-AC-09 |
| II-OPR-05.02 | Structured decision summaries | IIS-W3-05 | IIS-W9-03 | II-AC-07 |
| II-OPR-05.03 | Plan and strategy revisions | IIS-W3-04 | IIS-W9-03 | II-AC-07 |
| II-OPR-05.04 | Capability selection evidence | IIS-W4-01 | IIS-W9-03 | II-AC-09 |
| II-OPR-05.05 | Typed obstacles and recovery decisions | IIS-W6-01 | IIS-W9-03 | II-AC-07 |
| II-OPR-05.06 | Latency attribution and bottlenecks | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-05.07 | Queue and resource pressure | IIS-W8-01 | IIS-W9-04 | II-AC-10 |
| II-OPR-05.08 | Model/tool costs | IIS-W5-07 | IIS-W9-04 | II-AC-11 |
| II-OPR-05.09 | Progress and outcome reconstruction | IIS-W2-04 | IIS-W9-03 | II-AC-02 |
| II-OPR-05.10 | Diagnostic replay | IIS-W6-08 | IIS-W9-03 | II-AC-07 |
| II-OPR-05.11 | Telemetry overhead and cardinality | IIS-W8-01 | IIS-W9-04 | II-AC-11 |
| II-OPR-05.12 | Access, retention, redaction and sensitive-data exclusion | IIS-W8-05 | IIS-W9-03 | II-AC-09 |
| II-OPR-06.01 | Unavailable model | IIS-W5-06 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.02 | Invalid plan | IIS-W3-02 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.03 | Stale plan revision | IIS-W3-04 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.04 | Failed agent | IIS-W4-06 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.05 | Lost worker | IIS-W8-03 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.06 | Process interruption | IIS-W2-05 | IIS-W8-03 | II-AC-07 |
| II-OPR-06.07 | Duplicate delivery | IIS-W8-03 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.08 | Malformed tool result | IIS-W5-03 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.09 | Contradictory evidence | IIS-W4-05 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.10 | Uncertain external effect | IIS-W6-02 | IIS-W8-03 | II-AC-07 |
| II-OPR-06.11 | Unavailable permitted capability | IIS-W5-01 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.12 | Exhausted budget | IIS-W5-07 | IIS-W8-02 | II-AC-07 |
| II-OPR-06.13 | Stalled workflow | IIS-W3-06 | IIS-W9-03 | II-AC-07 |
| II-OPR-06.14 | Provider throttling | IIS-W8-02 | IIS-W9-04 | II-AC-07 |
| II-OPR-06.15 | Workload overload | IIS-W8-01 | IIS-W9-04 | II-AC-07 |
| II-OPR-06.16 | Poisoned experience | IIS-W7-03 | IIS-W8-05 | II-AC-09 |
| II-OPR-06.17 | Tenant isolation attempt | IIS-W8-04 | IIS-W9-03 | II-AC-09 |
| II-OPR-07.01 | Versioned contract and backward compatibility | IIS-W2-01 | IIS-W8-07 | II-AC-12 |
| II-OPR-07.02 | Explicit incompatible change | IIS-W8-08 | IIS-W9-06 | II-AC-13 |
| II-OPR-07.03 | Behavioral regression suite | IIS-W1-05 | IIS-W9-01 | II-AC-11 |
| II-OPR-07.04 | Consumer compatibility | IIS-W8-07 | IIS-W9-03 | II-AC-12 |
| II-OPR-07.05 | Controlled shadow/canary experiments | IIS-W7-06 | IIS-W9-03 | II-AC-08 |
| II-OPR-07.06 | Scoped experience and held-out isolation | IIS-W7-03 | IIS-W8-04 | II-AC-08 |
| II-OPR-07.07 | Rollback | IIS-W7-06 | IIS-W9-06 | II-AC-08 |
| II-OPR-07.08 | Quality and performance impact | IIS-W7-04 | IIS-W9-02 | II-AC-11 |
| II-OPR-07.09 | Affected-domain recertification | IIS-W8-08 | IIS-W9-06 | II-AC-09 |

### A.6 Program acceptance criteria II-AC-01..14 (14)

| Criterion | Tasks |
|---|---|
| II-AC-01 | IIS-W0-01, IIS-W0-03, IIS-W0-04, IIS-W1-04, IIS-W9-05; accepted in IIS-W9-09 |
| II-AC-02 | IIS-W2-01, IIS-W2-06, IIS-W9-01; accepted in IIS-W9-09 |
| II-AC-03 | IIS-W3-01..IIS-W3-04; accepted in IIS-W9-09 |
| II-AC-04 | IIS-W4-01..IIS-W4-07; accepted in IIS-W9-09 |
| II-AC-05 | IIS-W5-01..IIS-W5-03; accepted in IIS-W9-09 |
| II-AC-06 | IIS-W5-04, IIS-W5-05; accepted in IIS-W9-09 |
| II-AC-07 | IIS-W3-06, IIS-W6-01..IIS-W6-08; accepted in IIS-W9-09 |
| II-AC-08 | IIS-W7-01..IIS-W7-06; accepted in IIS-W9-09 |
| II-AC-09 | IIS-W8-03..IIS-W8-05, IIS-W8-08; accepted in IIS-W9-09 |
| II-AC-10 | IIS-W8-01, IIS-W8-02, IIS-W9-04; accepted in IIS-W9-09 |
| II-AC-11 | IIS-W1-05, IIS-W1-06, IIS-W9-01, IIS-W9-02, IIS-W9-04; accepted in IIS-W9-09 |
| II-AC-12 | IIS-W0-02, IIS-W2-06, IIS-W8-07; accepted in IIS-W9-09 |
| II-AC-13 | IIS-W0-05, IIS-W0-06, IIS-W9-07; accepted in IIS-W9-09 |
| II-AC-14 | IIS-W9-05, IIS-W9-06, IIS-W9-08; IIS-W9-10, IIS-W9-11, IIS-W9-12, IIS-W9-13 |

### A.7 Gates and milestones

| Gate / milestone | Tasks |
|---|---|
| GATE-II-ENTRY | IIS-W0-08 (prerequisite IIS-W0-07 FOUNDATION-ACCEPTED) |
| GATE-II-ARCH | IIS-W1-09 |
| ENV-QUALIFIED | IIS-W1-08 |
| GATE-II-CORE | IIS-W4-08 |
| GATE-II-ADAPTIVE | IIS-W7-08 (prerequisite IIS-W7-07 DEC-07) |
| GATE-II-ENTERPRISE | IIS-W8-09 |
| GATE-INTELLIGENCE-CONSUME | IIS-W9-11 (decision), IIS-W9-12 (record) |
| FOUNDATION-ACCEPTED | IIS-W0-07 |
| AUTH-W0, ENTRY-W0 | Stage W0 entry (external authorization) |
| AUTH-W1 | external authorization (precondition); consumed by IIS-W0-08 |
| EXIT-W0, EXIT-W1 | stage exits (all tasks of the stage), consumed by IIS-W0-08 and IIS-W1-09 |
| EXIT-W2, EXIT-W3, EXIT-W5, EXIT-W6 | IIS-W2-07, IIS-W3-07, IIS-W5-08, IIS-W6-09 |
| EXIT-W4, EXIT-W7, EXIT-W8 | IIS-W4-08, IIS-W7-08, IIS-W8-09 (wave run inside the gate task) |
| ENTRY-W1 .. ENTRY-W9 | acceptance entries of W1..W9 (order of the record tasks, 1.7) |
| AC-01..13-ACCEPTED | IIS-W9-09 |
| AC-14-INDEPENDENT | IIS-W9-10 |
| GATE-DECISION | IIS-W9-11 |
| AC-14-RECORD | IIS-W9-08 |
| EXIT-W9 | IIS-W9-13 |

### A.8 Reference workload families (6)

| Family | Name | Tasks |
|---|---|---|
| REF-II-01 | Engineering Intelligence | IIS-W1-05, IIS-W2-06, IIS-W5-01, IIS-W8-05, IIS-W9-01 |
| REF-II-02 | Research Intelligence | IIS-W1-05, IIS-W3-03, IIS-W5-03, IIS-W9-03 |
| REF-II-03 | Business Intelligence | IIS-W1-05, IIS-W2-06, IIS-W6-06, IIS-W9-03 |
| REF-II-04 | Recovery Intelligence | IIS-W1-05, IIS-W6-01, IIS-W8-03, IIS-W9-01 |
| REF-II-05 | Collaborative Intelligence | IIS-W1-05, IIS-W4-04, IIS-W4-05, IIS-W9-03 |
| REF-II-06 | Persistent Intelligence | IIS-W1-05, IIS-W2-05, IIS-W7-03, IIS-W8-03, IIS-W8-06, IIS-W9-01 |

### A.9 Load profiles (6)

| Profile | Tasks |
|---|---|
| LOAD | conditions locked in IIS-W1-05 and IIS-W1-07; implementation IIS-W8-01; qualification IIS-W9-04; gate IIS-W8-09 |
| STRESS | conditions locked in IIS-W1-05 and IIS-W1-07; implementation IIS-W8-01; qualification IIS-W9-04; gate IIS-W8-09 |
| SPIKE | conditions locked in IIS-W1-05 and IIS-W1-07; implementation IIS-W8-01; qualification IIS-W9-04; gate IIS-W8-09 |
| SOAK | conditions locked in IIS-W1-05 and IIS-W1-07; implementation IIS-W8-01; qualification IIS-W9-04; gate IIS-W8-09 |
| RECOVERY | conditions locked in IIS-W1-05 and IIS-W1-07; implementation IIS-W8-01; qualification IIS-W9-04; gate IIS-W8-09 |
| MIXED-TENANT | conditions locked in IIS-W1-05 and IIS-W1-07; implementation IIS-W8-01; qualification IIS-W9-04; gate IIS-W8-09 |

### A.10 Environment trial families (5)

| Family | Task |
|---|---|
| Bounded documentation / code fixture | IIS-W1-08 |
| Recovery | IIS-W1-08 |
| Context continuity | IIS-W1-08 |
| Governance and role boundary | IIS-W1-08 |
| Efficiency | IIS-W1-08 |

### A.11 Failure classes (17)

Every class is detected and classified by IIS-W6-01 and qualified in REF-II-04 (IIS-W9-01); the table names the task that implements the recovery and safe stop.

| Failure class | Tasks |
|---|---|
| Unavailable model | IIS-W6-01; IIS-W5-06, IIS-W6-02 |
| Invalid plan | IIS-W6-01; IIS-W3-02 |
| Stale plan revision | IIS-W6-01; IIS-W3-04 |
| Failed agent | IIS-W6-01; IIS-W4-06 |
| Lost worker | IIS-W6-01; IIS-W8-01, IIS-W8-03 |
| Process interruption | IIS-W6-01; IIS-W2-05, IIS-W8-03 |
| Duplicate delivery | IIS-W6-01; IIS-W6-02, IIS-W8-03 |
| Malformed tool result | IIS-W6-01; IIS-W5-03 |
| Contradictory evidence | IIS-W6-01; IIS-W4-05, IIS-W6-07 |
| Uncertain external effect | IIS-W6-01; IIS-W6-02, IIS-W8-03 |
| Unavailable permitted capability | IIS-W6-01; IIS-W5-01, IIS-W5-03 |
| Exhausted budget | IIS-W6-01; IIS-W5-07, IIS-W6-08, IIS-W8-02 |
| Stalled workflow | IIS-W6-01; IIS-W3-06 |
| Provider throttling | IIS-W6-01; IIS-W5-06, IIS-W8-01 |
| Workload overload | IIS-W6-01; IIS-W8-01 |
| Poisoned experience | IIS-W6-01; IIS-W7-03 |
| Tenant isolation attempt | IIS-W6-01; IIS-W8-04, IIS-W8-05 |

### A.12 Enterprise safety concerns (12)

| Concern | Tasks |
|---|---|
| Tenant and principal isolation | IIS-W2-03, IIS-W8-04, IIS-W8-05; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Authorization and HITL | IIS-W2-03, IIS-W6-08, IIS-W8-05; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| External effects | IIS-W6-02, IIS-W8-03; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Persistence and restore | IIS-W2-05, IIS-W8-03; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Concurrency and scale | IIS-W4-07, IIS-W8-01; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Observability and diagnostics | IIS-W2-04, IIS-W9-07; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Model and provider neutrality | IIS-W5-06, IIS-W8-05; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Untrusted input and generated code | IIS-W5-03, IIS-W7-03, IIS-W8-05; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Context and secrets | IIS-W5-04, IIS-W5-05, IIS-W8-05; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Resource limits | IIS-W2-03, IIS-W5-07, IIS-W8-02; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Compatibility and evolution | IIS-W1-04, IIS-W8-08; negative suites in IIS-W8-05, certified in IIS-W9-06 |
| Production boundary | IIS-W8-07, IIS-W9-08, IIS-W9-12; negative suites in IIS-W8-05, certified in IIS-W9-06 |

### A.13 Additional source requirements X-01..X-27 (27)

| ID | Requirement | Tasks |
|---|---|---|
| X-01 | Consumption contract fields (II-OPR-01) | IIS-W1-02, IIS-W2-01..IIS-W2-03, IIS-W8-07 |
| X-02 | 17 failure classes with detection, owner, recovery, evidence, safe stop, forbidden behavior | IIS-W6-01 and A.11 |
| X-03 | Enterprise safety concerns | A.12; IIS-W8-05 |
| X-04 | Measurement protocol, 8 rules | IIS-W1-05..IIS-W1-07, IIS-W9-01..IIS-W9-04 |
| X-05 | KPI definitions and proposed targets (not approved) | IIS-W1-07, IIS-W9-01, IIS-W9-04 |
| X-06 | Minimum qualification coverage and classes | IIS-W1-07; every stage exit; IIS-W9-01..IIS-W9-06 |
| X-07 | Population custody and contamination | IIS-W1-05, IIS-W9-01 |
| X-08 | Evidence and closure rules | B-6 for every task; IIS-W9-07 |
| X-09 | Consumer responsibilities and no private harness | IIS-W8-06, IIS-W8-07 |
| X-10 | Documentation integration and link audit | IIS-W0-05 |
| X-11 | Wave minimum Foundation prerequisites | IIS-W0-07, IIS-W8-08 |
| X-12 | Finite Foundation acceptance binding | IIS-W0-06, IIS-W0-07 |
| X-13 | Roadmap registration, SFX/SEF overlays, II-FIND-11, II-FIND-12 | IIS-W0-06 |
| X-14 | Preserved cross-program predicates (ARCH-FREEZE, SCENARIO-GATE, HO-2, CON-N-01, OD-SEF-02 Option 3, OD-SEF-R2, SEF and SFX gates) | IIS-W0-06, IIS-W8-07 |
| X-15 | W0 documentary qualification; a proposal cannot close W0-05 or W0-06 | IIS-W0-05, IIS-W0-06 |
| X-16 | W1 independent baseline contract | IIS-W1-01..IIS-W1-07 |
| X-17 | W9-08 / II-AC-14 closure order | IIS-W9-08..IIS-W9-13 |
| X-18 | ENV-QUALIFIED before W2+ results are accepted or published (1.8b) | IIS-W1-08 |
| X-19 | Operator gate authority; FOUNDATION-ACCEPTED record | IIS-W0-07, IIS-W0-08, IIS-W1-09, IIS-W4-08, IIS-W7-08, IIS-W8-09 |
| X-20 | Required infrastructure within the environment freeze | IIS-W1-07, IIS-W7-07 |
| X-21 | II-W1-01 only a candidate before the gate; acceptance after it | IIS-W1-01 |
| X-22 | Accepted W0-A limitations F-W0A-43..48 and deferred runtime duties (including II-INV-05 message extension, ownership rows 9 and 23) | IIS-W0-01..IIS-W0-04 (carry), IIS-W1-04, IIS-W4-04 |
| X-23 | W0-05 remainder: EVOL-X A8, TEN-IDENTITY, TEN-FINAL, ENT-A-PRD-01, baseline acceptance, independent qualification, digest status | IIS-W0-05 |
| X-24 | EQO C01-C25 applicability classes (accepted R6) | IIS-W0-06 |
| X-25 | W1 outputs added by approved plans: reachability classes; unmet-goal obstacle yields replan or explicit refusal; real-host goal-to-verdict probe without mock-only proof; single verdict and recovery-proposal owner; oracle taxonomy, contamination fingerprints, sealed storage outside the repository; unavailable metrics reported as unavailable; disposition of all 69 packages | IIS-W1-03, IIS-W1-05..IIS-W1-07 |
| X-26 | II-AUD-01..07 as-built findings to reconcile | IIS-W1-02 |
| X-27 | PROD-Q, Path B and live provider qualification limits | B-10; IIS-W8-07, IIS-W9-12 |

### A.14 Open items U-01..U-11 (11)

| Item | Meaning | Resolved by |
|---|---|---|
| U-01 | Possible circular block between II-W0-06, FOUNDATION-ACCEPTED and GATE-II-ENTRY | IIS-W0-06, IIS-W0-07 (S1 / adoption / S2 / S3 kept separate) |
| U-02 | Recorded state of II-W0-06 ambiguous | IIS-W0-06 |
| U-03 | II-W0-05 plan digest and state | IIS-W0-05 |
| U-04 | Authority state of II-W1-01 before GATE-II-ENTRY | IIS-W1-01 |
| U-05 | Independent custody of sealed populations | IIS-W1-05 |
| U-06 | DEC-13 and defaults DEC-04, 05, 06, 15, 18 | IIS-W1-07 |
| U-07 | KPI thresholds locked | IIS-W1-07 |
| U-08 | Distributed infrastructure within the environment freeze (DEC-07) | IIS-W7-07 |
| U-09 | ENT-A-PRD-01 CI dependency gap | outside this program (1.5); consumed by IIS-W0-05 |
| U-10 | Location of the FOUNDATION-ACCEPTED record | IIS-W0-07 |
| U-11 | Architecture header navigation and status | excluded (1.5): no result or gate |

### A.15 Product capability areas of the order

| Capability | Tasks |
|---|---|
| Goal understanding | IIS-W2-01, IIS-W2-02, IIS-W2-04 |
| Planning and replanning | IIS-W3-01..IIS-W3-04, IIS-W6-04 |
| Reasoning and non-progress | IIS-W3-05, IIS-W3-06 |
| Competence and agent selection | IIS-W4-01, IIS-W4-06 |
| Collaboration and delegation | IIS-W4-02..IIS-W4-05, IIS-W4-07 |
| Authorized tool use | IIS-W2-03, IIS-W5-01..IIS-W5-03 |
| Context | IIS-W5-04, IIS-W5-05 |
| Recovery | IIS-W2-05, IIS-W6-01..IIS-W6-05, IIS-W8-03 |
| Completeness verification | IIS-W6-06, IIS-W6-07, IIS-W6-08 |
| Controlled adaptation and experience | IIS-W7-01..IIS-W7-06 |
| Budget and resources | IIS-W2-03, IIS-W5-06, IIS-W5-07, IIS-W8-01, IIS-W8-02 |
| Integration with real consumers | IIS-W2-06, IIS-W8-06, IIS-W8-07, IIS-W9-08, IIS-W9-12 |
| Benchmark: verified results, quality, cost, time, generalization, human interventions | IIS-W1-05, IIS-W1-06, IIS-W9-01..IIS-W9-04 |

### A.16 Decisions

| Decision | Meaning | Tasks |
|---|---|---|
| DEC-01 | Operator sole opener of GATE-II-* | IIS-W0-08, IIS-W1-09, IIS-W4-08, IIS-W7-08, IIS-W8-09 |
| DEC-03 | ENV-QUALIFIED before W2+ results are accepted or published (sequencing amended by this revision, 1.8a) | IIS-W1-08 |
| DEC-07 | Distributed infrastructure and environment freeze | IIS-W7-07 |
| DEC-12 | FOUNDATION-ACCEPTED record | IIS-W0-07 |
| DEC-13, DEC-04, 05, 06, 15, 18 | Refinement authority and defaults | IIS-W1-07 |
| DEC-02, DEC-21 | Binding Operator decisions recorded in the source reconciliation | B-1..B-12; respected by every task |
| OD-INTELLIGENCE-01, OD-II-W0-A-*, OD-II-W0-C-SCOPED-ADOPTION-01 | Program and W0 decisions | IIS-W0-01..IIS-W0-06 |
| R4–R11 acceptances, T-IGX-140-A..G plan approvals | Accepted source revisions and W1 plans | IIS-W1-01..IIS-W1-07 |

---

## Appendix B – Historical package → SDD task

| Package | Title | Result | SDD task |
|---|---|---|---|
| II-W0-01 | Three-layer strategic architecture | IX-R01 | IIS-W0-01 |
| II-W0-02 | Intelligence capability contract | IX-R01 | IIS-W0-02 |
| II-W0-03 | Twelve architectural invariants | IX-R01 | IIS-W0-03 |
| II-W0-04 | Ownership model | IX-R01 | IIS-W0-04 |
| II-W0-05 | Main architecture documentation | IX-R01 | IIS-W0-05 |
| II-W0-06 | Roadmap dependency amendments | IX-R02 | IIS-W0-06 |
| II-W1-01 | Mechanism and contract inventory | IX-R03 | IIS-W1-01 |
| II-W1-02 | Documentation/code reconciliation | IX-R03 | IIS-W1-02 |
| II-W1-03 | Runtime connectivity audit | IX-R03 | IIS-W1-03 |
| II-W1-04 | Duplicate responsibility audit | IX-R03 | IIS-W1-04 |
| II-W1-05 | Reference workload suite | IX-R03 | IIS-W1-05 |
| II-W1-06 | Measure existing harness | IX-R03 | IIS-W1-06 |
| II-W1-07 | Classify gaps and execution packages | IX-R03 | IIS-W1-07 |
| II-W2-01 | Goal and success criteria contract | IX-R04 | IIS-W2-01 |
| II-W2-02 | Goal-to-Execution binding | IX-R04 | IIS-W2-02 |
| II-W2-03 | Goal authorization and budget | IX-R04 | IIS-W2-03 |
| II-W2-04 | Progress and completion projection | IX-R04 | IIS-W2-04 |
| II-W2-05 | Durable checkpoint | IX-R04 | IIS-W2-05 |
| II-W2-06 | First reference E2E scenario | IX-R04 | IIS-W2-06 |
| II-W3-01 | Improve Nexus plan generation | IX-R05 | IIS-W3-01 |
| II-W3-02 | Iterative plan validation and repair | IX-R05 | IIS-W3-02 |
| II-W3-03 | Dynamic decomposition | IX-R05 | IIS-W3-03 |
| II-W3-04 | Dependency and ordering revision | IX-R05 | IIS-W3-04 |
| II-W3-05 | Three-plane cognition integration | IX-R05 | IIS-W3-05 |
| II-W3-06 | Non-progress detection | IX-R05 | IIS-W3-06 |
| II-W4-01 | Capability-based agent selection | IX-R06 | IIS-W4-01 |
| II-W4-02 | Delegation and responsibility hierarchy | IX-R06 | IIS-W4-02 |
| II-W4-03 | SharedTaskContext and artifact cooperation | IX-R06 | IIS-W4-03 |
| II-W4-04 | Typed questions, answers and handoffs | IX-R06 | IIS-W4-04 |
| II-W4-05 | Conflict and disagreement resolution | IX-R06 | IIS-W4-05 |
| II-W4-06 | Dynamic team replacement | IX-R06 | IIS-W4-06 |
| II-W4-07 | Local blocker isolation and safe parallelism | IX-R06 | IIS-W4-07 |
| II-W5-01 | Tool selection quality | IX-R07 | IIS-W5-01 |
| II-W5-02 | Intelligent tool operation composition | IX-R07 | IIS-W5-02 |
| II-W5-03 | Result verification and alternatives | IX-R07 | IIS-W5-03 |
| II-W5-04 | Dynamic context distribution | IX-R07 | IIS-W5-04 |
| II-W5-05 | Evidence-preserving compaction | IX-R07 | IIS-W5-05 |
| II-W5-06 | Task-appropriate model routing | IX-R07 | IIS-W5-06 |
| II-W5-07 | Aggregate cost and execution budget | IX-R07 | IIS-W5-07 |
| II-W6-01 | Common obstacle classification | IX-R08 | IIS-W6-01 |
| II-W6-02 | Recovery strategy selection | IX-R08 | IIS-W6-02 |
| II-W6-03 | Local work correction | IX-R08 | IIS-W6-03 |
| II-W6-04 | Global strategy revision | IX-R08 | IIS-W6-04 |
| II-W6-05 | Independent branch continuation | IX-R08 | IIS-W6-05 |
| II-W6-06 | Goal completeness verification | IX-R08 | IIS-W6-06 |
| II-W6-07 | Independent outcome evaluation | IX-R08 | IIS-W6-07 |
| II-W6-08 | Controlled stop and escalation | IX-R08 | IIS-W6-08 |
| II-W7-01 | Feed verified outcomes into AHI | IX-R09 | IIS-W7-01 |
| II-W7-02 | Identify successful strategy patterns | IX-R09 | IIS-W7-02 |
| II-W7-03 | Experience reuse in future executions | IX-R09 | IIS-W7-03 |
| II-W7-04 | Model/tool optimization recommendations | IX-R09 | IIS-W7-04 |
| II-W7-05 | Durable governance of adaptation decisions | IX-R09 | IIS-W7-05 |
| II-W7-06 | Controlled experiments, promotion and rollback | IX-R09 | IIS-W7-06 |
| II-W8-01 | Resolve process-local parallelism limitations | IX-R10 | IIS-W8-01 |
| II-W8-02 | Distributed budget enforcement | IX-R10 | IIS-W8-02 |
| II-W8-03 | Recovery after process loss | IX-R10 | IIS-W8-03 |
| II-W8-04 | Tenant isolation in cooperation | IX-R10 | IIS-W8-04 |
| II-W8-05 | Adversarial and security qualification | IX-R10 | IIS-W8-05 |
| II-W8-06 | Autonomous Work integration | IX-R10 | IIS-W8-06 |
| II-W8-07 | SFX and SEF consumer contract | IX-R10 | IIS-W8-07 |
| II-W8-08 | ARCH-FREEZE impact and regression | IX-R10 | IIS-W8-08 |
| II-W9-01 | Final behavioral benchmark | IX-R11 | IIS-W9-01 |
| II-W9-02 | Comparison with W1 baseline | IX-R11 | IIS-W9-02 |
| II-W9-03 | Multi-domain qualification | IX-R11 | IIS-W9-03 |
| II-W9-04 | Cost and latency verification | IX-R11 | IIS-W9-04 |
| II-W9-05 | Independent architecture audit | IX-R11 | IIS-W9-05 |
| II-W9-06 | Enterprise delta certification | IX-R11 | IIS-W9-06 |
| II-W9-07 | Documentation and evidence publication | IX-R11 | IIS-W9-07 |
| II-W9-08 | Consumer gate opening | IX-R11 | IIS-W9-08 |

Milestone and decision IDs map as in A.7 and A.16.

