# Adaptive Harness Evolution — Canonical Product Roadmap

**Revision:** 2.0
**Status:** PRODUCT ROADMAP / REVISION 2.0 AWAITING INDEPENDENT ARCHITECT AUDIT
**Architecture:** [ADAPTIVE_HARNESS_EVOLUTION.md](../../../architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md) (revision 1.3)
**Current state:** [AHE_EXECUTION_REGISTER.md](AHE_EXECUTION_REGISTER.md)
**Requirement mapping:** [AHE_REQUIREMENTS_TRACEABILITY.md](AHE_REQUIREMENTS_TRACEABILITY.md)
**Past decisions, waivers, findings and procedure:** [AHE_HISTORICAL_RECORDS.md](AHE_HISTORICAL_RECORDS.md)

This is the single entry point to the Adaptive Harness Evolution (AHE) program. It states **what** must be delivered and proven. It authorizes no work and prescribes no way of executing work. Package and gate status is kept only in the execution register.

The independent documentation qualification AHE-W0-IQ-01 and Operator decision OD-AHE-01 cover roadmap revision **1.3**. They do not extend to revision 2.0.

---

## 1. Mission and target value

AHE delivers experimental improvement of harness configuration and evidence-driven reuse of experience inside the existing Adaptive Harness Intelligence (AHI) domain.

Target value: better **verified task success, quality, cost efficiency, need for human intervention and generalization**, without modifying foundation-model weights and without expanding execution authority.

AHE is a delivery and qualification program. It is not a new architectural layer, runtime or execution engine. **ADAS** (Agent Design Search, `intergrax/runtime/adaptive/agent_design_search/`) is the canonical owner of the adaptive search runtime.

Delivery order of preference for every capability: **REUSE, WIRING, EXTEND, NEW**.

## 2. Functional scope

### 2.1 Capability vectors (behaviors, not packages)

| Vector | Behavior | Main waves |
|---|---|---|
| Harness Design | Design alternative authorized harness configurations from task requirements, verified outcomes and scoped experience | W1, W2, W4 |
| Experimental | Execute isolated, bounded, comparable trials through canonical runtime mechanisms | W1, W2 |
| Composition | Combine independently evaluated configuration changes and verify interactions | W2 |
| Selection | Compare candidates using deterministic evidence, business criteria, cost, safety and advisory model assessment | W1, W3 |
| Experience | Retain verified strategy knowledge with provenance, applicability, limitations and outcome references | W4 |
| Continual Improvement | Reuse validated experience in later configuration design | W4 |
| Resource | Bound and optimize experiment count, tokens, execution time and cost | W1, W5 |
| Governed Evolution | Scoped authority, version identity, independent acceptance, recoverability, safe promotion | W6 (controls from W1) |

### 2.2 Canonical adaptive lifecycle

Baseline resolution → scoped experience retrieval → baseline execution → diagnosis → candidate proposal → candidate validation → experimental execution → evaluation → composition (when applicable) → composite re-evaluation (when applicable) → selection or abstention → experimental evidence archival → experience qualification → authorized experience publication → optional governed configuration promotion → verification and rollback.

### 2.3 Five separate states

Source: architecture §5.4 and §5.10 item 6 (traceability §2). None of these implies the next:

1. **Experimental evidence** — successful, failed and rejected experiments.
2. **Selected candidate** — a selection outcome, not a candidate status and not an activation.
3. **Qualified trusted experience** — required before experience may influence later proposals.
4. **Authorized promotion** — a governance decision bound to exact candidate, version and scope.
5. **Active production configuration**.

Rejected and failed candidates may yield qualified negative lessons and are never represented as successful strategies.

### 2.4 Configuration surfaces

Admitted target inventory: prompt and instruction references; existing skill selection and configuration; existing authorized tool selection and guidance; existing model and routing configuration; existing execution strategy configuration; existing bounded context and retrieval configuration; existing authorized agent composition.

The inventory is a target, not a blanket admission. Each wave admits only what its own scope states.

## 3. Exclusions

- Automatic experimental mutation of security policies and authorization boundaries, active production configuration, platform source code, executable plugin installation, credentials, tenant ownership and access boundaries.
- New executable skills, scripts, tools or plugins outside their existing engineering, security and admission lifecycle.
- Any second execution engine, evaluation engine, memory store, approval authority, budget authority or promotion mechanism; any competing AHE candidate, archive, evaluator or controller contract; any competing top-level runtime package.
- AHI-ADAS-60 (optional Tier-2 agents) and AHI-ADAS-80 (optional Tier-3 application) as mandatory scope.
- ARCH-FREEZE scope expansion or new freeze gates. AHE completion is neither a freeze gate nor a mandatory prerequisite for starting Scenario Factory.
- Changes to the Intelligence master plan or automatic closure of Intelligence packages.
- Production readiness or superiority claims from research, LAB results or the Harness² reference (research reference only).

## 4. Canonical requirement sources

| Source | Authoritative for |
|---|---|
| [AHE architecture](../../../architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md) §5.1–§5.31 | AHE behavior, invariants, W1 contract |
| [AHI architecture](../../../architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md) | AHI runtime, profile versioning, integrity obligations |
| [ADAS architecture](../../../architecture/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md) | ADAS contracts (§13 for contract identity and compatibility), hooks, events, safety |
| [ADAS plan](ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md) | AHI-ADAS obligations, their statuses and acceptance |
| [AHI plan](../ADAPTIVE_HARNESS_INTELLIGENCE.md) and [AHI ADAS hub](../ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md) | AHI phases and integrity obligations |
| [Policy hierarchy](../../../../../governance/POLICY-HIERARCHY.md) | What a roadmap may and may not define |
| Operator decisions (§14.1) | Their exact recorded scope |
| Approved W1 and W2 plans ([T-IGX-093-A](../../../../../governance/tickets/plans/PLAN_T-IGX-093-A.md), [T-IGX-105-A](../../../../../governance/tickets/plans/PLAN_T-IGX-105-A.md)) and the AHE-0004 and AHE-0005 correction specifications under `coordination/adaptive-harness-evolution/` | The product, compatibility and qualification contracts they already established. Itemized in the traceability document |

This roadmap does not restate those sources in full; an obligation not repeated here still applies. Known contradictions between sources are listed in the traceability document and are not resolved here.

## 5. Architectural invariants

AHE must not:

1. Expand permissions.
2. Bypass canonical execution.
3. Bypass mandatory governance.
4. Duplicate external business effects.
5. Access another tenant's private data or experience.
6. Treat selected candidates as automatically promoted.
7. Treat model judgments as authoritative correctness proof.
8. Treat missing mandatory evidence as PASS.
9. Modify active production configuration without canonical authorization.
10. Perform uncontrolled or unbounded recursion.
11. Self-approve or self-certify.
12. Introduce a competing truth owner.

And:

- Objective, task inputs and acceptance criteria stay unchanged across comparable trials.
- A candidate modifies only explicitly admitted configuration surfaces.
- Every execution uses canonical execution authority.
- Every proposed change has traceable, immutable lineage against an immutable baseline.
- A composed candidate is a new version and is evaluated again.
- Insufficient evidence leads to baseline retention or no accepted candidate.
- LAB experiments create no real business side effects.
- Production promotion stays disabled until the whole required approval, persistence, consistency, qualification and recovery chain has been accepted.
- Tenant isolation and authority constraints are enforced from the first executable wave.

## 6. Responsibility boundaries

| Owner | Owns | AHE relation |
|---|---|---|
| ADAS (within AHI) | Candidate contracts, archive, lineage, search, strategy | AHE delivers existing ADAS obligations, no competing implementation |
| AHI | Existing adaptive runtime, profile versioning, adaptation proposals and configuration lifecycle | Reused |
| Experimentation and Execution | Experimental task execution, execution authority, root execution composition | Consumed; AHE adds no engine |
| Execution and cost governance | Resource budgets and consumption accounting | Consumed; AHE adds no budget authority |
| Evaluation / Decision Verification | Canonical evaluation and result comparison | Consumed |
| Memory and Context Engineering | Trusted experience storage and retrieval | Consumed |
| Governance | Admission, approval, promotion authority, rollback (with AHI) | Consumed |
| Self-Healing | Recovery-specific strategy experience | Stays with Self-Healing |
| Capability owners | Skills, tools, capability definitions | Consumed |
| Intergrax Intelligence | Goal-level coordination, its consumer wiring and program acceptance | AHE supplies capability and evidence |
| Scenario Factory and scenario owners | Scenario business requirements and consumption | Consumes accepted public contracts; no private adaptive harness |

A dependency on another owner does not authorize AHE to take over or change that owner's work. Changes to protected or shared mechanisms need authorization from the relevant authority. Product admission and production promotion stay separately governed. HARNESS-W6 certification covers its own accepted baseline and does not certify ADAS or AHE.

## 7. Safety, isolation and integration contracts

### 7.1 Scope and baseline binding

- Accepted scope comes from authoritative admission context or a separately admitted LAB composition; a tenant or workspace string from a candidate is not authority.
- A baseline reference is validated for exact version, tenant, task class, artifact type, configuration digest and accepted scope. `ProfileVersionStore.get(version_id)` alone is not tenant-authorized retrieval proof. Foreign or inconsistent records are rejected before candidate execution.
- Every public archive retrieval requires explicit tenant and workspace scope; foreign retrieval is rejected without exposing contents.

### 7.2 Candidate contracts and archive

- Canonical ADAS names, fields and status values are retained (architecture §5.17, §5.21). Selection outcomes `SELECT_CANDIDATE`, `RETAIN_BASELINE`, `ABSTAIN` are not candidate statuses.
- Records are immutable; status changes append new records. Archiving a snapshot does not set status `ARCHIVED`.
- In-memory and SQLite archives behave equivalently; a conflicting duplicate identity fails; SQLite data survives close and reopen.
- Evidence digests use deterministic canonical serialization. A digest is neither authorization nor correctness proof.
- No fabricated scaffold artifacts, approval references, promotion references or production evidence.
- The archive is not a second profile-version, experiment, evaluation or memory store.

### 7.3 Execution, resources and evaluation

- The actual effective configuration is bound to the execution identity; a digest attached only to metadata is insufficient.
- Every search has finite limits on candidates, executions, tokens, monetary cost, wall-clock time and parallel work, with explicit cancellation and stop conditions and canonical per-execution enforcement. `RunBudget` is per-execution and is not proof of aggregate enforcement.
- Model calls used to propose, diagnose or evaluate count against the aggregate budget.
- No dispatch without resource admission and accounting. Unknown consumption is never zero; no further dispatch while earlier consumption is unreconciled.
- Evaluation reuses canonical evaluation runs, comparison and utility. A missing required metric or evidence cannot support acceptance. Utility never overrides safety, authority, correctness or evidence failures.
- Model-based judgments are advisory and cannot override deterministic failure, mandatory human review or safety gates.
- Exceptions, cancellation and accounting failures give explicit non-success outcomes.

### 7.4 Experience

Experience retains or references tenant and workspace scope, task class and domain, baseline and candidate versions, strategy and configuration changes, applicable conditions, outcome and evaluation references, failure modes and counterexamples, provenance, freshness, confidence and limitations, retention and deletion requirements. It never grants execution permission. Cross-tenant sharing is prohibited unless a separately governed, authorized and sanitized mechanism exists.

### 7.5 ADAS hooks and lifecycle events (runtime product requirements)

- The ADAS hook surface and `agent_design.*` event catalogue, with their required event fields, follow the ADAS architecture.
- Hooks may enrich or reject, add evaluation or ranking, stop a search or request human review. Hooks must not bypass gate, evaluation, archive or policy, mutate production agents, edit the runtime or write forbidden paths.
- A hook or stage failure yields a structured error, an event, an archive record, an operator-visible reason and a safe default of reject and archive (or stop).

### 7.6 Promotion integrity obligations (owned by AHI)

AHE reuses these and creates no parallel remediation:

| Obligation | Required outcome |
|---|---|
| AHI-PROMOTION-AUTHORITY-INTEGRITY | One scope-bound decision binds proposal, gates, approval, tenant and exact version; apply enforces passed gates and lineage; mutations check tenant, task class, artifact type and version; a required human decision fails closed |
| AHI-EVIDENCE-QUALIFICATION-INTEGRITY | Stage-aware evidence completeness; missing mandatory evidence never passes |
| AHI-ACTIVATION-CONSISTENCY-INTEGRITY | Recoverable transactional promotion and rollback with operation identity, expected and new version, idempotency, reconciliation, compare-and-set or fencing |

The default in-memory approval and procedural-memory persistence limitations block production durability and promotion claims. They do not forbid authorized isolated LAB research.

### 7.7 Qualification levels

LAB, STRICT and PRODUCT qualification are distinct. LAB evidence qualifies LAB scope only. An offline witness with zero provider calls does not qualify non-zero-cost provider admission. Configuration-only validation is not scaffold materialization and does not complete AHI-ADAS-20.

## 8. Program inventory

| Wave | Theme | Packages |
|---|---|---|
| W0 | Architecture and canonical baseline | 3 |
| W1 | Minimum Adaptive Loop | 5 |
| W2 | Propose–Probe–Compose | 5 |
| W3 | Evaluation and candidate selection | 4 |
| W4 | Experience and continual improvement | 5 |
| W5 | Adaptive resource optimization | 5 |
| W6 | Enterprise governed evolution | 6 |
| W7 | Behavioral qualification | 6 |
| W8 | Consumer and product adoption | 5 |
| **Total** | **9 waves** | **44** |

Package identifiers are stable. A package is a unit of product value and acceptance; how packages are grouped for delivery is not defined here.

## 9. Functional delivery packages

Each wave table keeps the deliverable and acceptance text of revision 1.3. "Binding detail" lists requirements from the canonical sources that apply to that wave. ADAS obligations are mapped item by item in the traceability document.

### W0 — Architecture and canonical baseline

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W0-01 | Architecture and roadmap | Both architect-defined documents published; independent review |
| AHE-W0-02 | Canonical ownership and baseline reconciliation | Exact-SHA reuse mapping and cross-program boundary acceptance |
| AHE-W0-03 | W1 implementation contract | Concrete authorized write set, dependencies, tests and acceptance criteria |

ADAS source: AHI-ADAS-00 documentation foundation.

### W1 — Minimum Adaptive Loop

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W1-01 | Existing ADAS candidate contracts and archive foundation | Candidate identity, lineage, scope and immutable configuration references |
| AHE-W1-02 | Baseline and candidate proposal | One bounded candidate produced against an immutable baseline |
| AHE-W1-03 | Experimentation and Execution integration | Baseline and candidate executed through canonical authority |
| AHE-W1-04 | Comparative evaluation and selection | Evidence-backed candidate or baseline selection |
| AHE-W1-05 | End-to-end adaptive loop qualification | Real executable LAB task with positive and negative cases |

Binding detail:

- Deterministic, configuration-only, sequential loop: validate objective and scope; resolve immutable baseline; admit aggregate resources; execute baseline; propose one candidate deterministically; static validation; execute candidate; compare; select, retain or abstain; archive evidence (architecture §5.19, §5.29).
- At most one candidate, one changed surface, two root executions, finite token and cost limits and deadline, no uncontrolled retries. Model, tools, tenant, objective, dataset, permissions and external-effect policy are identical in both arms.
- Excluded: model-driven proposals, source generation, multiple candidates, composition, trusted experience publication, production promotion, policy modification, real external effects.
- Static gate rejection list of architecture §5.24; rejected candidates are archived and never executed.
- Selection rules 1–8 of architecture §5.28.
- Contract acceptance for AHE-W1-01: typed validation, immutable configuration identity, scope binding, deterministic evidence digests, lineage, valid lifecycle transitions, duplicate identity handling, in-memory and SQLite semantic parity, cross-tenant and cross-workspace rejection, restart durability, no execution or promotion side effects on import.
- Witness of architecture §5.30 (`MergeStrategy` LAST_WINS against CONCAT) through the real composition path with its positive and ten negative cases. If the path does not expose the behavior, the gap is reported; the witness is not weakened or replaced.
- Evidence: execution SHA, effective baseline and candidate configurations, objective and dataset digests, canonical root execution identities, evaluation results, resource and isolation evidence, selected outcome, restart persistence, focused and adjacent regression results.
- Required adjacent regression families: existing adaptive runtime, ExperimentSession and experiment persistence, Evaluation, execution budget enforcement. Tests execute actual canonical LAB behavior rather than compare fabricated results.
- Mandatory CI, independent certification, formal acceptance and final integration remain required (OD-AHE-08).
- Preserved behavior (AHE-0004, AHE-0005): a failed or unknown accounting reconciliation ends the search as failed, never completed or cancelled, with abstention, preserved execution references, truthful dispatch count and measured accounting, no further admission and no synthetic debit. Cancellation after the baseline stays cancelled and keeps baseline evidence; an admission rejection (deadline, budget, ledger) is failed with its specific reason. Arm, proposal and bridge failures end failed with truthful references and accounting; a ledger failure keeps its cause in the terminal evidence as the exception type name only, without the message. No sealed evidence bundle is written on a failure or rejection path, and no selected or falsely successful snapshot remains.
- Compatibility and regression: canonical metric names and identity invariants across snapshots are preserved; existing tests are not weakened or deleted; the execution-budget regression set is not narrowed; importing the package makes no provider call and initializes no database.
- ADAS: AHI-ADAS-10.1–10.14 and the selected parts of 20, 30 and 40.

The deterministic W1 result qualifies the mechanism and composition only. It does not prove intelligent adaptation.

### W2 — Propose–Probe–Compose

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W2-01 | Invariant/domain refinement | Separate change scopes and leakage prevention |
| AHE-W2-02 | Multiple bounded candidates | Distinct validated configuration alternatives |
| AHE-W2-03 | Sequential and parallel search | Comparable isolated trials within aggregate budgets |
| AHE-W2-04 | Candidate composition | Conflict rejection and immutable composite lineage |
| AHE-W2-05 | Composite verification | Re-evaluation of combined configuration before selection |

**Operator decision** (OD-AHE-W2 option A, staged, with D-2, D-3 and D-4, recorded under OP-4). The numbers are **product runtime limits** of one search, not limits on development work:

- Configuration-only, LAB.
- Scaffold materialization deferred.
- Deterministic rule-based proposals only; no model calls.
- At most three candidates (two single-change and one composite); at most four root executions including the baseline; one iteration; parallel width two.
- Finite token budget, cost budget and deadline.

**Admitted surfaces** (D-1′). The Operator's D-1 named a governed prompt or instruction reference field. That field did not exist, so the coordinating session adopted D-1′ under the Operator standing instruction OP-5: `merge_strategy` and `max_parallel_nodes`. A `max_parallel_nodes` value is a strict integer from {1, 2, 4}, never unset and different from the prior value. It is unrelated to the trial parallel width.

Origin record (AHS-W0-01 audit F-3, [decision record](../../qualification/ahe_w0/AHS_W0_01_DECISION_RECORD.md)): D-1′ is an adopted planning default whose recorded origin is the coordinating-session choice under OP-5. The Operator's acceptance of revision 2.0 on 2026-12-13 covers it as stated in this section; no separate Operator ratification of D-1′ is recorded. Ratifying or replacing D-1′ in a recorded Operator decision is recommended, not made here.

**Approved W2 plan** (T-IGX-105-A):

- Scope classification (invariant or domain) is assigned by an ADAS-owned admitted-surface table, never by the proposing strategy. A domain delta requires a declared tenant, workspace and task-class binding and is rejected outside it; excluded surfaces are rejected with a structured rule identity.
- Each configuration delta is shown to reach the effective trial configuration before it is used as trial evidence.
- Duplicate and baseline-equivalent configurations are not proposed; over-cap proposals are rejected; every candidate is gated and every rejection archived.
- Every trial arm has its own reservation and reconciliation inside the aggregate budget, which parallel reservations never exceed. One arm with unknown accounting blocks new admission; the W1 accounting integrity holds for any number of arms.
- Arms are comparable (same task input, dataset, model settings and per-arm envelope; fail closed) and isolated (distinct root identities, no shared state). Sequential and parallel execution yield equivalent evidence.
- Cancellation or deadline stops dispatch and keeps the references already dispatched. Repeated gate failure stops the search. The no-improvement stop is deterministic; value-based stopping belongs to W5.
- Composition rejects same-field conflicts, unevaluated or unsupported parents and parents from another tenant, objective or baseline. A composite has a new identity and an order-independent digest; multi-parent lineage is scope-bound, immutable, acyclic and survives restart.
- A composite passes its own static validation and evaluation before selection and inherits no parent verdict. Ranking keeps rejected candidates and may abstain; a regressing or budget-exhausted composite is not selected.
- W1 profile behavior, serialized records, bundle digests and stored SQLite rows stay readable and identical; W1 models gain no fields and composite persistence is additive.
- W2 adds no execution engine, budget authority or promotion authority. Isolation and trust negatives apply to every part of W2.
- Qualification: a positive propose–probe–compose–select–restart witness, a tenant-isolation verdict on multi-parent lineage, CI that collects the ADAS tests (or a recorded acceptance of replay evidence), the execution-budget regression set without narrowing, regression CI and enterprise audit, and independent certification of the W2 exit.

ADAS: AHI-ADAS-20 and 40 extensions.

For W3–W8 the binding detail comes from the canonical sources and the wave mapping. No numeric thresholds are set here.

### W3 — Evaluation and candidate selection

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W3-01 | Multi-criteria evaluation | Deterministic, safety, business, quality and cost criteria |
| AHE-W3-02 | Blinded comparison | Candidate identity mapping and origin-blind assessment |
| AHE-W3-03 | Open-ended task assessment | Rubric-based advisory evaluation with independent evidence |
| AHE-W3-04 | Selection robustness | Order-bias, insufficient-evidence and fallback tests |

Binding detail: selection also considers output completeness, latency, human intervention, evidence quality and uncertainty; anonymization hides origin and arm while keeping content needed to evaluate; baseline fallback and no-acceptable-candidate are both supported. ADAS: AHI-ADAS-30 extensions.

### W4 — Experience and continual improvement

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W4-01 | Experience identity and evidence references | Scoped provenance, lineage and outcome binding |
| AHE-W4-02 | Existing persistence integration | Restart-safe retention and retrieval in the qualified scope |
| AHE-W4-03 | Experience applicability and ranking | Relevant retrieval with freshness and scope controls |
| AHE-W4-04 | Continual proposal improvement | Prior verified experience influences new proposals |
| AHE-W4-05 | Knowledge quality controls | Poisoning, stale knowledge, counterexamples and deletion tests |

Binding detail: §7.4; Memory owns knowledge, ADAS keeps candidate lineage and references; only qualified experience influences proposals. ADAS: AHI-ADAS-10, 30, 40, 50 and 90 extensions.

### W5 — Adaptive resource optimization

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W5-01 | Experiment budget integration | Hard aggregate execution, token, cost and time limits |
| AHE-W5-02 | Bounded adaptive experimentation | Additional experiments justified by expected value |
| AHE-W5-03 | Early stopping | Deterministic termination at defined limits |
| AHE-W5-04 | Model and tool optimization | Evidence-backed recommendations within admitted capabilities |
| AHE-W5-05 | Economic evaluation | Cost per verified successful task measured |

Binding detail: early stopping covers exhausted budget, insufficient expected improvement, invalid candidates, safety failures and reached objective; recommendations to expand stay inside an authorized aggregate budget; dynamic allocation is an AHE extension, not a Harness² mechanism. ADAS: AHI-ADAS-30 and 40 resource extensions.

### W6 — Enterprise governed evolution

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W6-01 | Promotion authority integration | Exact candidate, version, scope and approval binding |
| AHE-W6-02 | Mandatory evidence completeness | Missing mandatory evidence fails closed |
| AHE-W6-03 | Shadow/canary integration | Qualified controlled evaluation without duplicate effects |
| AHE-W6-04 | Activation consistency | Existing CAS, fencing, idempotency and recovery semantics |
| AHE-W6-05 | Rollback and restart qualification | Recovery preserves authority and configuration lineage |
| AHE-W6-06 | Enterprise isolation and trust qualification | Tenant, permission, poisoning and adversarial negative tests |

Binding detail: §7.6; ADAS architecture promotion, approval, verification-window and rollback requirements. W6 is not permission to postpone security: relevant controls are mandatory throughout W1–W5. ADAS: AHI-ADAS-50, 70 and 90. Completion of AHI-ADAS-90 is required to claim enterprise production readiness.

### W7 — Behavioral qualification

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W7-01 | Frozen benchmark protocol | Tasks, datasets, model settings, budgets and criteria pinned |
| AHE-W7-02 | Baseline and budget-matched control | Comparable baseline and repeated-baseline evidence |
| AHE-W7-03 | Adaptive benchmark | Measured adaptive task performance |
| AHE-W7-04 | Adaptive plus experience benchmark | Measured incremental experience benefit |
| AHE-W7-05 | Independent holdout and safety validation | No evaluation contamination; negative safety evidence |
| AHE-W7-06 | Business value and qualification dossier | Full quality, cost, latency, success and intervention analysis |

The initial **proposal** is a pilot of 60 tasks across six task classes. It is not an approved benchmark. Final sample size and numeric acceptance thresholds need an architect-approved frozen protocol before execution. ADAS: cross-phase behavioral qualification.

### W8 — Consumer and product adoption

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W8-01 | Consumer contract qualification | Stable contracts within canonical ownership |
| AHE-W8-02 | Intelligence integration | Authorized consumer wiring and traceable W7 evidence mapping |
| AHE-W8-03 | Scenario Factory integration | Authorized scenario design consumption without duplicate harness |
| AHE-W8-04 | Reference business scenario | End-to-end measured adaptive benefit |
| AHE-W8-05 | Final independent audit | Exact-SHA evidence-backed final acceptance |

Binding detail: Intelligence evidence mapping II-W7-01–II-W7-06 (architecture §5.13). Scenario Factory may use AHE for scenario design, comparison and configuration optimization before repetitive execution.

## 10. Product dependencies

| Dependent | Needs |
|---|---|
| W1 | W0; admitted existing execution path; canonical budget and evaluation mechanisms |
| W2, first stage (contracts and static gate) | Accepted W1 resource and evidence handling correction recorded as AHE-0004 |
| W2, later stages (multiple-candidate search, composition) | Preceding stage accepted **and** formal W1 acceptance |
| W3 | Comparable trials and evidence from W1 and W2 |
| W4 | Qualified evidence (W1–W3); Memory-owned trusted persistence and retrieval |
| W5 | Aggregate accounting from canonical execution and cost owners; trials from W2 |
| W6 | The three AHI integrity obligations (§7.6); governance approval and promotion authority; durable approval and persistence |
| W7 | A real root execution composition owned by Execution; capabilities under test accepted; approved frozen protocol |
| W8 | W7 evidence; consumer owners' own wiring through accepted public contracts |

A dependency states what the product needs. It authorizes nothing and starts nothing.

These needs are conditions for accepting the dependent wave and, for W7, for measuring it; they are not an order of implementation. Implementation may precede the acceptance of a needed wave, and the acceptances of §12 and §13 may be given as separate verdicts of one independent qualification at one SHA. The recorded AHE-0004 acceptance stays the entry condition of the first W2 stage. For execution order only, this replaces the condition of OD-AHE-W2 (§14.1) that later W2 stages wait for formal W1 acceptance; the acceptance requirements, independence and reserved decisions are unchanged. The [delivery specification](../../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md) defines the order.

## 11. Test, qualification and evidence requirements

Every package provides:

- Functional implementation evidence and evidence of existing-owner reuse.
- Exact changed-file inventory and commit SHA.
- Positive and relevant negative tests and adjacent regression results (W1 families in §9).
- Tenant isolation verdict.
- Governance compliance evidence.
- Exact-SHA binding of implementation and qualification evidence.
- Independent acceptance status.

For every touched ADAS obligation the status is one of `NOT_STARTED`, `IMPLEMENTED_PENDING_QUALIFICATION`, `QUALIFIED_SCOPED`, `PARTIALLY_SATISFIED`, `DEFERRED_WITH_REASON`, `ACCEPTED`. An obligation becomes `ACCEPTED` only after its complete canonical and independent acceptance requirements are met. Publishing an AHE package closes no ADAS obligation.

Merged code, a local test result or an implementer's PASS is not acceptance. No roadmap row or gate is accepted solely by the implementer.

## 12. Wave acceptance criteria

A wave is closed only when every package in it has the evidence of §11, is independently accepted, and the exit criterion holds.

| Wave | Exit criterion |
|---|---|
| W0 | Architecture and roadmap accepted in their stated scope; cross-program boundaries accepted |
| W1 | A complete executable baseline–propose–probe–select loop without production effects, with independently accepted behavioral evidence and independent certification; includes formal acceptance of AHE-W1-01 |
| W2 | Independently verified Propose–Probe–Compose behavior, with a positive witness covering propose, probe, compose, select and restart, and independent certification of the W2 exit |
| W3 | Selection cannot override mandatory failures and supports explicit abstention |
| W4 | Measurable and safe experience reuse across distinct tasks |
| W5 | Bounded resource-aware adaptation with no independent budget authority |
| W6 | Independent acceptance of the qualified enterprise adaptation scope |
| W7 | Evidence-backed assessment of actual harness improvement, including negative findings and limitations |
| W8 | Qualified consumer adoption within existing production admission boundaries |

## 13. Program gates

AHE-G0–G7 are AHE milestone names. They do not substitute for DevOS G0–G6, IIAC, FRZ or existing admission controls. Current gate status is in the execution register.

| Gate | Meaning | Waves |
|---|---|---|
| AHE-G0 | Architecture and roadmap acceptance, Operator settlement, independent documentation qualification, historical publication waiver | W0 |
| AHE-G1 | Exact W1 implementation contract and scope authorization; its evidence closes only at formal W1 acceptance | W1 entry |
| AHE-G2 | Executable bounded LAB adaptive loop | W1 |
| AHE-G3 | Propose–Probe–Compose and selection qualification | W2, W3 |
| AHE-G4 | Trusted experience and resource optimization qualification | W4, W5 |
| AHE-G5 | Enterprise governed evolution qualification | W6 |
| AHE-G6 | Independent behavioral qualification | W7 |
| AHE-G7 | Consumer adoption and final independent acceptance | W8 |

## 14. Operator decisions

### 14.1 Recorded decisions with product effect

Records and sources: [historical records](AHE_HISTORICAL_RECORDS.md). Nothing here extends any decision.

| Decision | Product effect |
|---|---|
| OD-AHE-01 | AHE architecture and roadmap revision 1.3 approved; ADAS stays canonical runtime owner; no product, production or certification authority |
| OD-AHE-02 | Boundaries for AHI/ADAS, Intergrax Intelligence, Scenario Factory, ARCH-FREEZE, Execution, Evaluation, Memory and Governance; the other rows of §6 come from the AHE architecture |
| OD-AHE-03 | W1-B01 (AHE-W1-01) implementation scope; no production promotion |
| OD-AHE-05 | Variant A for W1 integration; recorded with the EBH-5 owner acceptance classifying the W1 LAB SQLite archive INTERNAL |
| OD-AHE-08 | AHE-W1-02–05 implementation and LAB qualification; formal AHE-W1-01 acceptance still mandatory before W1 closure; production activation, promotion and trusted memory publication prohibited; mandatory CI, independent certification, formal acceptance and final integration required |
| OD-AHE-W2 (option A) with D-1, D-2, D-3, D-4 (OP-4); D-1′ adopted under OP-5 | W2 limits of §9. OP-4 authorized W2 plan and ticket preparation only; the first stage executes after AHE-0004 acceptance, later stages additionally after formal W1 acceptance. Excludes production activation, promotion, trusted memory publication, external effects, W3 and later, settlement of F-AHE-08 and of commit `96079e545`, and G6/IIAC |

OD-AHE-04, OD-AHE-07, OD-AHE-W1-CLOSURE-01 and OD-AHE-W1-DELIVERY-RECOVERY-01 concern exceptions, coverage or publication and add no product requirement. OP-5 is a planning instruction. Apart from D-1′ above, the defaults adopted under it grant no authority and are not requirements of this roadmap. D-1′ has the origin and coverage recorded in §9 (W2, Admitted surfaces); it is not an Operator ratification of D-1′ (AHS-W0-01 audit F-3, [decision record](../../qualification/ahe_w0/AHS_W0_01_DECISION_RECORD.md)).

### 14.2 Decisions reserved to the Operator or the named owner

| Decision | Reserved to |
|---|---|
| Independent certification required for the W1 and W2 exits; G6/IIAC verdict where claimed | Certification authority; never the implementer |
| Settlement of F-AHE-05, F-AHE-08 and historical noncompliance cases | Authorized authority (Operator) |
| Disposition of W1 gate coverage and CI residuals that need an owner | Operator and the owner concerned |
| Execution of each wave beyond what is already decided | Operator |
| Memory persistence and trusted publication for W4 | Memory owner and Operator |
| Disposition of the AHI integrity obligations; any production activation (currently prohibited) | AHI and Governance owners, Operator |
| W7 frozen benchmark protocol, sample size and numeric thresholds | Architect approval |
| Consumer wiring and acceptance | Consumer program owners |
| Root execution composition required for W7 | Execution owner |
| Un-deferring scaffold materialization (AHI-ADAS-20) | Operator and ADAS owner |

## 15. Program closure criteria

AHE is closed only when all of the following hold. Each restates a requirement above.

1. All 44 packages have the evidence of §11 and independent acceptance.
2. All nine wave exit criteria of §12 hold, including the certification they name.
3. AHE-G0–G7 are accepted by their authorities.
4. The final independent audit (AHE-W8-05) accepts exact-SHA evidence.
5. No production or superiority claim exceeds the qualified scope; historical FAIL records stay FAIL.

A closure decision is expected to be accompanied by the then-current position of the open historical findings, the ADAS obligations not yet `ACCEPTED` and the AHI integrity obligations. This statement is information for the deciding authority and settles none of them. Claiming production enterprise readiness additionally requires AHI-ADAS-90 (ADAS plan closeout criteria).
