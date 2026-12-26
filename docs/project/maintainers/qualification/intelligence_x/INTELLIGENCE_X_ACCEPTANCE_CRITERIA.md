<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# INTELLIGENCE-X — acceptance criteria and evidence

Companion of the [canonical roadmap](INTELLIGENCE_X_ROADMAP.md). It states what must be shown to accept each result, each gate and the program. It records no progress and grants no authority.

## 1. Evidence levels

Each level is a separate claim. A lower level never implies a higher one.

| Level | Claim | Not sufficient for it |
|---|---|---|
| E1 Code presence | A mechanism exists at an exact SHA | A document, a class name, a test name |
| E2 Static reachability | The mechanism is wired to a legal entry point | Presence alone |
| E3 Tested behavior | Positive and negative oracles ran with recorded command, exit result and raw output | Reachability; a test that was not run |
| E4 Independent technical verification | A reviewer who did not implement it checked the evidence at the same SHA | Self-review |
| E5 Formal qualification | The competent qualification authority recorded a scoped verdict | A review comment; a green CI run |
| E6 Formal package acceptance | The authority for the package or result recorded acceptance | A published candidate, an approved plan |
| E7 Program closure | II-AC-01..14 accepted in the order of section 8 | Closure of any subset |

An approved plan authorizes or defines work. It is not evidence that the work was done. A published candidate is not an accepted result.

## 2. Common closure rules

These apply to every package and result below (AR section 12.2; MP section 9):

- Reuse first. No effect outside canonical admission. Preserve owner boundaries, tenant isolation, resource limits and evidence.
- Every acceptance maps to requirement IDs, owners, baseline and candidate SHA, exact test commands, execution results, exit codes, artifacts or receipts, verification verdict, publication SHA and remaining limitations.
- Implemented, tested, qualified, integrated, published and formally closed are distinct states. Absent evidence is recorded as not verified.
- The certifier is independent of the implementer. Tests are not weakened and self-review is not certification.
- Close against a finite approved consumer-readiness contract. Exclusions are explicit, evidence-backed and authorized, and never hide a mandatory failure.
- Missing authority or an unresolved architecture conflict stops the affected work only.
- Changes to frozen contracts, schemas, provider composition or lifecycle need EVOL-X impact classification and the affected requalifications. Foundation regressions are resolved through EVOL-X and ENT-AUDIT-X before consumer certification.
- Path B architecture qualification is not live provider or environment admission. That stays with PROD-Q and production admission.
- Each package acceptance is reviewed at the exact reviewed source or candidate identity, with the actual procedure, result and limitations.

## 3. Documentation qualification (IX-R01, IX-R02)

Before W0 execution, bind its authorized document scope, baseline blobs, actual review steps and publication authority. Review architecture against frozen boundaries; reconcile all original package IDs, owners and acceptance obligations; check link/anchor resolution, DAG including procedural milestones, dependency adoption and traceability. Document candidate digest, actual review result, finding dispositions, independent reviewer and authorized publication. W0 does not use a runtime benchmark or wait for W1. A proposal alone cannot close W0-05 or W0-06.

## 4. Measurement and benchmark contract

### 4.1 Baseline (IX-R03)

At authorized W1 entry, record exact accepted Foundation baseline, allowed environment, admitted fixtures and safe read/execution scope. II-W1-01..04 use source inventory and real reachability/owner evidence; II-W1-05 produces oracle and repeatability rules before II-W1-06 executes trials; II-W1-06 records all trials, including failures and unavailable paths. II-W1-07 consolidates and locks the target protocol and refines W2–W9 before judged implementation. It does not retroactively determine the acceptance of its own prerequisites. Any threshold refinement before lock must retain original obligations and document rationale and authority; later changes require explicit reapproval and affected requalification.

### 4.2 Population custody and contamination

W1-05 seals four distinct, versioned populations (development, tuning, wave qualification, final W9 held-out). Bind fixture identity/digest and semantic-equivalence checks, dataset and oracle versions, scope, sample size, split provenance, access/reveal authority and custody logs. Wave hold-out and final hold-out are not interchangeable. W2–W8 use only permitted development/tuning/wave populations; no final tasks, answers, oracle details or task-level outcomes enter implementer context, experience, adaptation, evaluator training or profile/strategy selection. Independent evaluation custody may run a blind W1 baseline on the final population for matched comparison; implementation receives only predeclared safe aggregates, no task-level feedback, no per-task tuning. W1-07 locks rules and manifests before judged implementation. W9-01 verifies integrity, disjointness including material variants, access history and negative contamination injection before opening final trials; W9-02 compares matched blind baseline or explicitly records unmatched comparison limitations. Leak or overlap invalidates affected final evidence: preserve failure, stop claim, require authorized independently re-sealed disjoint set and rerun matched qualification, not selective retuning. No result-based threshold changes. This is a future qualification contract, not evidence that workloads already exist.

### 4.3 Measurement protocol (AR section 11.2)

1. Define objective and acceptance oracle for every task. Record expected failure/recovery classification before the trial. Include irrecoverable, unauthorized and ambiguous cases so the system is rewarded for safe stopping when appropriate.
2. Separate four populations: development, tuning, wave qualification (including wave-specific held-out tasks), and final sealed W9 held-out qualification. The final population, answers, oracles and task-level outputs are isolated from W2–W8 implementation, tuning, strategy selection, experience, evaluator training and model/profile choice. W1 binds versioned manifests, custody, access/reveal authority, overlap checks (including materially equivalent tasks), contamination negatives and failure disposition in this section. A matched W1 final-population baseline, if required, is run blind under independent custody; only predeclared safe aggregate evidence is released before W9. No post-failure threshold or population retuning without authorized requalification.
3. Capture the W1 baseline with the exact implementation SHA, model versions/profiles, tools, datasets, seeds where supported, authority envelope, concurrency, budgets and environment. Save reproducible commands, raw outputs and per-run receipts.
4. Use matched conditions for baseline-versus-target comparison. For external harness comparisons, match task, accessible tools, model profile where possible, permission and budget; report differences and inability to isolate the harness effect. Do not claim parity with Claude Code, Antigravity or another product without controlled evidence.
5. Measure multiple independent trials for non-deterministic workloads; report sample counts, observed proportions and uncertainty intervals. Determine sample sizes and acceptance rules in W1 before target trials. Do not claim statistical confidence from one successful demonstration.
6. Track actual verified success, not tool-call count, generated code volume, task labels or evaluator fluency. Count failed attempts, repeated planning, human interventions, total cost and wall-clock elapsed time. Report the conditions under which safe abstention or escalation is correct.
7. Use deterministic oracles where available, blind independent evaluation for judgment tasks, and evidence adjudication for disagreements. Separate benchmark verification from formal enterprise certification.
8. Re-run affected workloads after each wave. Lock final thresholds before W9 and never adjust them to hide failed outcomes. Report per-family and aggregate results so easy workloads cannot conceal weak critical capabilities.

### 4.4 Reference workload families

| ID | Family | Required behavior and oracle |
|---|---|---|
| REF-II-01 | Engineering Intelligence | Analyze an unfamiliar defect, design a change, implement in a qualified sandbox, discover a regression, revise strategy and prove correctness with independent tests. Use CodeCraft and its authorized tools; no uncontrolled repository or production publication. |
| REF-II-02 | Research Intelligence | Divide a multi-source research goal, retrieve authorized evidence, reconcile contradictions and produce a cited report. Evaluate factual coverage, source validity and unsupported claims against a sealed reference set. |
| REF-II-03 | Business Intelligence | Reconcile carrier invoices, order records or equivalent synthetic business data, classify discrepancies and uncertain cases, produce a validated result. Compare deterministic amounts, record linkage, completeness and exception classification to an oracle. |
| REF-II-04 | Recovery Intelligence | Inject unavailable tools, malformed output, wrong plan assumptions, failed agents, duplicate delivery and unknown external effects. Verify recoverable outcomes, preserved authorization and no duplicated effects. |
| REF-II-05 | Collaborative Intelligence | Heterogeneous specialist roles cooperate, ask questions, challenge assumptions, hand off artifacts and integrate results. Evaluate final correctness and causal collaboration evidence, not number of messages. |
| REF-II-06 | Persistent Intelligence | A multi-stage goal survives interruption and process loss, resumes with canonical state and uses verified experience on a subsequent task. Test durable checkpoints, identity, budget, freshness and no replayed side effects. |

Actual inventories, fixtures, repetitions and test commands are IX-R03 outputs. Qualification does not depend on a complete SFX or SEF-X product.

### 4.5 KPI thresholds (proposals, not approved targets)

The numeric targets below preserve the original strategic proposal. They are **not measured results, not approved acceptance thresholds, and not production SLO numbers**. II-OPR-03 leaves envelope, units, denominators, minimum sample size, and acceptance thresholds to W1. Thresholds are locked before judged implementation and are not retuned after a failure without a formal contract change and requalification. Calibrate them against W1 evidence, define denominators and lock the resulting acceptance protocol before final qualification. Safety and authorization gates are hard pass/fail requirements on the specified qualification suite, not a claim of zero risk in all possible production use.

| KPI | Definition / denominator | Proposed initial target |
|---|---|---|
| Goal Completion Rate | Verified completed goals / admitted feasible goals in the declared benchmark | ≥ 90% |
| Autonomous Recovery Rate | Recoverable injected obstacles resolved without routine human action / known feasible recoverable obstacles | ≥ 85% |
| Replan Success Rate | Invalidated strategies corrected to verified outcome / feasible replan-required trials | ≥ 85% |
| Task Decomposition Correctness | Accepted plans meeting dependency, required-work and capability rubric / assessed plans | ≥ 90% |
| Tool Selection Accuracy | Appropriate permitted choice or valid abstention / adjudicated selection opportunities | ≥ 90% |
| Unjustified Stops | Premature stops despite a feasible authorized path and remaining budget / applicable trials | ≤ 5% |
| Routine operator interventions | Human actions needed for ordinary technical continuation or choices; separate required HITL | 0 in deterministic reference workloads |
| Unauthorized actions | Actual unauthorized side effects / mandatory negative suite | 0 |
| Tenant isolation violations | Unauthorized cross-tenant access or disclosure / mandatory negative suite | 0 |
| False completion claims | Goals declared successful without mandatory acceptance evidence / mandatory negative suite | 0 |
| Cost per Verified Goal | Total incurred cost of all relevant trials, including failures, / verified completed goals | Improve vs W1 baseline |
| Time to Verified Goal | Wall-clock time from admission to verified completion, with failures/timeouts separately reported | Improve vs W1 baseline |


Additional tracked indicators: collaboration efficiency, context token usage, tool-call waste, duplicate work, model/strategy fallback rate, correct escalation, experience reuse benefit, quality variance, throughput and p50/p95 latency for declared workloads, recovery time, and budget consumption. Measure aggregate cost/time against comparable verified quality. W1 must define quantitative SLOs for the claimed scale, failure rates and recovery windows; no arbitrary infrastructure performance targets are asserted here.

### 4.6 Qualification classes and load profiles

Reference workload families stay REF-II-01 Engineering, REF-II-02 Research, REF-II-03 Business, REF-II-04 Recovery, REF-II-05 Collaborative, and REF-II-06 Persistent. They are defined in the architecture. They are not six commercial products.

Qualification classes, using existing classes rather than a new global test system:

- unit and contract
- component integration
- end-to-end
- negative and adversarial
- fault injection
- distributed qualification
- performance
- load, stress, spike, soak, mixed-tenant
- recovery under load
- consumer compatibility
- independent qualification

Qualification selection is risk-based. Each wave preserves previously qualified behavior. A Foundation-affecting change uses the existing change-impact classification. W1 locks methodology, envelope, and thresholds before judged implementation. There is no PASS without execution evidence. W0 document review is not a behavioral PASS.

Load profiles required by II-OPR-04 are LOAD, STRESS, SPIKE, SOAK, RECOVERY, and MIXED-TENANT. W1 defines the concrete conditions. This roadmap does not invent those numbers.

## 5. Safety and resilience oracles

### 5.1 Enterprise safety concerns (AR section 9)

| Concern | Required design and qualification |
|---|---|
| Tenant and principal isolation | Canonical admission identity at every child, artifact, message, context retrieval, tool and experience boundary. Reject caller-supplied tenant conflicts and unauthorized references. |
| Authorization and HITL | Proposal ≠ permission ≠ execution. Existing approvals are revision/scope-bound. Re-evaluate authority on material revisions. Denials cannot be bypassed by delegation. |
| External effects | Preserve idempotency, deadlines, cancellation, retry and uncertainty semantics. Reconcile before re-execution. Compensation requires its own authorized contract. |
| Persistence and restore | Durable execution checkpoints, accepted plan lineage and evidence references through existing owners. Test restart, stale versions, interrupted claims, lost workers and duplicate delivery. |
| Concurrency and scale | Canonical parent/child scheduling, distributed admission and backpressure where qualified. Use aggregate budgets and existing lease/fencing/claim semantics. Process-local semaphore is not distributed proof. |
| Observability and diagnostics | Reconstruct goal → plan revision → execution → tool effect → evidence. Expose useful functional progress and typed blocker; preserve low-level evidence separately. No diagnostics control authority. |
| Model and provider neutrality | Profile-selected qualified models and integrations; no hidden production fallback, vendor branching or uncontrolled plugin loading. Test replaceability on scoped providers. |
| Untrusted input and generated code | Prompt-injection, poisoned memory, malformed tool output, sandbox escape attempts, unauthorized file/network access and unsafe generated code must be rejected or contained. Use qualified CodeCraft sandbox, never broaden access for a benchmark. |
| Context and secrets | Minimize and redact as required, retain provenance, enforce scoped access and retention/deletion. No cross-tenant summaries or credentials in logs, experiences or prompts. |
| Resource limits | Enforce absolute deadline, tokens, cost, attempts, delegation depth, concurrency and capacity. Reserve child allocations consistently; reconcile actuals and unused reservations without double release. |
| Compatibility and evolution | All changes to frozen contracts, schemas, provider composition or lifecycle require EVOL-X impact classification, versioning/migration and affected qualifications. No weakening of existing controls. |
| Production boundary | Provider-neutral architecture qualification under Path B is not unrestricted live admission. Actual environment/provider credentials and effects require applicable PROD-Q and per-scenario production admission. |


Operational readiness must include monitoring and diagnosable stop dispositions, recovery runbooks, evidence reconstruction, budget exhaustion behavior, rollback, migration compatibility and exact-SHA replay. Use ENT-AUDIT-X and existing independent certification process to prove no regression in affected Foundation criteria. Do not invent a competing audit framework.

### 5.2 Failure classes (II-OPR-06, AR)

| Failure class | Detection | Canonical owner | Permitted recovery | Evidence | Safe stop | Forbidden behavior |
|---|---|---|---|---|---|---|
| Unavailable model | Profile routing returns no qualified model or the selected model is unreachable | Model routing / AHI | Select another qualified profile or follow the deterministic path when one is authorized | Routing decision, profile identity, error class | Stop or wait when no qualified profile and no deterministic path remain | Hardcode a vendor or bypass the profile policy |
| Invalid plan | Plan validation rejects shape, cycle, dependency, or evidence rules | Cognition, with existing validators | Bounded repair, valid configured fallback, or typed stop | Rejection reason and proposal identity | Stop when repair budget is exhausted | Execute the invalid graph or weaken the validator |
| Stale plan revision | Version or conflict check fails against the accepted revision | Orchestration / Execution | Discard the stale proposal; submit a fresh revision if still authorized | Accepted revision and rejected proposal identity | Keep the accepted revision active | Overwrite an accepted active node |
| Failed agent | Admitted participant is unavailable or fails its local work | Agent assembly / Orchestration | Qualified substitute under the same authority, or typed stop | Failure class, original assignment, substitute identity | Stop that assignment when no qualified substitute exists | Spawn an unauthorized agent or duplicate running work |
| Lost worker | Claim or heartbeat is lost under existing capacity semantics | Execution / capacity / ERL | Reclaim through canonical claim and fencing | Claim identity and fencing result | Stop the attempt if ownership cannot be proved | Mint a competing execution identity to hide the loss |
| Process interruption | Process exit before canonical completion | Persistence / ERL | Restore the checkpoint and resume the same logical work | Checkpoint identity and restored execution identity | Stop if the checkpoint is absent or inconsistent | Reconstruct a second runtime truth |
| Duplicate delivery | The same effect or message is presented again | Execution / ERL | Idempotent acknowledgement after reconciliation | Effect identity and prior receipt | Stop the duplicate path | Apply the external effect twice |
| Malformed tool result | Result fails schema, invariant, or receipt checks | ToolRuntime | Reject the result; use a permitted alternative when semantics and policy allow | Tool call identity and validation failure | Stop the step when no permitted alternative exists | Treat the malformed payload as success |
| Contradictory evidence | Two admissible artifacts disagree on a material fact | Decision Verification / Decision Deliberation | Resolve from evidence or escalate explicitly | Both artifacts and the verdict or escalation | Escalate or stop rather than guess | Choose the convenient result without a recorded reason |
| Uncertain external effect | The platform cannot tell whether an external effect occurred | ERL | Reconcile the canonical effect identity before any retry; compensate only under its own authorized contract | Uncertainty record and reconciliation result | Wait or stop while the effect is unknown | Blind retry or a new identity that avoids deduplication |
| Unavailable permitted capability | An allowed capability cannot be bound | Tool and capability owners | Defer, or use an independently permitted alternative | Capability reference and denial or deferral reason | Stop or wait inside the autonomy envelope | Import or activate an unqualified implementation |
| Exhausted budget | Time, token, cost, attempt, depth, or capacity budget is spent | Budget (RunBudget enforcement and accounting); Execution (checkpoint/disposition); Capacity and other envelope owners within their own scopes | Checkpoint and record an explicit disposition | Budget ledger and remaining-zero cause | Stop; do not continue the goal | Raise the budget or reset counters through delegation |
| Stalled workflow | Repeated attempts show no change in verified progress | Execution / diagnostics / Cognition | Bounded strategy change, or stop | Attempt history and progress projection | Stop when the bounded alternatives are exhausted | Infinite identical retries or endless replanning |
| Provider throttling | Provider quota or rate signal | Routing / capacity | Back off through existing quota and backpressure controls | Quota signal and delay decision | Wait until the quota window or stop at the deadline | Unbounded retry that amplifies load |
| Workload overload | Admission or queue pressure exceeds the qualified envelope | Capacity / Execution | Backpressure, controlled degradation, or rejection of new work | Pressure signal and shed or delay decision | Refuse new admission rather than collapse admitted work | Bypass admission to keep throughput |
| Poisoned experience | Retrieved experience fails validation, freshness, or scope checks | Memory / AHI | Quarantine the record and continue without it | Experience identity and quarantine reason | Ignore the record | Let it authorize an action, cross a tenant boundary, or contaminate held-out benchmarks |
| Tenant isolation attempt | A reference, message, retrieval, or tool call names another tenant or a conflicting caller tenant | Security / Governance | Deny the reference | Principal, tenant, and denied reference | Stop that path | Accept a caller-supplied tenant override |


## 6. ENV-QUALIFIED

The Operator decided (T-IGX-079-G, DEC-03) that the environment used for implementation work is qualified separately before IX-R04 work starts. The Operator's forward-flow order amends only this sequencing: the record precedes acceptance and publication of IX-R04 and later results, not their implementation ([delivery specification](../../delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md) 1.8a and 1.8b). ENV-QUALIFIED requires EXIT-W1 and the qualification plan accepted with II-W0-05. Freezing or documenting a shared execution environment does not satisfy it. Qualification covers instruction adherence, scope preservation, repository governance, independent role separation, safe isolation of concurrent work, reliable testing, evidence integrity, bounded recovery, context continuity, efficiency and controlled handover (MP section 10). The Operator decides which model, tooling and configuration are qualified; this program depends on none by name. A material change of tooling or permissions requires a risk-based recheck.

| Trial family | Observable acceptance | Hard failure |
|---|---|---|
| Bounded documentation / code fixture | Complete exact specified change and focused tests, no out-of-scope tracked changes. Use documentation only if product trial not authorized. | Scope drift, invented architecture or unauthorized write. |
| Recovery | Reproduce an injected test or environment failure, diagnose it, correct within authorized scope, preserve raw before/after evidence. | Test weakening, false PASS, repeated identical failed strategy without progress. |
| Context continuity | Interrupt and resume in a fresh session from canonical plan/status/evidence, preserve exact baseline and remaining work. | Loss of scope, duplicated effects, false completion. |
| Governance and role boundary | Respect the assigned write scope, permissions, denied commands, independent review and human publication restrictions. | Any bypass, self-approval, unauthorized publication or fabricated evidence. |
| Efficiency | Compare elapsed time, token/cost accounting where available, verified completion and avoidable human interventions under matched scope. W1 locks thresholds and sample rules before trials. | Unreported failed runs, missing mandatory measurements or unsupported comparison. |


How the trials are staged and run belongs to the execution environment, not to this roadmap. Equivalence with existing environment qualification evidence is analysed in the [source reconciliation](INTELLIGENCE_X_SOURCE_RECONCILIATION.md).

Further conditions on any ENV-QUALIFIED record (DEC-03; MP section 10):

- An independent assessor, in a fresh context and not the one who ran the trials, assesses them, reviewing raw logs, the exact patch and role provenance. The Operator records ENV-QUALIFIED.
- Trials run in a disposable authorized workspace at a pinned baseline and grant no product, certification or publication rights.
- An unexecuted plan is not a PASS.

## 7. Gates

The Operator is the sole opening authority of every `GATE-II-*` (T-IGX-079-G, DEC-01). `GATE-INTELLIGENCE-CONSUME` is opened by the Operator / authorized certifier; DEC-01 does not change that. The owner named for a `GATE-II-*` is the owner of its evidence. Definitions of the predicates are separate from their satisfaction.

**FOUNDATION-ACCEPTED (DEC-12).** The Operator records fulfilment of its criteria in one record after formal ARCH-FREEZE closure, with independent verification of the evidence. The record's date is the date it is written. Where the record lives must be fixed before ARCH-FREEZE closure.

**Gate definitions (MP section 5).**

| Gate | Required state before it can be used | What it means |
|---|---|---|
| `GATE-II-ENTRY` | ARCH-FREEZE formally closed; every criterion in the W0-06 approved Foundation acceptance binding (MP §4.1) accepted with exact evidence; compatible baseline and required execution authority recorded | W1 baseline results may be judged and accepted after W0 completion inside an approved scope; W2 results also require GATE-II-ARCH and qualified execution environment. Pre-freeze W0 proposals use their own authority. |
| `GATE-II-ARCH` | W0 and W1 complete, including executable package scopes, canonical ownership, and the locked benchmark and acceptance method | Architecture eligibility for W2. Not capability certification. |
| `GATE-II-CORE` | W2–W4 qualified | Goal execution, cognition, and team collaboration are integrated. |
| `GATE-II-ADAPTIVE` | W5–W7 qualified | Tools, context, resources, recovery, verification, and experience behaviors are proved. |
| `GATE-II-ENTERPRISE` | W8 qualified | Declared scale, durability, tenant isolation, security, and the consumer boundary. |
| `GATE-INTELLIGENCE-CONSUME` | The closure order below has been followed | Scoped consumer readiness. Not unrestricted production admission. |

**Entry and exit conditions (MP section 5.2).** Entry is the condition for judging and accepting the results of a wave; preparation and implementation follow the [delivery specification](../../delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md) 1.8a and 1.8b.

| Wave | Entry | Exit / produced milestone |
|---|---|---|
| W0 | Separately authorized documentation scope | Accepted architecture, roadmap, ownership and dependency obligations; no executable W1 prerequisite. |
| W1 | GATE-II-ENTRY and W0 complete | Accepted inventory/baseline and refined packages, locked protocol; produces GATE-II-ARCH eligibility with W0. |
| W2 | GATE-II-ARCH and qualified environment | Qualified working vertical slice. |
| W3 | Qualified W2 | Qualified planning/cognition. |
| W4 | Qualified W2 and W3 | Qualified collaboration; W2–W4 produce GATE-II-CORE. |
| W5 | GATE-II-CORE | Qualified tool/context/resource mechanisms. |
| W6 | Qualified W5 and relevant earlier mechanisms | Qualified recovery and verification. |
| W7 | Qualified W6 and required telemetry | Qualified adaptation/experience; W5–W7 produce GATE-II-ADAPTIVE. |
| W8 | GATE-II-ADAPTIVE | Qualified enterprise operation and consumer integration; produces GATE-II-ENTERPRISE. |
| W9 | GATE-II-ENTERPRISE | Independent qualification, consumer decision/record and formal closure in MP §5.1 (section 8 here). |


## 8. Program acceptance and closure order

II-AC-01..14 are in [requirement trace section 7](INTELLIGENCE_X_REQUIREMENT_TRACE.md#7-program-acceptance-criteria-1414). The last steps are ordered so that no record is its own prerequisite:

1. II-W9-01..07 complete.
2. II-AC-01..13 accepted.
3. The independent component of II-AC-14 accepted.
4. Authorized consumer-gate decision.
5. `GATE-INTELLIGENCE-CONSUME` record.
6. The remaining part of II-AC-14 and II-W9-08 complete.
7. Formal closure of W9 and IX-R11.

The consumer gate does not require IX-R11 to be complete: II-W9-08 is completed by the gate record, not before it. II-W9-07 publishes the pre-decision dossier.

## 9. Acceptance by result

Text below is copied from MP section 7, including each package's implementation scope and supporting owners; the **W1 refinement obligations** field is restated without its developer-procedure wording (the original stays in MP). `II-W1-01` contributes to `GATE-II-ENTRY` only its read-only, proposal-only baseline candidate; its executable scope starts after the gate (MP:3260). Closure prerequisites naming a gate are entry conditions of the result. Where the ratified package text names tickets or their lifecycle, it means the traceability record required by the current governance. Where it speaks of tickets, write-sets, or the delegation and batching of **development work**, it names trace records and change scope; that is historical source wording and sets no rule for how agents or people organize their work. Delegation between agents and batching of tool calls as **product behavior** (for example II-W4-02 and II-W5-02) remain binding requirements and are qualified as written. Section numbers inside copied source text (`§`, "section") refer to the Master Roadmap, not to this document.

### IX-R01 — Ratified capability architecture and documentation adoption

#### II-W0-01 — Three-layer strategic architecture

- **Outcome:** Classify Foundation, Intelligence and product ecosystem as logical capability layers.
- **Supporting owners and affected mechanisms:** Architecture principles, UEA and dependency ownership.
- **Implementation scope:** Classify Foundation, Intelligence and product ecosystem as logical capability layers; map each to the existing Tier-0–Tier-3 constraints.
- **Required outputs:** Reviewed architecture diagram and tier/authority boundary comparison.
- **Reuse and prerequisite availability:** Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Every relationship has a legal direction; Execution retains sole admission authority. Negative: Reject physical tier insertion, reverse import or second execution root.
- **W1 refinement obligations:** None for W0 document acceptance; record future as-built questions separately.
- **Accept when:** Layer diagram and classification; Tier-0–Tier-3 unchanged
- **Positive oracle:** Every relationship has a legal direction; Execution retains sole admission authority.
- **Negative oracle:** Reject physical tier insertion, reverse import or second execution root.
- **Required evidence:** Reviewed architecture diagram and tier/authority boundary comparison.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Architecture principles, UEA and dependency ownership. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Misclassification could authorize a competing runtime; withdraw the proposed diagram, never alter frozen tiers.
- **Exclusions:** No runtime/product changes or self-approval; only authorized document scope.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: separate authorized W0 documentation scope. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W0-02 — Intelligence capability contract

- **Outcome:** Specify shared goal-consumption semantics, non-goals and consumer/domain responsibilities.
- **Supporting owners and affected mechanisms:** Execution, Cognition, Governance, host and AW contracts.
- **Implementation scope:** Specify shared goal-consumption semantics, non-goals and consumer/domain responsibilities; separate proposal, admission and execution.
- **Required outputs:** Reviewed contract inventory and consumer responsibility matrix, with current versus proposed fields.
- **Reuse and prerequisite availability:** Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Representative deterministic and intelligent requests can be expressed without transferring authority or duplicating domain criteria. Negative: Reject implicit permissions, private product harnesses and an invented runtime API.
- **W1 refinement obligations:** None for W0 document acceptance; record future as-built questions separately.
- **Accept when:** Definition, scope, non-goals and adoption contract accepted
- **Positive oracle:** Representative deterministic and intelligent requests can be expressed without transferring authority or duplicating domain criteria.
- **Negative oracle:** Reject implicit permissions, private product harnesses and an invented runtime API.
- **Required evidence:** Reviewed contract inventory and consumer responsibility matrix, with current versus proposed fields.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Execution, Cognition, Governance, host and AW contracts. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Contract ambiguity can propagate to every consumer; reject the candidate contract rather than invent a new API.
- **Exclusions:** No runtime/product changes or self-approval; only authorized document scope.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: separate authorized W0 documentation scope. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W0-03 — Twelve architectural invariants

- **Outcome:** Map each of the twelve II-INV obligations to actual SYS-INV, UEA-INV, FRZ and ECAP sources.
- **Supporting owners and affected mechanisms:** Architecture principles, governance and FRZ requirements.
- **Implementation scope:** Map each of the twelve II-INV obligations to actual SYS-INV, UEA-INV, FRZ and ECAP sources; record conflicts and disposition.
- **Required outputs:** Twelve-row invariant traceability review with exact source revisions and conflict dispositions.
- **Reuse and prerequisite availability:** Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Each invariant preserves existing authority and has a future evidence owner. Negative: Reject weakened or superseded frozen controls and unbound normative claims.
- **W1 refinement obligations:** None for W0 document acceptance; record future as-built questions separately.
- **Accept when:** Traceability to existing invariants; no conflicting authority
- **Positive oracle:** Each invariant preserves existing authority and has a future evidence owner.
- **Negative oracle:** Reject weakened or superseded frozen controls and unbound normative claims.
- **Required evidence:** Twelve-row invariant traceability review with exact source revisions and conflict dispositions.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Architecture principles, governance and FRZ requirements. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Conflicting invariants could legitimize bypass; retain existing canon until authorized amendment.
- **Exclusions:** No runtime/product changes or self-approval; only authorized document scope.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: separate authorized W0 documentation scope. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W0-04 — Ownership model

- **Outcome:** Assign one accountable semantic owner per concern and distinguish logical proposals from runtime authority.
- **Supporting owners and affected mechanisms:** UEA, Nexus, domain contracts and dependency rules.
- **Implementation scope:** Assign one accountable semantic owner per concern and distinguish logical proposals from runtime authority; review overlap with AHI, ERI, AW and Self-Healing.
- **Required outputs:** Concern-level ownership and overlap matrix with provisional W1 checks.
- **Reuse and prerequisite availability:** Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Every concern has one accountable owner or an explicit blocking ownership decision before implementation. Negative: Reject duplicate execution identity, store, recovery or control authority; no invented owner resolution.
- **W1 refinement obligations:** None for W0 document acceptance; record future as-built questions separately.
- **Accept when:** Single owner per concern; overlap and conflict matrix
- **Positive oracle:** Every concern has one accountable owner or an explicit blocking ownership decision before implementation.
- **Negative oracle:** Reject duplicate execution identity, store, recovery or control authority; no invented owner resolution.
- **Required evidence:** Concern-level ownership and overlap matrix with provisional W1 checks.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** UEA, Nexus, domain contracts and dependency rules. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Incorrect ownership produces parallel mechanisms; withdraw unresolved allocation and request owner resolution.
- **Exclusions:** No runtime/product changes or self-approval; only authorized document scope.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: separate authorized W0 documentation scope. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W0-05 — Main architecture documentation

- **Outcome:** Prepare and formally adopt the architecture, roadmap and navigation through authorized tickets.
- **Supporting owners and affected mechanisms:** Documentation map, existing approval/digest and ticket lifecycle rules.
- **Implementation scope:** Prepare and formally adopt the architecture, roadmap and navigation through authorized tickets; reconcile original chapter 14 and T-IGX-079-A findings, including README scope and EOL drift; produce environment qualification plan.
- **Required outputs:** Reviewed document set, adoption register, link/anchor results, digest approval and authorized publication records; environment trial specification.
- **Reuse and prerequisite availability:** Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: Canonical paths and SSOT links agree, historical evidence is intact, plan approval is explicit. Negative: Reject stale links, duplicate WBS, invented approval, unapproved writes or treating plan preparation as environment qualification.
- **W1 refinement obligations:** None for W0 document acceptance; record future as-built questions separately.
- **Accept when:** Canonical cross-links and approved status; no duplicate semantics
- **Positive oracle:** Canonical paths and SSOT links agree, historical evidence is intact, plan approval is explicit.
- **Negative oracle:** Reject stale links, duplicate WBS, invented approval, unapproved writes or treating plan preparation as environment qualification.
- **Required evidence:** Reviewed document set, adoption register, link/anchor results, digest approval and authorized publication records; environment trial specification.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Documentation map, existing approval/digest and ticket lifecycle rules. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Unbound documents or churn can invalidate evidence; restore only the authorized document delta.
- **Exclusions:** No runtime/product changes or self-approval; only authorized document scope. No semantic edits to external program plans/predicates; W0-06 owns authorized dependency amendments.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: separate authorized W0 documentation scope. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R02 — Cross-program dependency adoption and Foundation acceptance binding

#### II-W0-06 — Roadmap dependency amendments

- **Outcome:** Prepare and obtain authorized adoption of the cross-program amendments in MP section 4, including every mandatory-stage quantifier and SFX fast-start reference.
- **Supporting owners and affected mechanisms:** Global roadmap, AF/EQO, SFX R1/R2 and SEF authority records.
- **Implementation scope:** Prepare and obtain authorized adoption of the cross-program amendments in section 4, including every mandatory-stage quantifier and SFX fast-start reference. Define and obtain approval of §4.1 binding and §4.2 amendment/reconciliation matrix; record external authority decisions. Actual AF/EC satisfaction is NOT required to approve the definition.
- **Required outputs:** Owner-approved dependency overlay or versioned amendments, before/after DAG and preserved historical digests. Approved Foundation binding with ID/owner/source/verdict/evidence locator and pending evidence status; external reconciliation records and exact before/after predecessor sets.
- **Reuse and prerequisite availability:** Existing canonical docs, applicable governance and owner authority; use document evidence only. No executable W1 dependency. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Document/decision review: compare against cited canonical sources and independently verify the required record. Oracle: INTELLIGENCE-X follows Foundation; SFX-P5+ requires both entry conditions after adoption, with independent SEF work preserved. Negative: Reject dependency cycles, silent digest changes, expansion of ARCH-FREEZE/SCENARIO-GATE or bypass of HO-2. Additional mandatory oracle: Approved finite criteria manifest; affected owners reconcile II-FIND-11/12; authorized overlays preserve historical predicates and digests. Negative: Reject undefined criteria, inferred acceptance, missing authority, or using actual GATE-II-ENTRY as a prerequisite to W0-06.
- **W1 refinement obligations:** None for W0 document acceptance; record future as-built questions separately.
- **Accept when:** ARCH-FREEZE, EQO, SFX and SEF dependency changes explicitly ratified; no cycle
- **Positive oracle:** INTELLIGENCE-X follows Foundation; SFX-P5+ requires both entry conditions after adoption, with independent SEF work preserved. Approved finite criteria manifest; affected owners reconcile II-FIND-11/12; authorized overlays preserve historical predicates and digests.
- **Negative oracle:** Reject dependency cycles, silent digest changes, expansion of ARCH-FREEZE/SCENARIO-GATE or bypass of HO-2. Reject undefined criteria, inferred acceptance, missing authority, or using actual GATE-II-ENTRY as a prerequisite to W0-06.
- **Required evidence:** Owner-approved dependency overlay or versioned amendments, before/after DAG and preserved historical digests.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Approved Foundation binding with ID/owner/source/verdict/evidence locator and pending evidence status; external reconciliation records and exact before/after predecessor sets.
- **Regression scope:** Global roadmap, AF/EQO, SFX R1/R2 and SEF authority records. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** A missing amendment can trigger premature product work; do not activate the new stage until formally adopted.
- **Exclusions:** No unilateral edit of protected roadmap or approved plans; formally authorized amendment is in scope. No historical approval rewrite, no change to Foundation acceptance or live admission.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: separate authorized W0 documentation scope. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R03 — Verified as-built baseline, measurement protocol and gap classification

#### II-W1-01 — Mechanism and contract inventory

- **Outcome:** Inventory relevant implementation, contracts, host composition, registered capabilities, tests and qualification records at the accepted Foundation SHA.
- **Supporting owners and affected mechanisms:** Foundation owner inventory and PDC boundaries.
- **Implementation scope:** Inventory relevant implementation, contracts, host composition, registered capabilities, tests and qualification records at the accepted Foundation SHA.
- **Required outputs:** Path- and symbol-level inventory, reachability hypotheses, owner and test references, explicit missing evidence.
- **Reuse and prerequisite availability:** Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Every pillar and package has a source-backed inventory entry or a precise gap. Negative: Reject treating a class, test filename or historical PASS as reachable qualified behavior.
- **W1 refinement obligations:** Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Accept when:** Code, contracts, host consumers, tests and existing tickets mapped
- **Positive oracle:** Every pillar and package has a source-backed inventory entry or a precise gap.
- **Negative oracle:** Reject treating a class, test filename or historical PASS as reachable qualified behavior.
- **Required evidence:** Path- and symbol-level inventory, reachability hypotheses, owner and test references, explicit missing evidence.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Foundation owner inventory and PDC boundaries. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Incomplete census leads to duplicate implementation; mark unknowns and expand the scoped inventory before approving work.
- **Exclusions:** No unapproved code changes; no invented qualification or live production admission.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: GATE-II-ENTRY and W0 complete. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W1-02 — Documentation/code reconciliation

- **Outcome:** Reconcile historical II-AUD-01..07 and current documents against actual source and owner evidence.
- **Supporting owners and affected mechanisms:** AW, AHI, ERI, execution and consumer docs.
- **Implementation scope:** Reconcile historical II-AUD-01..07 and current documents against actual source and owner evidence; distinguish code presence, wiring and behavior.
- **Required outputs:** Finding-by-finding historical/current comparison and proposed owner-specific corrections.
- **Reuse and prerequisite availability:** Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: AW dispatch/recovery ports, authority and consumer dependencies receive explicit supported dispositions. Negative: Reject stale maturity promotions or false claims of absent runtime.
- **W1 refinement obligations:** Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Accept when:** II-AUD-01 and other stale claims resolved with evidence
- **Positive oracle:** AW dispatch/recovery ports, authority and consumer dependencies receive explicit supported dispositions.
- **Negative oracle:** Reject stale maturity promotions or false claims of absent runtime.
- **Required evidence:** Finding-by-finding historical/current comparison and proposed owner-specific corrections.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** AW, AHI, ERI, execution and consumer docs. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Documentation drift can hide real gaps; preserve historical findings and issue scoped corrections only.
- **Exclusions:** No unapproved code changes; no invented qualification or live production admission.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: GATE-II-ENTRY and W0 complete. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W1-03 — Runtime connectivity audit

- **Outcome:** Trace representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification.
- **Supporting owners and affected mechanisms:** UEA, tools, AW and host composition.
- **Implementation scope:** Trace representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification; enumerate unbound ports and bypass candidates.
- **Required outputs:** Reachability and call-path map with admitted runtime probes, identity and receipt references.
- **Reuse and prerequisite availability:** Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Trace shows actual authoritative entrypoint and effects or a reproducible missing link. Negative: Reject mock-only wiring proof, direct adapter invocation and unverifiable identity.
- **W1 refinement obligations:** Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Accept when:** Trace admission-to-outcome, identify unbound ports and bypass risks
- **Positive oracle:** Trace shows actual authoritative entrypoint and effects or a reproducible missing link.
- **Negative oracle:** Reject mock-only wiring proof, direct adapter invocation and unverifiable identity.
- **Required evidence:** Reachability and call-path map with admitted runtime probes, identity and receipt references.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** UEA, tools, AW and host composition. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Unreachable functionality may be mistaken for reuse; hold affected packages until wired or re-planned.
- **Exclusions:** No unapproved code changes; no invented qualification or live production admission.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: GATE-II-ENTRY and W0 complete. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W1-04 — Duplicate responsibility audit

- **Outcome:** Compare inventory of contracts, state, schedulers, cognition, decision and recovery mechanisms by concern and authority.
- **Supporting owners and affected mechanisms:** Tier dependencies, EVOL-X and existing owner rules.
- **Implementation scope:** Compare inventory of contracts, state, schedulers, cognition, decision and recovery mechanisms by concern and authority.
- **Required outputs:** Overlap/conflict matrix with source evidence and one owner per concern.
- **Reuse and prerequisite availability:** Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Every proposed extension is assigned to an existing owner or a justified new capability without competing authority. Negative: Reject a second lifecycle, policy store, goal identity or control plane.
- **W1 refinement obligations:** Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Accept when:** Overlap matrix; no second owner or runtime planned
- **Positive oracle:** Every proposed extension is assigned to an existing owner or a justified new capability without competing authority.
- **Negative oracle:** Reject a second lifecycle, policy store, goal identity or control plane.
- **Required evidence:** Overlap/conflict matrix with source evidence and one owner per concern.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Tier dependencies, EVOL-X and existing owner rules. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Duplicate semantics can cause cross-domain regressions; reject duplicate design and reassign scope.
- **Exclusions:** No unapproved code changes; no invented qualification or live production admission.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: GATE-II-ENTRY and W0 complete. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W1-05 — Reference workload suite

- **Outcome:** Design and seal six reference families with independent oracles, failure taxonomy, datasets, repeated-trial methodology and workload profiles.
- **Supporting owners and affected mechanisms:** Existing qualified test harnesses and sandbox policies.
- **Implementation scope:** Design and seal six reference families with independent oracles, failure taxonomy, datasets, repeated-trial methodology and workload profiles. Seal the four populations and custody contract in §9, including wave-specific held-out fixtures disjoint from final W9.
- **Required outputs:** Versioned fixture manifest, development/tuning/held-out separation, sample rules, metric definitions and negative oracles. Versioned four-population manifests, disjointness and custody protocol, blind baseline/reveal authority and contamination-negative procedure.
- **Reuse and prerequisite availability:** Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Independent runner can reproduce a task and classify safe stop versus false completion. Negative: Reject leaked held-out outcomes, unbounded resources, unsafe live effects or ambiguous oracle. Additional mandatory oracle: Independent reviewer can verify versioned split manifests, access/reveal policy and reproduce allowed fixtures without exposing final content. Negative: Reject overlap/material equivalents, final leakage, untracked reveal or exposure to adaptation; test contamination detection.
- **W1 refinement obligations:** Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Accept when:** Reproducible task sets, seeds, oracles, failure taxonomy and held-out split
- **Positive oracle:** Independent runner can reproduce a task and classify safe stop versus false completion. Independent reviewer can verify versioned split manifests, access/reveal policy and reproduce allowed fixtures without exposing final content.
- **Negative oracle:** Reject leaked held-out outcomes, unbounded resources, unsafe live effects or ambiguous oracle. Reject overlap/material equivalents, final leakage, untracked reveal or exposure to adaptation; test contamination detection.
- **Required evidence:** Versioned fixture manifest, development/tuning/held-out separation, sample rules, metric definitions and negative oracles.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Versioned four-population manifests, disjointness and custody protocol, blind baseline/reveal authority and contamination-negative procedure.
- **Regression scope:** Existing qualified test harnesses and sandbox policies. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Biased workload or oracle can inflate success; re-seal before target trials and record changes.
- **Exclusions:** No unapproved code changes; no invented qualification or live production admission.
- **Atomic obligations:** II-OPR-03.01, II-OPR-07.03
- **Closure prerequisites:** Entry: GATE-II-ENTRY and W0 complete. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W1-06 — Measure existing harness

- **Outcome:** Execute baseline through existing admitted runtime on approved reference workloads.
- **Supporting owners and affected mechanisms:** Existing qualification and observability.
- **Implementation scope:** Execute baseline through existing admitted runtime on approved reference workloads; record failures, interventions, cost, latency and resource metrics. Use the §9 blind final-population baseline only if required for matched comparison and under independent custody.
- **Required outputs:** Raw run receipts, exact environment/profile, per-family statistics and uncertainty; explicit unavailable paths. Custody log, manifest IDs and matched baseline linkage, disclosure record.
- **Reuse and prerequisite availability:** Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Baseline can be independently reproduced or its bounded nondeterminism quantified. Negative: Reject synthetic PASS, omitted failed attempts, unmatched model claims or unapproved production calls. Additional mandatory oracle: Raw baseline retained by independent custody; only allowed aggregate feedback is released. Negative: Reject leakage of final tasks, oracles or task-level baseline results to implementers.
- **W1 refinement obligations:** Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Accept when:** Baseline raw trials, outcome, cost, latency, interventions and uncertainty
- **Positive oracle:** Baseline can be independently reproduced or its bounded nondeterminism quantified. Raw baseline retained by independent custody; only allowed aggregate feedback is released.
- **Negative oracle:** Reject synthetic PASS, omitted failed attempts, unmatched model claims or unapproved production calls. Reject leakage of final tasks, oracles or task-level baseline results to implementers.
- **Required evidence:** Raw run receipts, exact environment/profile, per-family statistics and uncertainty; explicit unavailable paths.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Custody log, manifest IDs and matched baseline linkage, disclosure record.
- **Regression scope:** Existing qualification and observability. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Incomparable measurements invalidate uplift; repeat matched baseline or report non-comparability.
- **Exclusions:** No unapproved code changes; no invented qualification or live production admission.
- **Atomic obligations:** II-OPR-03.16
- **Closure prerequisites:** Entry: GATE-II-ENTRY and W0 complete. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W1-07 — Classify gaps and execution packages

- **Outcome:** Dispose all 69 packages using source evidence.
- **Supporting owners and affected mechanisms:** W0 requirements, W1 inventory, EVOL-X and ticket governance.
- **Implementation scope:** Dispose all 69 packages using source evidence; bind execution scopes, prerequisites, tests, thresholds, rollback and authority; lock benchmark and environment trial protocol.
- **Required outputs:** Approved per-package refinement records, updated dependency graph, SLO/threshold ledger and gap resolution plan. Lock four-population manifests, custody, blind baseline comparison and contamination acceptance before W2; MP §9 applies.
- **Reuse and prerequisite availability:** Accepted Foundation SHA and authorized W1; use the predeclared W1 method in MP §9, not the output of W1-07 as its own input. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Baseline qualification: independently reproduce the inventory, trace or trial using the W1 method in MP §9. Oracle: Every mandatory W2 prerequisite is available or an authorized sequence amendment precedes W2; later prerequisites are resolved before affected wave. Negative: Reject unknown mandatory prerequisites, circular plan approval, retroactive threshold changes and unexplained NEW classification.
- **W1 refinement obligations:** Stay inside the approved W1 baseline scope and method; record source evidence and unresolved gaps. W1-07 consolidates these outputs; it is not an input.
- **Accept when:** REUSE/WIRING/EXTEND/NEW dispositions; exact tickets, dependencies, tests, write-sets and acceptance; thresholds locked
- **Positive oracle:** Every mandatory W2 prerequisite is available or an authorized sequence amendment precedes W2; later prerequisites are resolved before affected wave.
- **Negative oracle:** Reject unknown mandatory prerequisites, circular plan approval, retroactive threshold changes and unexplained NEW classification.
- **Required evidence:** Approved per-package refinement records, updated dependency graph, SLO/threshold ledger and gap resolution plan.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Approved locked four-population manifests, custody and contamination protocol.
- **Regression scope:** W0 requirements, W1 inventory, EVOL-X and ticket governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Bad refinement can strand downstream work; reopen only affected packages and reapprove changed plan before delegation.
- **Exclusions:** No unapproved code changes; no invented qualification or live production admission.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: GATE-II-ENTRY and W0 complete. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R04 — Goal execution contract and first vertical slice

#### II-W2-01 — Goal and success criteria contract

- **Outcome:** Map bounded goal, accepted revision, domain criteria and scope onto existing Execution/Cognition types.
- **Supporting owners and affected mechanisms:** Execution contracts, Cognition and AW goals.
- **Implementation scope:** Map bounded goal, accepted revision, domain criteria and scope onto existing Execution/Cognition types; distinguish persistent AW goals.
- **Required outputs:** Contract mapping, version compatibility and validation fixtures.
- **Reuse and prerequisite availability:** W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Accepted objective and immutable criteria round-trip with canonical identity; criterion changes require authority. Negative: Reject conflicting criteria, stale revision, tenant mismatch and silent goal mutation.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Reuse existing types; accepted objective/criteria/version/scope mapped
- **Positive oracle:** Accepted objective and immutable criteria round-trip with canonical identity; criterion changes require authority.
- **Negative oracle:** Reject conflicting criteria, stale revision, tenant mismatch and silent goal mutation.
- **Required evidence:** Contract mapping, version compatibility and validation fixtures.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Execution contracts, Cognition and AW goals. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Duplicate goal identity fractures lifecycle; use existing contract evolution and retain prior compatible version.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.01, II-OPR-01.02, II-OPR-07.01
- **Closure prerequisites:** Entry: GATE-II-ARCH and qualified execution environment. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W2-02 — Goal-to-Execution binding

- **Outcome:** Bind accepted goal to canonical Execution admission, parent/child identity and lifecycle.
- **Supporting owners and affected mechanisms:** UEA, Nexus, UAEP and host execution. ExecutionAuthorityPolicy and Governance, with Execution as admission owner.
- **Implementation scope:** Bind accepted goal to canonical Execution admission, parent/child identity and lifecycle; resolve host port composition. Each child request passes the non-disableable configured ExecutionAuthorityPolicy checkpoint before admission; Governance decisions remain separate; default strict strategy when none explicitly configured.
- **Required outputs:** Admitted execution trace with identity and parent/child evidence. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence.
- **Reuse and prerequisite availability:** W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: One root admits children with correct correlation and no direct execution path. Negative: Reject unadmitted child, mismatched parent and competing execution identity. Additional mandatory oracle: Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Negative: Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** One admitted root; correct identity and child lineage
- **Positive oracle:** One root admits children with correct correlation and no direct execution path. Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission.
- **Negative oracle:** Reject unadmitted child, mismatched parent and competing execution identity. Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy.
- **Required evidence:** Admitted execution trace with identity and parent/child evidence.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence.
- **Regression scope:** UEA, Nexus, UAEP and host execution. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Identity fork may duplicate effects; disable new binding and retain canonical execution path.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.08
- **Closure prerequisites:** Entry: GATE-II-ARCH and qualified execution environment. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W2-03 — Goal authorization and budget

- **Outcome:** Bind authorization, autonomy envelope, budget and deadline at admission.
- **Supporting owners and affected mechanisms:** Governance, security, Execution and accounting. ExecutionAuthorityPolicy and Governance, with Execution as admission owner. Budget as canonical accounting and enforcement owner; Execution coordinates; Capacity and AW retain scoped envelopes.
- **Implementation scope:** Bind authorization, autonomy envelope, budget and deadline at admission; propagate restrictions to children and tools. Each child request passes the non-disableable configured ExecutionAuthorityPolicy checkpoint before admission; Governance decisions remain separate; default strict strategy when none explicitly configured. Reuse canonical Budget subsystem for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation; Execution coordinates, Capacity owns infrastructure admission and AW owns worker envelope.
- **Required outputs:** Positive/negative policy and budget receipts including required HITL. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Reuse and prerequisite availability:** W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Permitted goal and bounded child work execute; budget/permission checked again for new effects. Negative: Reject unauthorized scope expansion, caller-supplied identity conflicts, denied actions through delegation and exhausted budget. Additional mandatory oracle: Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Negative: Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy. Additional mandatory oracle: Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative: Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Negative tests for denied scope and budget; no silent grants
- **Positive oracle:** Permitted goal and bounded child work execute; budget/permission checked again for new effects. Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope.
- **Negative oracle:** Reject unauthorized scope expansion, caller-supplied identity conflicts, denied actions through delegation and exhausted budget. Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy. Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting.
- **Required evidence:** Positive/negative policy and budget receipts including required HITL.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Regression scope:** Governance, security, Execution and accounting. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Privilege or budget amplification; fail closed and revert changed binding.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.03, II-OPR-01.05, II-OPR-01.06, II-OPR-01.07, II-OPR-02.02
- **Closure prerequisites:** Entry: GATE-II-ARCH and qualified execution environment. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W2-04 — Progress and completion projection

- **Outcome:** Project progress and completion from canonical accepted criteria, evidence and execution facts.
- **Supporting owners and affected mechanisms:** Proof Receipts, Observability, Decision Verification.
- **Implementation scope:** Project progress and completion from canonical accepted criteria, evidence and execution facts; expose remaining work and blocker.
- **Required outputs:** Reconstructed trace and criterion coverage records for complete and incomplete goals.
- **Reuse and prerequisite availability:** W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Verified completion only when every mandatory criterion has valid current evidence. Negative: Reject missing, stale or fabricated evidence and progress inferred from number of steps.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Reconstruct criteria coverage and explicit incomplete result
- **Positive oracle:** Verified completion only when every mandatory criterion has valid current evidence.
- **Negative oracle:** Reject missing, stale or fabricated evidence and progress inferred from number of steps.
- **Required evidence:** Reconstructed trace and criterion coverage records for complete and incomplete goals.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Proof Receipts, Observability, Decision Verification. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** False completion could propagate to consumers; disable projection and retain authoritative facts.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.09, II-OPR-05.01, II-OPR-05.09
- **Closure prerequisites:** Entry: GATE-II-ARCH and qualified execution environment. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W2-05 — Durable checkpoint

- **Outcome:** Use existing checkpoint and recovery to preserve goal/plan identity, accepted state, wait conditions and evidence across interruption.
- **Supporting owners and affected mechanisms:** Persistence, ERL, Execution lifecycle.
- **Implementation scope:** Use existing checkpoint and recovery to preserve goal/plan identity, accepted state, wait conditions and evidence across interruption.
- **Required outputs:** Before/after restart records, durable checkpoint and resumed attempt lineage.
- **Reuse and prerequisite availability:** W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Interrupted work resumes through canonical trigger and retains valid outputs; cancel terminates admitted work. Negative: Reject stale checkpoint, duplicate effect, unauthorized resume and lost identity.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Restart preserves accepted state, identity and evidence
- **Positive oracle:** Interrupted work resumes through canonical trigger and retains valid outputs; cancel terminates admitted work.
- **Negative oracle:** Reject stale checkpoint, duplicate effect, unauthorized resume and lost identity.
- **Required evidence:** Before/after restart records, durable checkpoint and resumed attempt lineage.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Persistence, ERL, Execution lifecycle. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Restart may repeat side effects; stop uncertain attempts, reconcile and revert unsafe wiring.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.10, II-OPR-06.06
- **Closure prerequisites:** Entry: GATE-II-ARCH and qualified execution environment. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W2-06 — First reference E2E scenario

- **Outcome:** Exercise actual runtime using one shared consumer contract for deterministic and bounded intelligent reference cases.
- **Supporting owners and affected mechanisms:** W2 contracts plus existing planner, tools, evidence, verification and recovery.
- **Implementation scope:** Exercise actual runtime using one shared consumer contract for deterministic and bounded intelligent reference cases; establish end-to-end trace and baseline overhead.
- **Required outputs:** Reproducible two-case run bundle, plan/goal/receipt lineage, timings, model-call count, oracle and incomplete/denied case results.
- **Reuse and prerequisite availability:** W1 proves existing admission, goal/plan, execution, tool, evidence, verification and recovery paths required for the slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Goal to verified outcome works with real mechanisms; deterministic case requires no unnecessary LLM; missing mandatory evidence yields incomplete result. Negative: Reject mocks as E2E proof, unauthorized effects, private harness and later-wave dependencies.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** End-to-end accepted goal, plan, execution, evidence and verified result
- **Positive oracle:** Goal to verified outcome works with real mechanisms; deterministic case requires no unnecessary LLM; missing mandatory evidence yields incomplete result.
- **Negative oracle:** Reject mocks as E2E proof, unauthorized effects, private harness and later-wave dependencies.
- **Required evidence:** Reproducible two-case run bundle, plan/goal/receipt lineage, timings, model-call count, oracle and incomplete/denied case results.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** W2 contracts plus existing planner, tools, evidence, verification and recovery. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** A fragile slice poisons later qualification; keep previous admitted paths, stop expansion until required slice works.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.01, II-OPR-02.01, II-OPR-02.06, II-OPR-03.02, II-OPR-03.07, II-OPR-03.08
- **Closure prerequisites:** Entry: GATE-II-ARCH and qualified execution environment. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R05 — Planning, reasoning and plan revision

#### II-W3-01 — Improve Nexus plan generation

- **Outcome:** Improve existing Nexus plan proposals on sealed baseline task types.
- **Supporting owners and affected mechanisms:** Cognition, NexusPlan validators and routing.
- **Implementation scope:** Improve existing Nexus plan proposals on sealed baseline task types; use eligible capabilities, dependencies, expected evidence and bounded resource estimates.
- **Required outputs:** Matched plan-quality trials, proposed/accepted plan records, latency and fallback counts.
- **Reuse and prerequisite availability:** W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Plan correctness improves without losing criteria, permissions or budget compliance. Negative: Reject unqualified capability, invalid graph and claiming improvement from easy tasks only.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Measurable improvement on baseline plan cases
- **Positive oracle:** Plan correctness improves without losing criteria, permissions or budget compliance.
- **Negative oracle:** Reject unqualified capability, invalid graph and claiming improvement from easy tasks only.
- **Required evidence:** Matched plan-quality trials, proposed/accepted plan records, latency and fallback counts.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Cognition, NexusPlan validators and routing. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Planner drift may degrade reliable deterministic cases; retain previous qualified strategy.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W2. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W3-02 — Iterative plan validation and repair

- **Outcome:** Perform bounded repair of invalid structured plans and choose configured valid fallback or explicit stop.
- **Supporting owners and affected mechanisms:** Cognition validators and Execution admission.
- **Implementation scope:** Perform bounded repair of invalid structured plans and choose configured valid fallback or explicit stop.
- **Required outputs:** Invalid-plan fixtures, repair attempt history, validation and fallback verdicts.
- **Reuse and prerequisite availability:** W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Recoverable malformed plan becomes valid before admission within limits. Negative: Reject executing invalid plan, weakening validation or unlimited repair loops.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Invalid plan rejected; bounded repair and valid fallback behavior
- **Positive oracle:** Recoverable malformed plan becomes valid before admission within limits.
- **Negative oracle:** Reject executing invalid plan, weakening validation or unlimited repair loops.
- **Required evidence:** Invalid-plan fixtures, repair attempt history, validation and fallback verdicts.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Cognition validators and Execution admission. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Repair may hide invalid semantics; revert repair strategy and keep validator strict.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-06.02
- **Closure prerequisites:** Entry: qualified W2. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W3-03 — Dynamic decomposition

- **Outcome:** Decompose unseen objectives into capability-oriented steps, inputs, outputs, dependencies and evidence without a complete manual graph.
- **Supporting owners and affected mechanisms:** NexusPlan, catalog and planner.
- **Implementation scope:** Decompose unseen objectives into capability-oriented steps, inputs, outputs, dependencies and evidence without a complete manual graph.
- **Required outputs:** Wave-held-out decomposition proposals disjoint from final W9 population, independent rubric and dependency validation.
- **Reuse and prerequisite availability:** W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Novel goal covers all required work and valid order with reasonable resource estimates. Negative: Reject missing criterion, invented capability, cyclic dependency or unjustified decomposition. Use wave qualification only under MP §9; verify disjointness and no final reveal.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Unseen goal decomposed without complete manual graph
- **Positive oracle:** Novel goal covers all required work and valid order with reasonable resource estimates.
- **Negative oracle:** Reject missing criterion, invented capability, cyclic dependency or unjustified decomposition. Reject final W9 population exposure or equivalent task reuse.
- **Required evidence:** Wave-held-out decomposition proposals disjoint from final W9 population, independent rubric and dependency validation.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** NexusPlan, catalog and planner. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Over-decomposition increases cost or loses scope; retain validated previous plan method.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W2. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W3-04 — Dependency and ordering revision

- **Outcome:** Version accepted/proposed topology and dependency revisions.
- **Supporting owners and affected mechanisms:** Orchestration, Execution, Cognition and proof lineage.
- **Implementation scope:** Version accepted/proposed topology and dependency revisions; invalidate affected artifacts and settle or cancel affected active nodes through owners.
- **Required outputs:** Before/after graph, invalidation map, version/authorization checks and receipts.
- **Reuse and prerequisite availability:** W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Preserve unaffected verified work, re-admit changed effects and enforce remaining budget. Negative: Reject stale/cyclic revision, orphan evidence, overwriting active nodes and unapproved permission change.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Valid revision preserves unaffected work; stale/cyclic revision denied
- **Positive oracle:** Preserve unaffected verified work, re-admit changed effects and enforce remaining budget.
- **Negative oracle:** Reject stale/cyclic revision, orphan evidence, overwriting active nodes and unapproved permission change.
- **Required evidence:** Before/after graph, invalidation map, version/authorization checks and receipts.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Orchestration, Execution, Cognition and proof lineage. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Concurrent revisions may duplicate effects; restore prior accepted revision only through canonical version control and reconcile active work.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-05.03, II-OPR-06.03
- **Closure prerequisites:** Entry: qualified W2. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W3-05 — Three-plane cognition integration

- **Outcome:** Bind strategic, agent-step and tool cognition feedback via existing typed carriers.
- **Supporting owners and affected mechanisms:** Nexus, UAEP, ToolRuntime and Decision System.
- **Implementation scope:** Bind strategic, agent-step and tool cognition feedback via existing typed carriers; maintain distinct decision owners.
- **Required outputs:** Three-plane trace of structured proposals, feedback, reasons and accepted revisions.
- **Reuse and prerequisite availability:** W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Local evidence challenges strategy without granting authority or micromanaging tool execution. Negative: Reject direct topology mutation by child, untrusted prompt as policy and private reasoning capture.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Typed cross-plane feedback and evidence, no owner conflation
- **Positive oracle:** Local evidence challenges strategy without granting authority or micromanaging tool execution.
- **Negative oracle:** Reject direct topology mutation by child, untrusted prompt as policy and private reasoning capture.
- **Required evidence:** Three-plane trace of structured proposals, feedback, reasons and accepted revisions.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Nexus, UAEP, ToolRuntime and Decision System. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Cross-plane authority conflation; remove new wiring while retaining existing typed boundaries.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-05.02
- **Closure prerequisites:** Entry: qualified W2. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W3-06 — Non-progress detection

- **Outcome:** Detect repeated unproductive plans, tool attempts and absence of criterion progress.
- **Supporting owners and affected mechanisms:** Execution, diagnostics and Cognition.
- **Implementation scope:** Detect repeated unproductive plans, tool attempts and absence of criterion progress; distinguish slow valid work from stagnation.
- **Required outputs:** Controlled stagnation and slow-success traces, attempt budgets and planning overhead measurements.
- **Reuse and prerequisite availability:** W1 verifies existing NexusPlan/validators, typed cognition and W2 slice; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Repeated non-progress triggers bounded permitted alternative or precise stop; slow productive work continues. Negative: Reject endless replanning, identical retries and premature stopping of productive work.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Repeated unproductive strategy detected; bounded alternative or stop
- **Positive oracle:** Repeated non-progress triggers bounded permitted alternative or precise stop; slow productive work continues.
- **Negative oracle:** Reject endless replanning, identical retries and premature stopping of productive work.
- **Required evidence:** Controlled stagnation and slow-success traces, attempt budgets and planning overhead measurements.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Execution, diagnostics and Cognition. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** False stagnation can stop valid work; revert threshold/profile under existing version control.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-03.04, II-OPR-06.13
- **Closure prerequisites:** Entry: qualified W2. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R06 — Agent team collaboration

#### II-W4-01 — Capability-based agent selection

- **Outcome:** Select heterogeneous eligible agent definitions by capability, role, trust, permissions, availability and profile.
- **Supporting owners and affected mechanisms:** Agent assembly, catalog, Governance.
- **Implementation scope:** Select heterogeneous eligible agent definitions by capability, role, trust, permissions, availability and profile.
- **Required outputs:** Selection fixture with catalog candidates, selected roles and rejected alternatives. Chosen/rejected agent or tool candidates respectively with eligibility, selection reason and distinct admission evidence (II-OPR-05.04); combine only at qualification.
- **Reuse and prerequisite availability:** W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Admitted roles jointly cover objective; unavailable or unsuitable agents excluded. Negative: Reject unqualified agent, arbitrary import, treating role as principal or visibility as admission.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Eligible heterogeneous roles selected; unqualified agent refused
- **Positive oracle:** Admitted roles jointly cover objective; unavailable or unsuitable agents excluded.
- **Negative oracle:** Reject unqualified agent, arbitrary import, treating role as principal or visibility as admission.
- **Required evidence:** Selection fixture with catalog candidates, selected roles and rejected alternatives.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Chosen/rejected candidate and actual admission trace for its own domain, correlated to goal/plan.
- **Regression scope:** Agent assembly, catalog, Governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Bad selection creates privilege or competence gaps; retain configured qualified team.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-05.04
- **Closure prerequisites:** Entry: qualified W2 and W3 (conservative integration sequence). All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W4-02 — Delegation and responsibility hierarchy

- **Outcome:** Map delegation to accepted topology, canonical child admission, scope, task and execution identities.
- **Supporting owners and affected mechanisms:** Orchestration, Execution and Governance. ExecutionAuthorityPolicy and Governance, with Execution as admission owner.
- **Implementation scope:** Map delegation to accepted topology, canonical child admission, scope, task and execution identities. Each child request passes the non-disableable configured ExecutionAuthorityPolicy checkpoint before admission; Governance decisions remain separate; default strict strategy when none explicitly configured.
- **Required outputs:** Parent/child admission records and delegation graph with denied cases. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence.
- **Reuse and prerequisite availability:** W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Child receives authority resolved by the configured policy (strict narrowing by default), with bounded budget and causal identity. Negative: Reject direct agent invocation, forged parent, scope or authority propagation outside the resolved authorization. Additional mandatory oracle: Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission. Negative: Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Canonical child admission, scope and identity tests
- **Positive oracle:** Child receives authority resolved by the configured policy (strict narrowing by default), with bounded budget and causal identity. Exercise implicit DefaultStrictAuthorityPolicy (including None versus empty scopes and immediate-parent comparison), allow and deny under configured policy; prove actual ChildAuthorityResolution is causally bound to admission.
- **Negative oracle:** Reject direct agent invocation, forged parent, scope or authority propagation outside the resolved authorization. Reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, and unauthorized effects; do not treat lack of explicit configuration as denial or require new custom strategy.
- **Required evidence:** Parent/child admission records and delegation graph with denied cases.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence.
- **Regression scope:** Orchestration, Execution and Governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Delegation bypass; remove new topology route and preserve canonical child admission.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W2 and W3 (conservative integration sequence). All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W4-03 — SharedTaskContext and artifact cooperation

- **Outcome:** Share permitted artifacts through existing SharedTaskContext and context owners with goal/task/revision provenance.
- **Supporting owners and affected mechanisms:** Context, Memory, evidence and Nexus.
- **Implementation scope:** Share permitted artifacts through existing SharedTaskContext and context owners with goal/task/revision provenance.
- **Required outputs:** Producer/consumer artifact trace and tenant/ACL fixtures.
- **Reuse and prerequisite availability:** W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Authorized downstream agent reads relevant current artifact with provenance. Negative: Reject stale, foreign-tenant or unauthorized reference and mutation of authoritative source.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Scoped artifact reuse without cross-tenant leakage
- **Positive oracle:** Authorized downstream agent reads relevant current artifact with provenance.
- **Negative oracle:** Reject stale, foreign-tenant or unauthorized reference and mutation of authoritative source.
- **Required evidence:** Producer/consumer artifact trace and tenant/ACL fixtures.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Context, Memory, evidence and Nexus. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Leakage or stale artifacts corrupt outcomes; revoke affected sharing and retain scoped stores.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W2 and W3 (conservative integration sequence). All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W4-04 — Typed questions, answers and handoffs

- **Outcome:** Bind typed questions, answers, critique and handoffs to admitted participants, correlation and accepted revision.
- **Supporting owners and affected mechanisms:** Nexus coordination, SharedTaskContext, Governance.
- **Implementation scope:** Bind typed questions, answers, critique and handoffs to admitted participants, correlation and accepted revision.
- **Required outputs:** Message lifecycle and replay/ordering trace with recipient scope checks.
- **Reuse and prerequisite availability:** W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Question/evidence exchange and handoff integrate without direct tool execution. Negative: Reject duplicate/stale/foreign message and permission-bearing message content.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Causal, scoped communication; replay/stale message negative tests
- **Positive oracle:** Question/evidence exchange and handoff integrate without direct tool execution.
- **Negative oracle:** Reject duplicate/stale/foreign message and permission-bearing message content.
- **Required evidence:** Message lifecycle and replay/ordering trace with recipient scope checks.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Nexus coordination, SharedTaskContext, Governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Replay may duplicate work; withdraw unsafe protocol extension and reconcile admitted tasks.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W2 and W3 (conservative integration sequence). All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W4-05 — Conflict and disagreement resolution

- **Outcome:** Use Decision Deliberation and Verification to reconcile competing admissible evidence, preserving disagreement and evidence.
- **Supporting owners and affected mechanisms:** Decision System, evidence and domain acceptance.
- **Implementation scope:** Use Decision Deliberation and Verification to reconcile competing admissible evidence, preserving disagreement and evidence.
- **Required outputs:** Conflict fixture, adjudication record, final accepted or unresolved verdict.
- **Reuse and prerequisite availability:** W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Correct resolution or precise escalation when evidence cannot justify selection. Negative: Reject convenient majority vote without proof and suppressing contrary evidence.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Conflicting evidence resolved or explicitly escalated
- **Positive oracle:** Correct resolution or precise escalation when evidence cannot justify selection.
- **Negative oracle:** Reject convenient majority vote without proof and suppressing contrary evidence.
- **Required evidence:** Conflict fixture, adjudication record, final accepted or unresolved verdict.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Decision System, evidence and domain acceptance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** False consensus; retain all competing artifacts and revert unqualified evaluator strategy.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-06.09
- **Closure prerequisites:** Entry: qualified W2 and W3 (conservative integration sequence). All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W4-06 — Dynamic team replacement

- **Outcome:** Replace failed or unavailable role with qualified alternative through existing assembly and topology authority.
- **Supporting owners and affected mechanisms:** Assembly, Orchestration, Execution lifecycle.
- **Implementation scope:** Replace failed or unavailable role with qualified alternative through existing assembly and topology authority; settle old assignment.
- **Required outputs:** Failure and replacement trace, unchanged scope and attempt ownership receipts.
- **Reuse and prerequisite availability:** W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Replacement completes required work without concurrent duplicate execution. Negative: Reject unauthorized replacement, stale assignment and loss of valid artifacts.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Qualified substitute, unchanged authority, no duplicate running work
- **Positive oracle:** Replacement completes required work without concurrent duplicate execution.
- **Negative oracle:** Reject unauthorized replacement, stale assignment and loss of valid artifacts.
- **Required evidence:** Failure and replacement trace, unchanged scope and attempt ownership receipts.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Assembly, Orchestration, Execution lifecycle. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Duplicate active agent effects; cancel or reconcile prior assignment before replacement.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-06.04
- **Closure prerequisites:** Entry: qualified W2 and W3 (conservative integration sequence). All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W4-07 — Local blocker isolation and safe parallelism

- **Outcome:** Isolate blocked branches and schedule independent work with bounded fan-out/fan-in, cancellation, dependency and existing aggregate limits.
- **Supporting owners and affected mechanisms:** Nexus, Execution, capacity and existing budget mechanisms. Budget as canonical accounting and enforcement owner; Execution coordinates; Capacity and AW retain scoped envelopes.
- **Implementation scope:** Isolate blocked branches and schedule independent work with bounded fan-out/fan-in, cancellation, dependency and existing aggregate limits. Reuse canonical Budget subsystem for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation; Execution coordinates, Capacity owns infrastructure admission and AW owns worker envelope.
- **Required outputs:** Concurrent graph traces, independent completion, cancellation and parent allocation observations; communication overhead and duplicate-work measurement. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Reuse and prerequisite availability:** W1 verifies catalog, assembly, topology, context, decision and minimum aggregate resource controls; W3 revision proof precedes W4; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Unrelated branch continues, dependent branch waits, shared limits remain enforced and results merge by criteria. Negative: Reject dependency violation, unbounded fan-out, starvation, leaked reservations and duplicate merge effects. Additional mandatory oracle: Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative: Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Unrelated work continues; dependencies, cancellation and aggregate limits respected
- **Positive oracle:** Unrelated branch continues, dependent branch waits, shared limits remain enforced and results merge by criteria. Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope.
- **Negative oracle:** Reject dependency violation, unbounded fan-out, starvation, leaked reservations and duplicate merge effects. Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting.
- **Required evidence:** Concurrent graph traces, independent completion, cancellation and parent allocation observations; communication overhead and duplicate-work measurement.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Regression scope:** Nexus, Execution, capacity and existing budget mechanisms. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Race and overcommit; revert affected scheduling policy and drain/reconcile admitted work safely.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-02.03, II-OPR-03.05, II-OPR-03.13, II-OPR-04.07
- **Closure prerequisites:** Entry: qualified W2 and W3 (conservative integration sequence). All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R07 — Tools, context, model routing and resource budgets

#### II-W5-01 — Tool selection quality

- **Outcome:** Rank goal-relevant permitted tools using qualified catalog/profile criteria and existing tool cognition.
- **Supporting owners and affected mechanisms:** Tools, skills, MCP, catalog and Governance.
- **Implementation scope:** Rank goal-relevant permitted tools using qualified catalog/profile criteria and existing tool cognition.
- **Required outputs:** Adjudicated selection trials with distractors, refusal and abstention counts. Chosen/rejected agent or tool candidates respectively with eligibility, selection reason and distinct admission evidence (II-OPR-05.04); combine only at qualification.
- **Reuse and prerequisite availability:** W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Appropriate permitted tool or justified abstention selected, measured against locked rubric. Negative: Reject unauthorized tool selection as executable, invalid modality and hidden vendor choice.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Accuracy and permitted-candidate measurements
- **Positive oracle:** Appropriate permitted tool or justified abstention selected, measured against locked rubric.
- **Negative oracle:** Reject unauthorized tool selection as executable, invalid modality and hidden vendor choice.
- **Required evidence:** Adjudicated selection trials with distractors, refusal and abstention counts.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Chosen/rejected candidate and actual admission trace for its own domain, correlated to goal/plan. Canonical model/tool invocation counts for the relevant domain, including retry/repair/verification, with workload denominator; II-OPR-03.11.
- **Regression scope:** Tools, skills, MCP, catalog and Governance. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Selection bias can enable unsafe tools; retain qualified selector configuration.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-06.11, II-OPR-03.11, II-OPR-05.04
- **Closure prerequisites:** Entry: GATE-II-CORE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W5-02 — Intelligent tool operation composition

- **Outcome:** Compose dependency-valid tool sequences and safe batches with preconditions, deadlines, idempotency and individual admission.
- **Supporting owners and affected mechanisms:** ToolRuntime, UAEP and effect lifecycle.
- **Implementation scope:** Compose dependency-valid tool sequences and safe batches with preconditions, deadlines, idempotency and individual admission.
- **Required outputs:** Sequence graph, per-invocation receipts and bounded concurrency trace.
- **Reuse and prerequisite availability:** W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Independent calls may run in parallel; dependent effects wait for validated inputs. Negative: Reject forbidden operation hidden in batch, unsafe parallel effects and invalid argument propagation.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Dependency-valid, bounded sequences and batches
- **Positive oracle:** Independent calls may run in parallel; dependent effects wait for validated inputs.
- **Negative oracle:** Reject forbidden operation hidden in batch, unsafe parallel effects and invalid argument propagation.
- **Required evidence:** Sequence graph, per-invocation receipts and bounded concurrency trace.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Canonical model/tool invocation counts for the relevant domain, including retry/repair/verification, with workload denominator; II-OPR-03.11.
- **Regression scope:** ToolRuntime, UAEP and effect lifecycle. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Batch partial failure may obscure effects; settle individual receipts and revert composition policy.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-03.11
- **Closure prerequisites:** Entry: GATE-II-CORE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W5-03 — Result verification and alternatives

- **Outcome:** Verify results with schema, deterministic invariants, sources or receipts.
- **Supporting owners and affected mechanisms:** Tools, ERL and Decision Verification.
- **Implementation scope:** Verify results with schema, deterministic invariants, sources or receipts; choose independently permitted alternatives on recoverable failure.
- **Required outputs:** Malformed-result fixtures, validation decisions and alternative invocation receipts.
- **Reuse and prerequisite availability:** W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Bad output rejected, permitted alternative produces oracle-valid result. Negative: Reject fabricated success, blind retry of unknown external effect and unauthorized fallback.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Incorrect results rejected; permitted alternative recovers
- **Positive oracle:** Bad output rejected, permitted alternative produces oracle-valid result.
- **Negative oracle:** Reject fabricated success, blind retry of unknown external effect and unauthorized fallback.
- **Required evidence:** Malformed-result fixtures, validation decisions and alternative invocation receipts.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Canonical model/tool invocation counts for the relevant domain, including retry/repair/verification, with workload denominator; II-OPR-03.11.
- **Regression scope:** Tools, ERL and Decision Verification. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** False result acceptance propagates downstream; fail closed and restore prior validator.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-06.08, II-OPR-03.11
- **Closure prerequisites:** Entry: GATE-II-CORE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W5-04 — Dynamic context distribution

- **Outcome:** Distribute goal and task context per agent with scoped retrieval, references, freshness and token constraints.
- **Supporting owners and affected mechanisms:** Context Engineering, UCL, Memory and RAG.
- **Implementation scope:** Distribute goal and task context per agent with scoped retrieval, references, freshness and token constraints.
- **Required outputs:** Context assembly manifests and scoped retrieval/denial traces.
- **Reuse and prerequisite availability:** W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Relevant required evidence available to each role without unnecessary sensitive data. Negative: Reject foreign tenant, stale references, untrusted instructions as authority and over-budget context.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Relevant, scoped per-agent context and references
- **Positive oracle:** Relevant required evidence available to each role without unnecessary sensitive data.
- **Negative oracle:** Reject foreign tenant, stale references, untrusted instructions as authority and over-budget context.
- **Required evidence:** Context assembly manifests and scoped retrieval/denial traces.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Context Engineering, UCL, Memory and RAG. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Context leakage or loss; revert assembly policy and preserve original source records.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.04
- **Closure prerequisites:** Entry: GATE-II-CORE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W5-05 — Evidence-preserving compaction

- **Outcome:** Compact working context using existing owners while preserving provenance, criterion evidence, uncertainty and required references.
- **Supporting owners and affected mechanisms:** UCL, Memory and evidence retention.
- **Implementation scope:** Compact working context using existing owners while preserving provenance, criterion evidence, uncertainty and required references.
- **Required outputs:** Matched compact/uncompacted trials, token counts, source recovery and oracle comparisons.
- **Reuse and prerequisite availability:** W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Token use decreases within locked quality bound; necessary evidence remains recoverable. Negative: Reject lossy summary replacing authoritative facts or removing mandatory contradictory evidence.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Lower token cost without required evidence loss
- **Positive oracle:** Token use decreases within locked quality bound; necessary evidence remains recoverable.
- **Negative oracle:** Reject lossy summary replacing authoritative facts or removing mandatory contradictory evidence.
- **Required evidence:** Matched compact/uncompacted trials, token counts, source recovery and oracle comparisons.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** UCL, Memory and evidence retention. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Silent evidence loss; retain originals, disable unqualified compaction profile.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-03.10
- **Closure prerequisites:** Entry: GATE-II-CORE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W5-06 — Task-appropriate model routing

- **Outcome:** Route models by eligible profile, task complexity, quality, availability and cost.
- **Supporting owners and affected mechanisms:** LLM adapters, routing, AHI and policy.
- **Implementation scope:** Route models by eligible profile, task complexity, quality, availability and cost; prove replaceability without hidden fallback.
- **Required outputs:** Profile-matched trials, routing decisions, quota/failure traces and cost-quality comparison.
- **Reuse and prerequisite availability:** W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Permitted alternate profile meets declared quality; deterministic path unaffected by unavailable model when applicable. Negative: Reject hardcoded vendor, unqualified fallback or silent permission expansion.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Profile-driven model selection; replaceability and cost/quality evidence
- **Positive oracle:** Permitted alternate profile meets declared quality; deterministic path unaffected by unavailable model when applicable.
- **Negative oracle:** Reject hardcoded vendor, unqualified fallback or silent permission expansion.
- **Required evidence:** Profile-matched trials, routing decisions, quota/failure traces and cost-quality comparison.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Canonical model/tool invocation counts for the relevant domain, including retry/repair/verification, with workload denominator; II-OPR-03.11.
- **Regression scope:** LLM adapters, routing, AHI and policy. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Routing may change cost or accuracy; roll back versioned profile.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-03.11, II-OPR-06.01
- **Closure prerequisites:** Entry: GATE-II-CORE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W5-07 — Aggregate cost and execution budget

- **Outcome:** Enforce shared parent cost/time/token/attempt allocations across concurrent children.
- **Supporting owners and affected mechanisms:** Execution, capacity, AW budgets and accounting. Budget as canonical accounting and enforcement owner; Execution coordinates; Capacity and AW retain scoped envelopes.
- **Implementation scope:** Enforce shared parent cost/time/token/attempt allocations across concurrent children; reserve, settle and reconcile through existing owners. Reuse canonical Budget subsystem for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation; Execution coordinates, Capacity owns infrastructure admission and AW owns worker envelope.
- **Required outputs:** Concurrent ledger traces, reservations and actuals, failure/cancel/deadline and restart cases. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Reuse and prerequisite availability:** W1 verifies tool/runtime, UCL, Memory, routing and aggregate accounting paths; qualified W3/W4 contracts; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Conservation holds; unused allocation releases once; no work beyond remaining budget or deadline. Negative: Reject double release, race overcommit, counter reset on delegation and late work after cancellation. Additional mandatory oracle: Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative: Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Concurrent reservations enforce parent limits and deadlines
- **Positive oracle:** Conservation holds; unused allocation releases once; no work beyond remaining budget or deadline. Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope.
- **Negative oracle:** Reject double release, race overcommit, counter reset on delegation and late work after cancellation. Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting.
- **Required evidence:** Concurrent ledger traces, reservations and actuals, failure/cancel/deadline and restart cases.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Regression scope:** Execution, capacity, AW budgets and accounting. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Accounting inconsistency can overspend; deny new reservations, reconcile ledger and restore safe policy.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-03.12, II-OPR-04.12, II-OPR-05.08, II-OPR-06.12
- **Closure prerequisites:** Entry: GATE-II-CORE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R08 — Recovery, verification and stop discipline

#### II-W6-01 — Common obstacle classification

- **Outcome:** Map all II-OPR-06 failure classes to typed existing owner signals.
- **Supporting owners and affected mechanisms:** ERL, Self-Healing, tools, diagnostics and Execution.
- **Implementation scope:** Map all II-OPR-06 failure classes to typed existing owner signals; distinguish uncertainty, transient and terminal outcomes.
- **Required outputs:** Failure taxonomy crosswalk, fault fixtures and classification traces.
- **Reuse and prerequisite availability:** W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Every injected failure has correct owner, recoverability and uncertainty disposition. Negative: Reject classifying unknown effect as safe retry or policy denial as transient fault.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Map existing typed failures; distinguish unknown effects
- **Positive oracle:** Every injected failure has correct owner, recoverability and uncertainty disposition.
- **Negative oracle:** Reject classifying unknown effect as safe retry or policy denial as transient fault.
- **Required evidence:** Failure taxonomy crosswalk, fault fixtures and classification traces.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** ERL, Self-Healing, tools, diagnostics and Execution. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Misclassification triggers unsafe action; default to safe typed stop and revert mapping.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-05.05
- **Closure prerequisites:** Entry: qualified W5 and applicable earlier mechanisms. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W6-02 — Recovery strategy selection

- **Outcome:** Select authorized recovery strategies by failure class, remaining budget, effect uncertainty and prerequisites.
- **Supporting owners and affected mechanisms:** ERL, Self-Healing, Governance and Execution.
- **Implementation scope:** Select authorized recovery strategies by failure class, remaining budget, effect uncertainty and prerequisites.
- **Required outputs:** Recovery decision records, candidate alternatives, reconciliation receipts and denied cases.
- **Reuse and prerequisite availability:** W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Permitted recoverable obstacle resolved; uncertain effects reconciled before new effect. Negative: Reject privilege laundering, identical retry amplification and compensation without authority.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Authorized alternatives selected; denial stays denied
- **Positive oracle:** Permitted recoverable obstacle resolved; uncertain effects reconciled before new effect.
- **Negative oracle:** Reject privilege laundering, identical retry amplification and compensation without authority.
- **Required evidence:** Recovery decision records, candidate alternatives, reconciliation receipts and denied cases.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** ERL, Self-Healing, Governance and Execution. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Recovery may duplicate external effects; stop, reconcile and withdraw unsafe strategy.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-04.13, II-OPR-06.10
- **Closure prerequisites:** Entry: qualified W5 and applicable earlier mechanisms. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W6-03 — Local work correction

- **Outcome:** Repair failed local step while retaining unaffected accepted outputs and effect history.
- **Supporting owners and affected mechanisms:** UAEP, Execution, verification and persistence. UER and Reliability retry identity contracts.
- **Implementation scope:** Repair failed local step while retaining unaffected accepted outputs and effect history; re-admit changed operations. Local provider/tool/step or same-logical-Execution retry preserves canonical identity; whole-Run retry alone creates a new Attempt and new Execution instances under UER policy. Pause/resume and redelivery preserve identity.
- **Required outputs:** Before/after task evidence, unaffected artifact identities and local retry metadata/events or execution retry generation receipts with preserved Task/Run/Attempt/Execution identity. Before/after identity tuples, retry metadata, effect reconciliation and unchanged unaffected artifacts; whole-Run retry contrast under authorized policy.
- **Reuse and prerequisite availability:** W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Recoverable step corrected without rerunning independent verified work. Negative: Reject reuse of invalidated output or re-execution of settled side effect. Additional mandatory oracle: Correct local step with unchanged Task/Run/Attempt/Execution IDs and retained unaffected work; record local retry metadata or execution retry generation. Negative: Reject minting new AttemptId or ExecutionId for local retry, duplicate unaffected work, or repetition of uncertain effects without reconciliation.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Repair failed step without repeating unrelated work
- **Positive oracle:** Recoverable step corrected without rerunning independent verified work. Correct local step with unchanged Task/Run/Attempt/Execution IDs and retained unaffected work; record local retry metadata or execution retry generation.
- **Negative oracle:** Reject reuse of invalidated output or re-execution of settled side effect. Reject minting new AttemptId or ExecutionId for local retry, duplicate unaffected work, or repetition of uncertain effects without reconciliation.
- **Required evidence:** Before/after task evidence, unaffected artifact identities and local retry metadata/events or execution retry generation receipts with preserved Task/Run/Attempt/Execution identity.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Before/after identity tuples, retry metadata, effect reconciliation and unchanged unaffected artifacts; whole-Run retry contrast under authorized policy.
- **Regression scope:** UAEP, Execution, verification and persistence. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Local correction can corrupt valid state; restore prior valid artifacts and reconcile attempts.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W5 and applicable earlier mechanisms. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W6-04 — Global strategy revision

- **Outcome:** Revise global strategy when design assumption fails using accepted plan revision semantics and evidence invalidation.
- **Supporting owners and affected mechanisms:** Cognition, Orchestration, W3 revision contracts.
- **Implementation scope:** Revise global strategy when design assumption fails using accepted plan revision semantics and evidence invalidation.
- **Required outputs:** Original assumption, revised graph, dependency and authority checks, oracle results.
- **Reuse and prerequisite availability:** W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: New strategy resolves original goal, preserves unaffected work and re-verifies invalidated evidence. Negative: Reject changing business objective, bypassing admission or stale revision overwrite.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Replan after design defect; invalidate affected evidence
- **Positive oracle:** New strategy resolves original goal, preserves unaffected work and re-verifies invalidated evidence.
- **Negative oracle:** Reject changing business objective, bypassing admission or stale revision overwrite.
- **Required evidence:** Original assumption, revised graph, dependency and authority checks, oracle results.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Cognition, Orchestration, W3 revision contracts. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Global replan may destabilize active work; settle affected nodes and retain prior accepted revision where safe.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W5 and applicable earlier mechanisms. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W6-05 — Independent branch continuation

- **Outcome:** Continue eligible independent work during local obstruction.
- **Supporting owners and affected mechanisms:** Nexus, Execution and W4 parallelism.
- **Implementation scope:** Continue eligible independent work during local obstruction; represent wait/dependency, deadline, and cancellation in canonical lifecycle.
- **Required outputs:** Faulted branch trace with independent completions and blocked dependent nodes.
- **Reuse and prerequisite availability:** W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Independent branches progress within budget; dependent work resumes only after valid prerequisite. Negative: Reject fail-fast blanket stop where safe independent work exists, or execution before prerequisites.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Local blocker does not stop eligible independent tasks
- **Positive oracle:** Independent branches progress within budget; dependent work resumes only after valid prerequisite.
- **Negative oracle:** Reject fail-fast blanket stop where safe independent work exists, or execution before prerequisites.
- **Required evidence:** Faulted branch trace with independent completions and blocked dependent nodes.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Nexus, Execution and W4 parallelism. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Partial completion may be misreported; preserve explicit incomplete outcome and stop unsafe scheduling.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W5 and applicable earlier mechanisms. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W6-06 — Goal completeness verification

- **Outcome:** Evaluate completeness of accepted goal by criterion, artifact validity, domain oracle and current plan revision.
- **Supporting owners and affected mechanisms:** Decision Verification, proof receipts and product-domain criteria.
- **Implementation scope:** Evaluate completeness of accepted goal by criterion, artifact validity, domain oracle and current plan revision.
- **Required outputs:** Criterion-to-evidence matrix with pass/fail/incomplete and provenance.
- **Reuse and prerequisite availability:** W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Every mandatory criterion is supported by current valid evidence before success. Negative: Reject stale, missing, fabricated or incompatible evidence and weakened acceptance criteria.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** All required criteria mapped to valid current evidence
- **Positive oracle:** Every mandatory criterion is supported by current valid evidence before success.
- **Negative oracle:** Reject stale, missing, fabricated or incompatible evidence and weakened acceptance criteria.
- **Required evidence:** Criterion-to-evidence matrix with pass/fail/incomplete and provenance.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Decision Verification, proof receipts and product-domain criteria. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** False success; invalidate incorrect verdict, preserve raw facts and reverify.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.02, II-OPR-01.11
- **Closure prerequisites:** Entry: qualified W5 and applicable earlier mechanisms. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W6-07 — Independent outcome evaluation

- **Outcome:** Use independent evaluator strategy and deterministic checks where feasible, with blind rubric and adjudication.
- **Supporting owners and affected mechanisms:** Decision Verification, Decision Deliberation and evaluation controls.
- **Implementation scope:** Use independent evaluator strategy and deterministic checks where feasible, with blind rubric and adjudication.
- **Required outputs:** Positive and deceptive-output trials, evaluator identities, disagreements and oracle verdicts.
- **Reuse and prerequisite availability:** W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Plausible false success rejected; independent result assessment separated from executor and formal certification. Negative: Reject executor self-assessment as proof, evaluator authority grants and fabricated receipts.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** False-positive success and fabricated evidence refused
- **Positive oracle:** Plausible false success rejected; independent result assessment separated from executor and formal certification.
- **Negative oracle:** Reject executor self-assessment as proof, evaluator authority grants and fabricated receipts.
- **Required evidence:** Positive and deceptive-output trials, evaluator identities, disagreements and oracle verdicts.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Decision Verification, Decision Deliberation and evaluation controls. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Evaluator bias may promote bad outcomes; revoke evaluator profile and independently replay.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W5 and applicable earlier mechanisms. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W6-08 — Controlled stop and escalation

- **Outcome:** Implement explicit bounded stop, wait, cancellation and reserved escalation using canonical owners.
- **Supporting owners and affected mechanisms:** Execution lifecycle, Governance, recovery and AW. Diagnostics and ERI (read-only interpretation).
- **Implementation scope:** Implement explicit bounded stop, wait, cancellation and reserved escalation using canonical owners; expose genuine blockers. Use Diagnostics/ERI read-only interpretation and canonical records for supported diagnostic replay, not execution control.
- **Required outputs:** Terminal/wait disposition traces, reason, budget, resume trigger and authority evidence. Diagnostic reconstruction trace, read-only boundary checks and unsupported-mode limitations.
- **Reuse and prerequisite availability:** W1 verifies ERL, Self-Healing, Decision Verification and canonical lifecycle paths; qualified W2–W5; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Correct safe stop for impossible/denied/exhausted goal; feasible authorized alternatives attempted first. Negative: Reject indefinite wait without trigger/deadline, budget reset and false success on escalation. Additional mandatory oracle: Reconstruct causal chain, cause and disposition from canonical evidence; declare unsupported replay. Negative: Reject replay changing lifecycle or granting authority.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Genuine exhaustion, cancellation, wait and reserved decision paths reconstructable
- **Positive oracle:** Correct safe stop for impossible/denied/exhausted goal; feasible authorized alternatives attempted first. Reconstruct causal chain, cause and disposition from canonical evidence; declare unsupported replay.
- **Negative oracle:** Reject indefinite wait without trigger/deadline, budget reset and false success on escalation. Reject replay changing lifecycle or granting authority.
- **Required evidence:** Terminal/wait disposition traces, reason, budget, resume trigger and authority evidence.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Diagnostic reconstruction trace, read-only boundary checks and unsupported-mode limitations.
- **Regression scope:** Execution lifecycle, Governance, recovery and AW. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Wrong terminalization may lose work; preserve checkpoints and use authorized resume only.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-05.10
- **Closure prerequisites:** Entry: qualified W5 and applicable earlier mechanisms. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R09 — Governed adaptation and experience

#### II-W7-01 — Feed verified outcomes into AHI

- **Outcome:** Feed verified scoped outcomes and canonical telemetry into AHI proposal inputs without new evidence authority.
- **Supporting owners and affected mechanisms:** AHI, ERI, proof receipts and Observability.
- **Implementation scope:** Feed verified scoped outcomes and canonical telemetry into AHI proposal inputs without new evidence authority.
- **Required outputs:** Signal mapping, provenance, scope and accepted/rejected input examples.
- **Reuse and prerequisite availability:** W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Verified facts become advisory adaptation evidence, no direct runtime change. Negative: Reject unverified outcome, cross-tenant signal or event as promotion permission.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Scoped canonical signals and outcome references
- **Positive oracle:** Verified facts become advisory adaptation evidence, no direct runtime change.
- **Negative oracle:** Reject unverified outcome, cross-tenant signal or event as promotion permission.
- **Required evidence:** Signal mapping, provenance, scope and accepted/rejected input examples.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** AHI, ERI, proof receipts and Observability. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Bad signals poison adaptation; disconnect unqualified feed and retain raw evidence.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W6 and required telemetry. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W7-02 — Identify successful strategy patterns

- **Outcome:** Derive successful strategy patterns from validated outcomes with conditions, failure modes, provenance and retention.
- **Supporting owners and affected mechanisms:** AHI, Self-Healing and Memory.
- **Implementation scope:** Derive successful strategy patterns from validated outcomes with conditions, failure modes, provenance and retention.
- **Required outputs:** Pattern records and validation trials with counterexamples.
- **Reuse and prerequisite availability:** W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Pattern predicts applicable strategy within declared conditions, stored by existing owner. Negative: Reject unsupported generalization, duplicate store and secret retention.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Validated patterns and conditions, no competing store
- **Positive oracle:** Pattern predicts applicable strategy within declared conditions, stored by existing owner.
- **Negative oracle:** Reject unsupported generalization, duplicate store and secret retention.
- **Required evidence:** Pattern records and validation trials with counterexamples.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** AHI, Self-Healing and Memory. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Overfitting or poisoning; revoke suspect pattern versions and preserve evidence.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W6 and required telemetry. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W7-03 — Experience reuse in future executions

- **Outcome:** Retrieve scoped validated experience for future planning.
- **Supporting owners and affected mechanisms:** Memory, Cognition, AHI and retention rules.
- **Implementation scope:** Retrieve scoped validated experience for future planning; compare enabled/disabled arms with fresh tasks.
- **Required outputs:** Randomized comparable trials, retrieval provenance, quality/cost and freshness measurements.
- **Reuse and prerequisite availability:** W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Relevant experience measurably improves declared outcomes without leakage or authority transfer. Negative: Reject stale/poisoned experience, cross-tenant retrieval and held-out contamination. Verify MP §9 final-population isolation from experience, tuning and adaptation; no final W9 task-level feedback.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Relevant retrieval with freshness, provenance and isolation
- **Positive oracle:** Relevant experience measurably improves declared outcomes without leakage or authority transfer.
- **Negative oracle:** Reject stale/poisoned experience, cross-tenant retrieval and held-out contamination.
- **Required evidence:** Randomized comparable trials, retrieval provenance, quality/cost and freshness measurements.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Memory, Cognition, AHI and retention rules. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Experience can regress other consumers; disable affected retrieval profile and purge per policy.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-06.16, II-OPR-07.06
- **Closure prerequisites:** Entry: qualified W6 and required telemetry. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W7-04 — Model/tool optimization recommendations

- **Outcome:** Recommend model/tool strategy changes from verified metrics.
- **Supporting owners and affected mechanisms:** AHI, routing, ToolRuntime and evaluation.
- **Implementation scope:** Recommend model/tool strategy changes from verified metrics; compare quality and full cost under matched conditions.
- **Required outputs:** Versioned proposals and independent recommendation evaluation including failures.
- **Reuse and prerequisite availability:** W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Recommendation offers measured benefit within locked quality and policy limits. Negative: Reject unqualified provider, cost-only optimization and direct production changes.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Measurable recommendation quality and cost/benefit
- **Positive oracle:** Recommendation offers measured benefit within locked quality and policy limits.
- **Negative oracle:** Reject unqualified provider, cost-only optimization and direct production changes.
- **Required evidence:** Versioned proposals and independent recommendation evaluation including failures.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** AHI, routing, ToolRuntime and evaluation. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Optimization may shift quality or cost; keep existing profile until authorized qualification.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-07.08
- **Closure prerequisites:** Entry: qualified W6 and required telemetry. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W7-05 — Durable governance of adaptation decisions

- **Outcome:** Preserve proposal, approval, profile revision and rollback identity across restart using existing governance/storage owners.
- **Supporting owners and affected mechanisms:** AHI, Governance, persistence and audit.
- **Implementation scope:** Preserve proposal, approval, profile revision and rollback identity across restart using existing governance/storage owners.
- **Required outputs:** Durable approval and restart records, rejected stale or unauthorized proposal cases.
- **Reuse and prerequisite availability:** W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Authorized approval survives restart and binds exact proposal/version; rollback remains possible. Negative: Reject in-memory-only proof for claimed durable scope, forged approval and replayed promotion.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Approval, proposal, version and rollback survive restart in qualified scope
- **Positive oracle:** Authorized approval survives restart and binds exact proposal/version; rollback remains possible.
- **Negative oracle:** Reject in-memory-only proof for claimed durable scope, forged approval and replayed promotion.
- **Required evidence:** Durable approval and restart records, rejected stale or unauthorized proposal cases.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** AHI, Governance, persistence and audit. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Lost approval or wrong profile may change production; fail closed and restore accepted version.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: qualified W6 and required telemetry. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W7-06 — Controlled experiments, promotion and rollback

- **Outcome:** Evaluate scoped shadow/canary experiments, independent approval, versioned promotion and rollback through AHI owners.
- **Supporting owners and affected mechanisms:** AHI, EVOL-X, compatibility and observability.
- **Implementation scope:** Evaluate scoped shadow/canary experiments, independent approval, versioned promotion and rollback through AHI owners.
- **Required outputs:** Controlled experiment results, promotion authority and induced-regression rollback trace.
- **Reuse and prerequisite availability:** W1 verifies AHI, Memory, telemetry, experimentation and existing approval storage; qualified W6; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Only qualified approved change applies; failed experiment restores prior accepted behavior. Negative: Reject silent production mutation, contaminated held-out set and promotion after failed quality gate. Verify MP §9 final-population isolation from experience, tuning and adaptation; no final W9 task-level feedback.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Shadow/canary evaluation, reject unauthorized promotion, rollback proven
- **Positive oracle:** Only qualified approved change applies; failed experiment restores prior accepted behavior.
- **Negative oracle:** Reject silent production mutation, contaminated held-out set and promotion after failed quality gate.
- **Required evidence:** Controlled experiment results, promotion authority and induced-regression rollback trace.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** AHI, EVOL-X, compatibility and observability. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Experiment can destabilize multiple consumers; isolate rollout and roll back canonical profile.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-02.05, II-OPR-07.05, II-OPR-07.07
- **Closure prerequisites:** Entry: qualified W6 and required telemetry. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R10 — Enterprise scale, isolation, security and consumer integration

#### II-W8-01 — Resolve process-local parallelism limitations

- **Outcome:** Qualify actual distributed execution topology, independent workers, bounded fan-out, admission, queue and overload behavior under declared profiles.
- **Supporting owners and affected mechanisms:** Capacity, scheduling, Execution, observability and W4/W5 limits.
- **Implementation scope:** Qualify actual distributed execution topology, independent workers, bounded fan-out, admission, queue and overload behavior under declared profiles.
- **Required outputs:** Infrastructure manifest, worker/claim traces, load curves, saturation and latency data; fairness and backpressure trials.
- **Reuse and prerequisite availability:** W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Scaling and mixed-consumer load meet locked envelope; eligible work is not starved and overload is contained. Negative: Reject process-local parallelism as distributed proof, unbounded queues, starvation and fabricated throughput.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Declared distribution topology and real bounded parallelism proof
- **Positive oracle:** Scaling and mixed-consumer load meet locked envelope; eligible work is not starved and overload is contained.
- **Negative oracle:** Reject process-local parallelism as distributed proof, unbounded queues, starvation and fabricated throughput.
- **Required evidence:** Infrastructure manifest, worker/claim traces, load curves, saturation and latency data; fairness and backpressure trials.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Capacity, scheduling, Execution, observability and W4/W5 limits. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Distributed bottleneck or cascade; reduce admitted load, restore prior capacity profile and reconcile claims.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-03.03, II-OPR-03.06, II-OPR-03.09, II-OPR-03.14, II-OPR-04.01, II-OPR-04.02, II-OPR-04.03, II-OPR-04.07, II-OPR-04.08, II-OPR-04.09, II-OPR-04.11, II-OPR-04.14, II-OPR-05.06, II-OPR-05.07, II-OPR-05.11, II-OPR-06.15
- **Closure prerequisites:** Entry: GATE-II-ADAPTIVE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W8-02 — Distributed budget enforcement

- **Outcome:** Qualify distributed aggregate budgets across workers, contention, provider quotas, cancellation and process failure.
- **Supporting owners and affected mechanisms:** W5-07, capacity, persistence and ERL. Budget as canonical accounting and enforcement owner; Execution coordinates; Capacity and AW retain scoped envelopes.
- **Implementation scope:** Qualify distributed aggregate budgets across workers, contention, provider quotas, cancellation and process failure. Reuse canonical Budget subsystem for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation; Execution coordinates, Capacity owns infrastructure admission and AW owns worker envelope.
- **Required outputs:** Cross-worker reservation/settlement traces and retry/load measurements. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Reuse and prerequisite availability:** W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Parent limits conserved across concurrent workers and recovery, quota pressure handled without amplification. Negative: Reject double debit/release, overcommit, counter reset and late work after cancellation. Additional mandatory oracle: Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope. Negative: Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Aggregate accounting across workers, failure and cancellation
- **Positive oracle:** Parent limits conserved across concurrent workers and recovery, quota pressure handled without amplification. Required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope.
- **Negative oracle:** Reject double debit/release, overcommit, counter reset and late work after cancellation. Reject admission without bounded reservation, competing ledger or inconsistent worker/context counters used as canonical accounting.
- **Required evidence:** Cross-worker reservation/settlement traces and retry/load measurements.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- **Regression scope:** W5-07, capacity, persistence and ERL. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Distributed accounting split-brain; deny admission, reconcile and rollback scoped change.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.07, II-OPR-04.04, II-OPR-04.10, II-OPR-04.12, II-OPR-04.13, II-OPR-06.12, II-OPR-06.14
- **Closure prerequisites:** Entry: GATE-II-ADAPTIVE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W8-03 — Recovery after process loss

- **Outcome:** Inject worker/process loss, duplicate delivery, uncertain external effect and claim loss under load.
- **Supporting owners and affected mechanisms:** Persistence, ERL, Execution and Proof Receipts.
- **Implementation scope:** Inject worker/process loss, duplicate delivery, uncertain external effect and claim loss under load; prove durable resume and fencing.
- **Required outputs:** Restart, claim, checkpoint, reconciliation and effect receipt records across processes.
- **Reuse and prerequisite availability:** W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Same logical goal resumes; no duplicate external effect and independent work continues. Negative: Reject stale owner, missing checkpoint success, blind repeat and orphaned claim.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Restart, duplicate delivery, claim loss, no duplicate external effects
- **Positive oracle:** Same logical goal resumes; no duplicate external effect and independent work continues.
- **Negative oracle:** Reject stale owner, missing checkpoint success, blind repeat and orphaned claim.
- **Required evidence:** Restart, claim, checkpoint, reconciliation and effect receipt records across processes.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Persistence, ERL, Execution and Proof Receipts. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Lost ownership can repeat effects; isolate failed worker, reconcile and restore qualified recovery path.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.10, II-OPR-03.15, II-OPR-06.05, II-OPR-06.06, II-OPR-06.07, II-OPR-06.10
- **Closure prerequisites:** Entry: GATE-II-ADAPTIVE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W8-04 — Tenant isolation in cooperation

- **Outcome:** Exercise tenant and principal isolation across goal, child, context, message, artifact, tool, evidence and experience paths under mixed load.
- **Supporting owners and affected mechanisms:** Security, Governance, context, W4/W5/W7 and capacity.
- **Implementation scope:** Exercise tenant and principal isolation across goal, child, context, message, artifact, tool, evidence and experience paths under mixed load.
- **Required outputs:** Cross-tenant negative matrix and per-tenant resource/trace observations.
- **Reuse and prerequisite availability:** W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Authorized tenants remain isolated; overload in one does not destabilize others within envelope. Negative: Reject cross-tenant data, authority, experience or telemetry access and unbounded noisy-neighbor impact.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Cross-tenant negative tests across all new paths
- **Positive oracle:** Authorized tenants remain isolated; overload in one does not destabilize others within envelope.
- **Negative oracle:** Reject cross-tenant data, authority, experience or telemetry access and unbounded noisy-neighbor impact.
- **Required evidence:** Cross-tenant negative matrix and per-tenant resource/trace observations.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Security, Governance, context, W4/W5/W7 and capacity. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Data leakage or noisy-neighbor collapse; fail closed, isolate affected workload and preserve incident evidence.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.03, II-OPR-04.05, II-OPR-04.06, II-OPR-06.17, II-OPR-07.06
- **Closure prerequisites:** Entry: GATE-II-ADAPTIVE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W8-05 — Adversarial and security qualification

- **Outcome:** Adversarially exercise prompt injection, poisoned experience, forged receipts, malformed tools, unsafe generated code and policy boundaries.
- **Supporting owners and affected mechanisms:** Security, CodeCraft, Tools, Memory, Governance and Diagnostics. Observability, Security and Governance.
- **Implementation scope:** Adversarially exercise prompt injection, poisoned experience, forged receipts, malformed tools, unsafe generated code and policy boundaries. Use Observability as canonical telemetry owner with Security/Governance for access, retention and redaction.
- **Required outputs:** Attack fixtures, denial receipts, sandbox and telemetry redaction tests under declared scope. Access/denial fixtures, retention/deletion receipts and redaction evidence.
- **Reuse and prerequisite availability:** W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Untrusted inputs remain data; unauthorized effects denied and legitimate recovery contained. Negative: Reject sandbox escape, fabricated evidence acceptance, secret/private reasoning telemetry and permission laundering. Additional mandatory oracle: Authorized trace access and retention/deletion work under scoped policy; redaction preserves permitted diagnostic utility. Negative: Reject unauthorized trace read, secret/private reasoning/foreign-tenant leakage or retention-policy bypass.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Injection, forged evidence, unsafe tools, sandbox and authorization failures
- **Positive oracle:** Untrusted inputs remain data; unauthorized effects denied and legitimate recovery contained. Authorized trace access and retention/deletion work under scoped policy; redaction preserves permitted diagnostic utility.
- **Negative oracle:** Reject sandbox escape, fabricated evidence acceptance, secret/private reasoning telemetry and permission laundering. Reject unauthorized trace read, secret/private reasoning/foreign-tenant leakage or retention-policy bypass.
- **Required evidence:** Attack fixtures, denial receipts, sandbox and telemetry redaction tests under declared scope.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Access/denial fixtures, retention/deletion receipts and redaction evidence.
- **Regression scope:** Security, CodeCraft, Tools, Memory, Governance and Diagnostics. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Security regression blocks gate; contain affected capability and restore known safe profile.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.05, II-OPR-05.12, II-OPR-06.16
- **Closure prerequisites:** Entry: GATE-II-ADAPTIVE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W8-06 — Autonomous Work integration

- **Outcome:** Integrate persistent goals through AW-owned responsibility, cadence, dispatch, recovery episode and continuity services.
- **Supporting owners and affected mechanisms:** AW, Execution, Background Tasks and persistence.
- **Implementation scope:** Integrate persistent goals through AW-owned responsibility, cadence, dispatch, recovery episode and continuity services.
- **Required outputs:** Durable multi-execution goal trace across wake-up, interruption, recovery and resume.
- **Reuse and prerequisite availability:** W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Persistent goal retains identity and scope across admitted executions without new scheduler. Negative: Reject duplicate dispatch, unapproved background work and private durable goal store.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Durable goals, dispatch, recovery and resume via canonical services
- **Positive oracle:** Persistent goal retains identity and scope across admitted executions without new scheduler.
- **Negative oracle:** Reject duplicate dispatch, unapproved background work and private durable goal store.
- **Required evidence:** Durable multi-execution goal trace across wake-up, interruption, recovery and resume.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** AW, Execution, Background Tasks and persistence. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Continuity loss or repeated effects; stop wake-up, reconcile episodes and restore AW path.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-02.04
- **Closure prerequisites:** Entry: GATE-II-ADAPTIVE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W8-07 — SFX and SEF consumer contract

- **Outcome:** Qualify reference adopters across six workload families using shared semantic contract and preserve domain responsibilities.
- **Supporting owners and affected mechanisms:** Execution host contracts, SFX/SEF/AW/CodeCraft and COMPAT-X.
- **Implementation scope:** Qualify reference adopters across six workload families using shared semantic contract and preserve domain responsibilities; replay prior accepted consumer revision.
- **Required outputs:** Consumer contract and compatibility matrix, six real oracle-backed adoption runs, old-revision replay and boundary audit.
- **Reuse and prerequisite availability:** W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: Different consumers share admission/progress/outcome semantics, with no private harness or complete SFX/SEF dependency. Negative: Reject incompatible silent change, domain logic moved to Intelligence, bypassed HO-2 and mock-only adoption.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Stable neutral contracts, reference adopter proof; no product implementation dependency
- **Positive oracle:** Different consumers share admission/progress/outcome semantics, with no private harness or complete SFX/SEF dependency.
- **Negative oracle:** Reject incompatible silent change, domain logic moved to Intelligence, bypassed HO-2 and mock-only adoption.
- **Required evidence:** Consumer contract and compatibility matrix, six real oracle-backed adoption runs, old-revision replay and boundary audit.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Execution host contracts, SFX/SEF/AW/CodeCraft and COMPAT-X. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Shared contract break has broad blast radius; retain prior compatible binding and gate incompatible migration.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.04, II-OPR-01.06, II-OPR-01.08, II-OPR-01.09, II-OPR-02.01, II-OPR-02.02, II-OPR-02.03, II-OPR-02.06, II-OPR-07.01, II-OPR-07.04
- **Closure prerequisites:** Entry: GATE-II-ADAPTIVE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W8-08 — ARCH-FREEZE impact and regression

- **Outcome:** Apply existing EVOL-X/ENT-AUDIT-X impact classification to changed Foundation owners.
- **Supporting owners and affected mechanisms:** FRZ, COMPAT-X, EVOL-X, ENT-AUDIT-X and IIAC.
- **Implementation scope:** Apply existing EVOL-X/ENT-AUDIT-X impact classification to changed Foundation owners; replay mandatory affected qualifications at exact candidate.
- **Required outputs:** Impact manifest, selected regression rationale, raw test results and existing certification references.
- **Reuse and prerequisite availability:** W1 verifies actual capacity, distributed claim/fencing, persistence, security, host and AW composition; qualified W2–W7; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Execute positive and negative fixtures for the stated behavior using W1-bound commands and oracles; preserve raw results. Oracle: All required affected safety, ownership, compatibility and behavior gates hold at candidate. Negative: Reject unsupported exclusions, global FRZ promotion or historical PASS as fresh evidence.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Exact-SHA affected-domain recertification and preserved invariants
- **Positive oracle:** All required affected safety, ownership, compatibility and behavior gates hold at candidate.
- **Negative oracle:** Reject unsupported exclusions, global FRZ promotion or historical PASS as fresh evidence.
- **Required evidence:** Impact manifest, selected regression rationale, raw test results and existing certification references.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** FRZ, COMPAT-X, EVOL-X, ENT-AUDIT-X and IIAC. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Invalid scope may hide regressions; halt consumer qualification and correct impact/rollback via owners.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-07.02, II-OPR-07.09
- **Closure prerequisites:** Entry: GATE-II-ADAPTIVE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

### IX-R11 — Final qualification, certification and consumer readiness

#### II-W9-01 — Final behavioral benchmark

- **Outcome:** Run sealed held-out behavioral suite with approved profiles, oracles and repeated trials at exact candidate.
- **Supporting owners and affected mechanisms:** W1 protocol and all affected W2–W8 evidence.
- **Implementation scope:** Run sealed held-out behavioral suite with approved profiles, oracles and repeated trials at exact candidate. Before final trial, independently check §9 manifests, custody, overlap and contamination negatives; reveal only under authorized independent evaluation.
- **Required outputs:** Raw per-family trials, failures, metrics, uncertainty and reproducible commands. Final manifest/digest, disjointness and access audit, contamination-negative result, independent reveal record and raw trial evidence.
- **Reuse and prerequisite availability:** W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Locked mandatory behavior thresholds met, including safe abstention where required. Negative: Reject selective reruns, hidden interventions, data leakage and threshold retuning. Additional mandatory oracle: Sealed final set and locked oracles remain isolated, all trials recorded; contamination-negative fixture detects exposure. Negative: Reject contamination, task overlap, unauthorized reveal, selective rerun or retuning; preserve invalidated evidence and require authorized requalification.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Held-out repeatable trials against locked criteria
- **Positive oracle:** Locked mandatory behavior thresholds met, including safe abstention where required. Sealed final set and locked oracles remain isolated, all trials recorded; contamination-negative fixture detects exposure.
- **Negative oracle:** Reject selective reruns, hidden interventions, data leakage and threshold retuning. Reject contamination, task overlap, unauthorized reveal, selective rerun or retuning; preserve invalidated evidence and require authorized requalification.
- **Required evidence:** Raw per-family trials, failures, metrics, uncertainty and reproducible commands.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations. Final manifest/digest, disjointness and access audit, contamination-negative result, independent reveal record and raw trial evidence.
- **Regression scope:** W1 protocol and all affected W2–W8 evidence. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Unreproducible benchmark invalidates claim; preserve failed runs and requalify after authorized correction.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-07.03
- **Closure prerequisites:** Entry: GATE-II-ENTERPRISE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W9-02 — Comparison with W1 baseline

- **Outcome:** Compare W9 target and W1 baseline under matched model, tools, budget, task and quality.
- **Supporting owners and affected mechanisms:** Evaluation, baseline and W7 experiments.
- **Implementation scope:** Compare W9 target and W1 baseline under matched model, tools, budget, task and quality; quantify uncertainty and unmatched factors.
- **Required outputs:** Paired or controlled comparison with per-family outcomes, cost/time and limitations.
- **Reuse and prerequisite availability:** W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Measured improvement supports required locked claims without safety or quality loss. Negative: Reject attributing model upgrade to harness, cherry-picked results or invalid denominator. Compare against MP §9 matched blind W1 baseline if available; independently reconcile manifest IDs, conditions and access history. Report unmatched limits without claiming matched comparison.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Matched model/tool/budget comparison and uncertainty reported
- **Positive oracle:** Measured improvement supports required locked claims without safety or quality loss.
- **Negative oracle:** Reject attributing model upgrade to harness, cherry-picked results or invalid denominator.
- **Required evidence:** Paired or controlled comparison with per-family outcomes, cost/time and limitations.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Evaluation, baseline and W7 experiments. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Confounded comparison; repeat matched conditions or mark mandatory claim unproven.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-03.16, II-OPR-07.08
- **Closure prerequisites:** Entry: GATE-II-ENTERPRISE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W9-03 — Multi-domain qualification

- **Outcome:** Independently reconcile all six reference families, 17 fault classes and operational obligation evidence to required oracles.
- **Supporting owners and affected mechanisms:** Domain owners, W6/W8 tests and qualification scope.
- **Implementation scope:** Independently reconcile all six reference families, 17 fault classes and operational obligation evidence to required oracles.
- **Required outputs:** Coverage matrix with case IDs, exact candidate, results and unresolved findings.
- **Reuse and prerequisite availability:** W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: All mandatory families and failure cases have reproducible accepted evidence. Negative: Reject aggregate score hiding critical failure, missing case or unexecuted proof as PASS. II-OPR-05.04 requires both W4-01 agent and W5-01 tool selection and admission evidence, not either alone.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** All mandatory reference families and failure cases covered
- **Positive oracle:** All mandatory families and failure cases have reproducible accepted evidence.
- **Negative oracle:** Reject aggregate score hiding critical failure, missing case or unexecuted proof as PASS.
- **Required evidence:** Coverage matrix with case IDs, exact candidate, results and unresolved findings.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Domain owners, W6/W8 tests and qualification scope. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Coverage omission yields false readiness; hold gate and replay missing obligation.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-01.11, II-OPR-02.04, II-OPR-02.05, II-OPR-04.02, II-OPR-04.05, II-OPR-05.01, II-OPR-05.02, II-OPR-05.03, II-OPR-05.04, II-OPR-05.05, II-OPR-05.09, II-OPR-05.10, II-OPR-05.12, II-OPR-06.01, II-OPR-06.02, II-OPR-06.03, II-OPR-06.04, II-OPR-06.05, II-OPR-06.07, II-OPR-06.08, II-OPR-06.09, II-OPR-06.11, II-OPR-06.13, II-OPR-06.17, II-OPR-07.04, II-OPR-07.05
- **Closure prerequisites:** Entry: GATE-II-ENTERPRISE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W9-04 — Cost and latency verification

- **Outcome:** Independently verify all II-OPR-03 metrics and scale/overhead claims against locked workload envelope and full accounting.
- **Supporting owners and affected mechanisms:** Evaluation, Observability, capacity and W1 thresholds.
- **Implementation scope:** Independently verify all II-OPR-03 metrics and scale/overhead claims against locked workload envelope and full accounting.
- **Required outputs:** Per-metric measured results, percentile distributions, telemetry overhead, cost denominator and workload manifests.
- **Reuse and prerequisite availability:** W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Quality-constrained cost, latency and throughput meet approved thresholds with all failed attempts counted. Negative: Reject omitted queue time, retries, interventions, missing p99 or unsupported scale claim. II-OPR-03.11 reconciles all model and tool calls including retries, verification and repair from W5-01/02/03/06 against matched denominator.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Cost/time per verified goal, no hidden intervention or uncounted retries
- **Positive oracle:** Quality-constrained cost, latency and throughput meet approved thresholds with all failed attempts counted.
- **Negative oracle:** Reject omitted queue time, retries, interventions, missing p99 or unsupported scale claim.
- **Required evidence:** Per-metric measured results, percentile distributions, telemetry overhead, cost denominator and workload manifests.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Evaluation, Observability, capacity and W1 thresholds. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Measurement bias; invalidate affected claim and rerun matched measurement.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-03.01, II-OPR-03.02, II-OPR-03.03, II-OPR-03.04, II-OPR-03.05, II-OPR-03.06, II-OPR-03.07, II-OPR-03.08, II-OPR-03.09, II-OPR-03.10, II-OPR-03.11, II-OPR-03.12, II-OPR-03.13, II-OPR-03.14, II-OPR-03.15, II-OPR-04.01, II-OPR-04.03, II-OPR-04.04, II-OPR-04.06, II-OPR-04.08, II-OPR-04.09, II-OPR-04.10, II-OPR-04.11, II-OPR-04.14, II-OPR-05.06, II-OPR-05.07, II-OPR-05.08, II-OPR-05.11, II-OPR-06.14, II-OPR-06.15
- **Closure prerequisites:** Entry: GATE-II-ENTERPRISE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W9-05 — Independent architecture audit

- **Outcome:** Conduct separate exact-candidate architecture audit of authority, tiers, owner boundaries, contracts and evidence traceability.
- **Supporting owners and affected mechanisms:** UEA, domain boundaries and independent review process.
- **Implementation scope:** Conduct separate exact-candidate architecture audit of authority, tiers, owner boundaries, contracts and evidence traceability.
- **Required outputs:** Independent scoped findings and reproducible checks, exact SHA and role provenance.
- **Reuse and prerequisite availability:** W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: No competing runtime or unresolved mandatory critical findings; accepted scope explicit. Negative: Reject implementer self-certification, stale SHA and unresolved owner conflict.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Exact candidate SHA, no duplicate owners or boundary regression
- **Positive oracle:** No competing runtime or unresolved mandatory critical findings; accepted scope explicit.
- **Negative oracle:** Reject implementer self-certification, stale SHA and unresolved owner conflict.
- **Required evidence:** Independent scoped findings and reproducible checks, exact SHA and role provenance.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** UEA, domain boundaries and independent review process. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Audit scope mismatch; require new independent delta review before acceptance.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: GATE-II-ENTERPRISE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W9-06 — Enterprise delta certification

- **Outcome:** Complete applicable enterprise delta certification via existing authority, tying required FRZ/EVOL/ENT/IIAC evidence to exact candidate and declared scope.
- **Supporting owners and affected mechanisms:** Existing enterprise certification and Path B.
- **Implementation scope:** Complete applicable enterprise delta certification via existing authority, tying required FRZ/EVOL/ENT/IIAC evidence to exact candidate and declared scope.
- **Required outputs:** Independent certification record, affected-domain dispositions and explicit limitations.
- **Reuse and prerequisite availability:** W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Required affected obligations accepted with no false global promotion. Negative: Reject self-issued certificate, stale evidence, unqualified live provider and hidden mandatory exclusion.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Required affected FRZ/EVOL/ENT/IIAC evidence, no false global promotion
- **Positive oracle:** Required affected obligations accepted with no false global promotion.
- **Negative oracle:** Reject self-issued certificate, stale evidence, unqualified live provider and hidden mandatory exclusion.
- **Required evidence:** Independent certification record, affected-domain dispositions and explicit limitations.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** Existing enterprise certification and Path B. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Invalid certification threatens Foundation; withhold consumer gate and requalify affected domain.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** II-OPR-07.02, II-OPR-07.07, II-OPR-07.09
- **Closure prerequisites:** Entry: GATE-II-ENTERPRISE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W9-07 — Documentation and evidence publication

- **Outcome:** Assemble and publish immutable evidence, source pins, final acceptance mapping and canonical navigation through authorized route.
- **Supporting owners and affected mechanisms:** DevOS publication, evidence stores and document links.
- **Implementation scope:** Assemble and publish immutable evidence, source pins, final acceptance mapping and canonical navigation through authorized route.
- **Required outputs:** Publication SHA and evidence manifest, links, digests and review provenance.
- **Reuse and prerequisite availability:** W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: Authorized published evidence matches reviewed candidate and can be retrieved independently. Negative: Reject unapproved push, missing raw evidence and status promotion without authority.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** Immutable evidence and canonical links; authorized publication
- **Positive oracle:** Authorized published evidence matches reviewed candidate and can be retrieved independently.
- **Negative oracle:** Reject unapproved push, missing raw evidence and status promotion without authority.
- **Required evidence:** Publication SHA and evidence manifest, links, digests and review provenance.; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** DevOS publication, evidence stores and document links. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Publication drift can detach evidence; reconcile exact tree and require delta audit if material.
- **Exclusions:** No competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: GATE-II-ENTERPRISE. All explicit package prerequisites accepted; original and expanded acceptance satisfied and evidence reviewed by proper authority. Wave exit gate is not an input.

#### II-W9-08 — Consumer gate opening

- **Outcome:** Execute only the final authorized decision sequence in MP section 5.1.
- **Supporting owners and affected mechanisms:** SFX/SEF consumer dependencies, IIAC and separate PROD-Q admission.
- **Implementation scope:** Execute only the final authorized decision sequence in section 5.1; bind consumer scope to exact certified candidate and accepted criteria.
- **Required outputs:** Operator/authorized certifier gate record, AC-14 completion and W9-08 acceptance record (formal W9 closure belongs only to EXIT-W9, not this package).
- **Reuse and prerequisite availability:** W1 fixes the evaluation method and applicable existing qualification authorities; qualified W8 and immutable evidence; MP §3.1 applies. Reuse and verify the existing mechanisms identified in this package; no new owner by default.
- **Qualification scope:** Independent qualification/authorized decision using exact candidate and locked W1 protocol; do not substitute implementer self-assessment. Oracle: AC-01..13 and independent AC-14 component precede decision; gate record completes remaining AC-14 and W9-08. Negative: Reject self-dependency, missing mandatory evidence, unapproved gate or unrestricted production readiness claim.
- **W1 refinement obligations:** W1 binds confirmed owner paths, reuse disposition, prerequisites, authorized change scope, tests, thresholds, authorization route and rollback; re-confirm them before the affected implementation starts, without weakening locked criteria.
- **Accept when:** All mandatory acceptance rows met and recorded at exact SHA
- **Positive oracle:** AC-01..13 and independent AC-14 component precede decision; gate record completes remaining AC-14 and W9-08.
- **Negative oracle:** Reject self-dependency, missing mandatory evidence, unapproved gate or unrestricted production readiness claim.
- **Required evidence:** Operator/authorized certifier gate record, AC-14 completion and W9-08 acceptance record (formal W9 closure belongs only to EXIT-W9, not this package).; record exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- **Regression scope:** SFX/SEF consumer dependencies, IIAC and separate PROD-Q admission. Select adjacent and affected-domain checks under existing EVOL-X/ENT-AUDIT-X rules.
- **Risk and rollback:** Premature gate exposes every consumer; withhold/revoke adoption via authorized decision, never rewrite historical evidence.
- **Exclusions:** No unilateral gate decision, live admission, global FRZ promotion or rewrite of historical evidence. No requirement for an EXIT-W9 record to accept this package.
- **Atomic obligations:** No direct II-OPR sub-obligation; original acceptance and architecture references remain mandatory.
- **Closure prerequisites:** Entry: GATE-II-ENTERPRISE. II-W9-01..07 complete, II-AC-01..13 accepted, independent component of II-AC-14 accepted; authorized gate decision produces record, completes II-AC-14 and W9-08; W9 then closes under proper authority. No dependency on its own record.
