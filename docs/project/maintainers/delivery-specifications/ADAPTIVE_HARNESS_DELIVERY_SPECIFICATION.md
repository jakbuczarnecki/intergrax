# ADAPTIVE HARNESS Delivery Specification

**Document class:** executive delivery specification (Specification-Driven Development).
**Parent documents:** [`ADAPTIVE_HARNESS_EVOLUTION.md`](../plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md) (AHE roadmap revision 2.0 – goal, waves, packages, gates, closure) and the AHI domain plan [`ADAPTIVE_HARNESS_INTELLIGENCE.md`](../plans/ADAPTIVE_HARNESS_INTELLIGENCE.md) (phase AHI-ADAS and the AHI integrity obligations).
**Canonical role:** this document is the **only** canonical source of detailed task definitions for the Adaptive Harness Evolution (AHE) program inside the Adaptive Harness Intelligence (AHI) domain. Any other task list, batch plan, ticket split, WBS or DAG for AHE is historical or derived; where it disagrees with this document, this document wins. The roadmap, the architecture documents and the registers stay canonical for what they own (goal, design, state); this document adds no requirement that they do not already state, except the decomposition into tasks, the dependency graph and the acceptance wording.
**Spec baseline:** `development` at `c44eadcab` (2026-12-10). **Revision:** 1.2 (2026-12-26; forward delivery flow, sections 1.8a and 1.8b; proposed until the Operator merges it). Previous: 1.1 (2026-12-10; requalification of 1.0). The document is state-free: it defines *what* must be true, not *what is currently true*. Current status lives in the registers named in section 1.4.

---

## Part I – Frame

### 1.1 Purpose and use

A reader who receives only this document (plus read access to the repository) must be able to:

1. identify the complete list of tasks that bring AHE to program closure (roadmap §15);
2. execute each task from its definition alone, without reconstructing scope from historical batch plans, tickets or roadmap revision 1.3;
3. verify each task, each stage, each AHE gate and the whole program against unambiguous criteria.

The document is independent of any tool, model, agent runtime or orchestration mechanism. It defines outcomes, contracts, dependencies and evidence; it does not define who executes a task, how work is coordinated, how many parallel workers are used, or how changes are published. Publication, review and merge mechanics are those of the Execution Environment in force when a task runs.

### 1.2 Overarching goal

> **AHE = CLOSED** (roadmap §15). AHE delivers experimental improvement of harness configuration and evidence-driven reuse of experience inside the existing AHI domain (roadmap §1), following the canonical adaptive lifecycle of roadmap §2.2: baseline resolution → scoped experience retrieval → baseline execution → diagnosis → candidate proposal → candidate validation → experimental execution → evaluation → composition (when applicable) → composite re-evaluation (when applicable) → selection or abstention → experimental evidence archival → experience qualification → authorized experience publication → optional governed configuration promotion → verification and rollback. AHE is closed only when the five closure criteria of roadmap §15 hold (Part IV, N1–N5): all 44 roadmap packages have the evidence of roadmap §11 and independent acceptance; all nine wave exit criteria of roadmap §12 hold, including the certifications they name; AHE-G0..AHE-G7 are accepted by their authorities; the final independent audit (AHE-W8-05) accepts exact-SHA evidence; and no production or superiority claim exceeds the qualified scope, with historical FAIL records staying FAIL. The closure decision is expected to be accompanied by the position statement of the roadmap §15 closing paragraph (N6); that statement is information for the deciding authority and settles none of the items it lists. This specification adds no requirement and no closure condition to the roadmap.

The five states of roadmap §2.3 stay separate in every task: **experimental evidence**, **selected candidate**, **qualified experience**, **authorized promotion** and **active production configuration**. No task, gate or evidence record may treat one as implying the next.

### 1.3 Scope

In scope (all of it is mandatory for `CLOSED` unless section 1.5 excludes it):

| Scope area | Content | Stage(s) |
|---|---|---|
| S-A Canonical frame | Roadmap 2.0 and architecture acceptance, ownership boundaries, source contradictions C-1..C-8, status reconciliation, AHE-G0 for revision 2.0 | W0 |
| S-B Cross-program foundations | Execution-owned root execution composition (R-11), aggregate accounting and price source, Memory-owned trusted experience persistence, the three AHI integrity obligations, durable governance approval | XP |
| S-C Minimum loop qualification | W1 witnesses (AUD-08, §5.30, AHE-0004/0005 rows), CI collection, red-gate disposition, historical decisions, independent W1 certification and formal acceptance (AHE-G1 evidence, AHE-G2) | W1 |
| S-D Propose–Probe–Compose | Static gate completion, bounded multiple candidates, sequential and parallel probing, composition, composite re-evaluation, **integration of the W2 controller with selection, experience and stopping on the production path**, scaffold disposition, W2 certification | W2 |
| S-E Evaluation and selection | Multi-criteria, blinded and rubric evaluation through canonical evaluation, selection robustness and abstention, AHE-G3 | W3 |
| S-F Experience | Experience identity and lifecycle events, Memory-authorized persistence, applicability and ranking, continual proposal improvement, knowledge quality controls | W4 |
| S-G Resources | Budget integration with Execution-owned aggregate accounting, bounded experimentation, early stopping, model and tool optimization, economic evaluation, AHE-G4 | W5 |
| S-H Governed evolution | Promotion authority, evidence completeness, shadow and canary, activation consistency, verification and rollback, enterprise isolation and AHI-ADAS-90 hardening, AHE-G5, production activation position | W6 |
| S-I Behavioral qualification | Frozen measurement protocol, control and adaptive arms, experience arm, holdout and safety, business value dossier, AHE-G6 | W7 |
| S-J Consumer adoption and closure | Consumer contracts, Intelligence, Scenario Factory and reference scenario integration, final independent audit, AHE-G7, closure decision package | W8 |

### 1.4 Registers (state lives here, not in this document)

| Register | Path | Role |
|---|---|---|
| AHE execution register | [`AHE_EXECUTION_REGISTER.md`](../plans/satellites/AHE_EXECUTION_REGISTER.md) | package status, gate status, product gaps (R-11, G-W2, G-SC, G-EV, G-AUD, G-EXT, G-W345, G-SF), open qualification items, findings |
| AHE requirements traceability | [`AHE_REQUIREMENTS_TRACEABILITY.md`](../plans/satellites/AHE_REQUIREMENTS_TRACEABILITY.md) | requirement → roadmap package; OQ/LG classification; contradictions C-1..C-8 |
| AHE historical records | [`AHE_HISTORICAL_RECORDS.md`](../plans/satellites/AHE_HISTORICAL_RECORDS.md) | roadmap 1.3 text, Operator decisions OD-AHE-*, findings F-AHE-01..08, AHE-W0-IQ-01 |
| ADAS obligation status | [`ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md`](../plans/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md) | status column of AHI-ADAS-00..90 rows; closeout criteria §9 |
| AHI integrity obligations | [`ADAPTIVE_HARNESS_INTELLIGENCE.md`](../plans/ADAPTIVE_HARNESS_INTELLIGENCE.md) | AHI-PROMOTION-AUTHORITY-INTEGRITY, AHI-EVIDENCE-QUALIFICATION-INTEGRITY, AHI-ACTIVATION-CONSISTENCY-INTEGRITY |
| W1 qualification records | `docs/project/maintainers/qualification/ahe_w1/` | W1/W2-B01 current state, decision package, replay results |
| W7 qualification records | `docs/project/maintainers/qualification/ahe_w7/` | protocol proposal, decision package D1–D8 |
| W8 qualification records | `scripts/qualification/ahe_w8/` outputs and their evidence paths | consumer and II-W7 mapping reports |

### 1.5 Exclusions (recorded, never PASS-claimed)

| ID | Exclusion | Treatment | Source |
|---|---|---|---|
| X-1 | AHI-ADAS-60.1..60.8 (optional Tier-2 agents: meta agent designer, candidate critic, benchmark runner, MAS adapter) | Not mandatory; never blocks `CLOSED`; executed only by a separate decision and then under the contracts of this document | roadmap §3; ADAS plan mandatory set; OQ-16 |
| X-2 | AHI-ADAS-80.1..80.8 (optional Tier-3 `applications/adas_lab`) | Same as X-1 | roadmap §3; OQ-16 |
| X-3 | Automatic experimental mutation of security policies, authorization boundaries, active production configuration, platform source code, executable plugin installation, credentials, tenant ownership and access boundaries | Prohibited in every task; a task that would need it stops with an escalation | roadmap §3, §5 |
| X-4 | Any second execution engine, evaluation engine, memory store, approval authority, budget authority, promotion mechanism, or competing AHE candidate, archive, evaluator, controller or top-level runtime package | Prohibited; gaps are closed by REUSE → WIRING → EXTEND of the existing owner, NEW only inside ADAS and only where no owner exists | roadmap §3; AHE-A §5.16 |
| X-5 | ARCH-FREEZE scope expansion or new freeze gates; changes to the Intelligence master plan; automatic closure of Intelligence packages | Out of scope; W8 reports mappings, it closes nothing in Intelligence | roadmap §3 |
| X-6 | Production readiness or superiority claims from research, LAB results or the Harness² reference | Never claimed; W7 reports measured effects with limitations only | roadmap §3, §15 item 5 |
| X-7 | Enabling active production configuration through promotion (switching production on) | Not a closure condition; the mechanism is built and qualified, and enablement is a reserved decision (RM §14.2); AHS-W6-08 records the position in force | roadmap §5, §14.2 |
| X-8 | New vendors, Docker, production configuration, deployment, real external business effects in LAB, secrets in source/argv/logs | Out of scope (Operator environment freeze) | core rules; roadmap §5 |
| X-9 | Rewriting published history (commit `96079e545`, PR #865/#879) | Never; dispositions are recorded, FAIL records stay FAIL | roadmap §15 item 5; F-AHE-01 |

### 1.6 Invariants and binding contracts (apply to every task)

| ID | Invariant |
|---|---|
| H1 | **AHE invariants.** Roadmap §5 items 1–12 (no permission expansion, no bypass of canonical execution or mandatory governance, no duplicated external effects, no cross-tenant access, selected ≠ promoted, model judgment ≠ correctness proof, missing mandatory evidence ≠ PASS, no unauthorized production change, bounded recursion, no self-approval or self-certification, no competing truth owner) and the nine supplementary statements of §5 bind every task; they are cited as AHE-I1..AHE-I12. |
| H2 | **Five states separate** (section 1.2). Each state has its own record, owner and authority; a transition needs the evidence and the authority of the target state. |
| H3 | **Existing owner first.** Every task records its reuse decision per AHE-A §5.16 (AHE-R01..R23) in the order REUSE → WIRING → EXTEND → NEW. ADAS stays canonical owner of the adaptive search runtime; Execution, Evaluation, Memory, Governance, budget and promotion stay with their owners (roadmap §6). |
| H4 | **Production path, not test path.** A capability counts as delivered only when it runs on the canonical production execution path (canonical task execution, canonical evaluation, canonical budget enforcement). Test-owned ports, synthetic rates or fixture-only wiring are LAB evidence and are labelled so. |
| H5 | **Qualification levels.** LAB, STRICT and PRODUCT qualification are distinct (roadmap §7.7). LAB evidence qualifies LAB scope only; an offline witness with zero provider calls does not qualify non-zero-cost provider admission; configuration-only validation is not scaffold materialization. |
| H6 | **Revision independence.** Acceptance recorded for roadmap/architecture revision 1.3 (OD-AHE-01, AHE-W0-IQ-01, AHE-G0 with historical waiver) is not acceptance of revision 2.0. |
| H7 | **Independence.** Every certification, gate acceptance and audit is performed by a party independent of the producer; the implementer never accepts its own package, row or gate (roadmap §11, §14.2); the W7 evaluator is independent of the search (W7D-8). |
| H8 | **Exact-SHA binding and reproducibility.** Every implementation and qualification claim names the commit, the changed-file inventory, commands and exit codes; every PASS is reproducible at that SHA from a clean checkout. A result counts for a later SHA only as input-equivalent evidence (section 1.8a, rule 2). |
| H9 | **Red-first for product changes.** A product correction is preceded by a failing test or gate that proves the gap, then made green. The test is written with the change and the pre-fix commit is preserved; the red and the green run may both be executed in the consolidated qualification (section 1.8b, phase B). |
| H10 | **History preserved.** Evidence is append-only; historical FAIL records stay FAIL (X-9). |
| H11 | **Budget before autonomy.** Every search has finite limits on candidates, executions, tokens, monetary cost, wall-clock time and parallel work; unknown consumption is never zero; no dispatch while consumption is unreconciled; proposal, diagnosis and assessment model calls count against the aggregate budget (roadmap §7.3). |
| H12 | **Tenant isolation from the first executable step.** Scope comes from authoritative admission context; foreign retrieval is rejected without exposing contents (roadmap §7.1). |
| H13 | **Tier boundaries.** `intergrax/` imports nothing from `agents/` or `applications/`; `agents/` imports nothing from `applications/`; consumer wiring lives in the consumer's tier. |
| H14 | **Reserved decisions** (roadmap §14.2; core rules) are recorded by the deciding authority, never inferred from merged code, a green test or an implementer statement. A task that needs one stops at that point with an escalation and the decision options. |
| H15 | **Status vocabulary.** Every touched ADAS obligation carries one of `NOT_STARTED`, `IMPLEMENTED_PENDING_QUALIFICATION`, `QUALIFIED_SCOPED`, `PARTIALLY_SATISFIED`, `DEFERRED_WITH_REASON`, `ACCEPTED` (roadmap §11). Publishing an AHE task closes no ADAS obligation. |

### 1.7 Milestone chain

`implementation complete -> consolidated qualification (W2-CERT, AHE-G3, AHE-G4, AHE-G5) -> publication -> W7-PIN -> AHE-G6 -> FINAL-AUDIT (AHE-G7) -> CLOSED`

AHE-G0(2.0) and W1-CERT are earlier milestones and are not repeated. W2-CERT, AHE-G3, AHE-G4 and AHE-G5 are separate verdicts given as sections of one independent qualification report at one qualification SHA; their evidence is reviewed together and the verdicts are recorded in the order W2-CERT, AHE-G3, AHE-G4, because each needs the acceptances named in RM §10; AHE-G5 needs only its own packages and AHS-XP-04..07. None of them is a condition for implementing anything.

| Milestone | Definition | Decided by | Task |
|---|---|---|---|
| AHE-G0(2.0) | Architecture and roadmap revision 2.0 accepted in stated scope; cross-program boundaries accepted; independent documentation qualification of revision 2.0 | Operator, Architect, program owners | AHS-W0-03 |
| W1-CERT | Exact SHA at which W1 is independently certified; formal acceptance of AHE-W1-01..05; closes AHE-G1 evidence and accepts AHE-G2 | certification authority | AHS-W1-05 |
| W2-CERT | The qualification SHA, at which the W2 exit is independently certified | certification authority | AHS-W2-09 |
| AHE-G3, AHE-G4, AHE-G5 | Gate acceptances (roadmap §13) at the qualification SHA | gate authority | AHS-W3-05, AHS-W5-06, AHS-W6-07 |
| W7-PIN | Frozen protocol digest and the code SHA under measurement | Architect (protocol), recorded | AHS-W7-01, AHS-W7-02 |
| AHE-G6 | Independent behavioral qualification | independent evaluator (W7D-8) | AHS-W7-07 |
| FINAL-AUDIT | Final independent audit at the exact closure candidate SHA (AHE-W8-05) and AHE-G7 | independent auditor | AHS-W8-05 |
| CLOSED | Program closure decision on the roadmap §15 criteria (N1–N5), accompanied by the §15 position statement (N6, information only) | Operator | AHS-W8-06 |

Every milestone SHA is an ancestor of `development` when the closure decision is recorded. The qualification SHA is chosen on the integration branch and becomes an ancestor through a history-preserving publication (section 1.8b, phase C).

### 1.8 Definitions

- **Delivered** – merged on `development` and running on the canonical production execution path (H4). Merged code alone is `IMPLEMENTED_PENDING_QUALIFICATION`.
- **Accepted** – independently accepted with exact-SHA evidence by the authority the roadmap names (roadmap §11). Merged code, a local test result or an implementer's PASS is never acceptance.
- **Root execution composition** – the Execution-owned composition through which ADAS dispatches a baseline or candidate arm as a real canonical task execution (canonical runner, admission, sandbox, budget), with the effective configuration bound to the execution identity (roadmap §7.3; register R-11). A test-owned or fixture execution port is not one.
- **Aggregate accounting** – Execution- and cost-owner accounting of tokens, monetary cost, time and parallel work across all executions of a search, re-derivable from canonical records (register G-EV). `RunBudget` alone is per-execution and is not aggregate enforcement.
- **Trusted experience** – experience qualified under W4 rules and published through the Memory owner's authorized persistence; ADAS holds references, Memory holds knowledge (OQ-20).
- **Evidence bundle** – the verifiable output of a task: pinned SHA, changed-file inventory, commands, exit codes, produced artifacts and digests, tenant-isolation verdict, reviewer or certifier verdict where required (roadmap §11).
- **Legacy refs** – IDs used by historical plans and records (AHE-Wn-nn packages, W1-B0n/W2-B0n batches, AHE-0004/0005/0006, T-IGX-*, AUD-*, F-AHE-*, OD-*, OQ-*, LG-*, D-*, R-*, G-*); they identify the same work for traceability only.
- **Decision namespaces** – three historical decision series reuse the letter D; this document qualifies them: **W1D-1..W1D-9** (W1/W2-B01 decision package, `W1_W2B01_CURRENT_STATE.md` §5), **W2D-1..W2D-4, W2D-1′** (OD-AHE-W2 option A limits) and **W7D-1..W7D-8** (W7 decision package).
- **WITHDRAWN** – a task ID kept for traceability whose work is not part of AHE (decision named in its block); never a dependency. This revision has no withdrawn task.
- **Conditional outcome** – a task whose acceptance names two admissible outcomes chosen by a reserved decision (for example scaffold un-deferral). Both outcomes are complete; neither is a PASS of the other.
- **IMPLEMENTED – PENDING VERIFICATION** – the change exists on a branch and its required tests are written, but its qualification, or the confirmation that existing evidence applies, is still owed. It is not PASS: it is neither complete nor accepted and satisfies no Acceptance criterion. It is sufficient for implementing work that builds on the change.
- **Consolidated qualification** – the one qualification of the integrated candidate at one **qualification SHA**, reported in one independent report with a separate section and verdict per package and gate (section 1.8b, phase B).
- **Input-equivalent evidence** – a result produced at another SHA whose relevant inputs (code, tests, configuration, data, environment) are identical at the target SHA, or whose equivalence an independent reviewer recorded (section 1.8a, rule 2).

### 1.8a Execution contract

**Authority and precedence.** Sections 1.8a, 1.8b, 2.0 and Part III define execution order, evidence reuse and return rules for every AHS task. Where a task text, historical plan, stage entry or decision about execution order prescribes earlier testing, an intermediate certification, a new pin or a stage restart, this contract controls. It changes no functional requirement, security requirement, Acceptance text, closure criterion, exclusion or reserved decision, and no recorded result. The pin, versioning and invalidation rules of the W7 measurement protocol are not execution-order texts in this sense: they stay in force and take precedence over the carry-forward rules below. This revision is a proposed Operator decision until the Operator merges it; that merge ratifies no candidate SHA, test result, measurement, promotion, activation or closure. The contract binds this campaign only; it changes no other specification and no goal tooling.

1. **One inventory, one evidence portfolio.** Each task is in exactly one of these positions: not implemented, IMPLEMENTED – PENDING VERIFICATION, verified, decision pending, accepted. Accepted tasks and their evidence stay accepted. One evidence item may support several verdicts; each verdict stays separate and independent (H7).
2. **Carry-forward and selective impact.** Evidence keeps its original SHA, artifact and conclusion. It counts at a later SHA only as input-equivalent evidence. A change is mapped to the obligations whose inputs it touches, and only those checks or runs are repeated. An uncertain mapping means verifying that obligation, not its stage. A changed document, pin record or commit number alone repeats nothing, unless a check reads that content.
3. **Scoped repair.** A finding names the requirement it breaks. A real blocker is fixed; a security defect or a mandatory test is never downgraded for speed. A failed verdict affects only the criteria it names; other verdicts stand. Known failures are fixed in one batch and only the affected obligations are verified again. No task, stage or package is reset because another one changed. The failed record is preserved (H10).
4. **Decisions.** Reserved decisions (H14) stay with their authority and are never inferred. They are prepared in advance and requested together where the evidence permits. A missing decision or an external refusal blocks only the tasks whose Acceptance needs it; all other work continues.
5. **Repository safeguards stay.** Commit hooks, required checks, review, publication guards and protected paths apply as configured. This contract grants no exception and no publication right.
6. **No repetition without cause.** Each run has a recorded reason (obligation, inputs, environment). An unchanged failure is not rerun. No additional administrative stage, certification or task is created for a commit, pin, review or report.

**Four separate things.** These are never inferred from one another (H1, H2): (a) implementation of a mechanism; (b) qualification of a mechanism or of an experience record; (c) an authorized promotion through the AHI promotion authority; (d) activation of a production configuration. Implementing and qualifying promotion, activation and rollback mechanisms (W6) neither promotes nor activates anything. Production activation stays prohibited unless decided otherwise (X-7, AHS-W6-08).

### 1.8b Forward delivery flow

The phases are working modes of the one existing goal. They are not stages, tasks or gates and are not certified.

| Phase | Work | Done when |
|---|---|---|
| A – Implementation | All remaining functionality of all stages on one AHE integration branch, with its tests; preparation of runners, data, reports and decision drafts for the later phases | every implementable obligation is IMPLEMENTED – PENDING VERIFICATION or better; the rest is evidence, a measurement, or a named external decision |
| B – Consolidated qualification | Behavioural qualification of the integrated candidate at one qualification SHA; one independent report | W2-CERT, AHE-G3, AHE-G4 and AHE-G5 have their verdicts and no mandatory finding is open |
| C – Publication | Publication of the qualified candidate on `development` | the qualification SHA is an ancestor of `development` |
| D – Experiments and closure | W7 measurements at W7-PIN, AHE-G6, reference scenario, final audit, closure decision | AHS-W8-06 |

**A.** Work starts with an inventory of `development`, surviving branches, worktrees and open pull requests; existing unique work is integrated, not redone. Tests are written with the change; pytest, broad CI, experiments, certifications and audits are not run in this phase, apart from what the repository safeguards run themselves. Implementation order follows real code interfaces; an interface that is not yet verified is sufficient to build on. A change to a shared component is made by, or agreed with, the owner of that component (H3, C-XP, X-4). A missing external deliverable holds only the part that needs it. No product change of this phase is merged to `development`.

**B.** The qualification SHA is a commit of the integration branch with the complete implementation. Every owed red and green run, integration test, negative test and gate review is taken at this SHA or carried by rule 2. Independent reviewers may work in parallel. After a repair the SHA moves forward, and rule 2 decides what is repeated: evidence for unaffected obligations is carried to the new SHA. The report states for each verdict its original evidence and any equivalence record.

**C.** Product changes are published only after ARCH-FREEZE is recorded as CLOSED and the admissible publication path is confirmed. Publication preserves history, so that the qualification SHA becomes an ancestor of `development`. If integration with a newer `development` changes relevant inputs, rule 2 applies.

**D.** The experimental order is a real dependency and stays strict:

1. Protocol, task population, partitions, thresholds, arms, seeds, caps, model and price table are fixed, every pin is filled and the digest is recorded **before** the first measured run (AHS-W7-01; protocol sections 6.2 and 9). A `done` protocol task does not replace the recorded freeze. The evaluator and the holdout custodian are named before the freeze.
2. W7-PIN is a commit on `development` at which the capabilities under test are accepted (protocol section 6.1; roadmap §10 W7). This is why measured runs follow phases B and C. W7-PIN is the published qualification SHA, or a later commit that is input-equivalent to it. Another position of the pin needs a protocol change approved by the Architect before the freeze. After a product fix during W7 the new pin is the published commit that contains the fix and at which the verdicts whose inputs it touched have been verified again (item 5).
3. The arms (AHS-W7-02, AHS-W7-03, AHS-W7-04) run at the same pin and, on the holdout, in the interleaved order of the protocol; they are not a sequence of accepted steps. A configuration is selected before it sees the holdout.
4. Holdout and safety evaluation, dossier and AHE-G6 follow the runs, then the reference scenario, the final audit and the closure decision.
5. After the freeze the protocol's own rules hold (AHS-W7-01 Acceptance; protocol sections 4, 6.1 and 9). A product fix during W7 or a changed protocol body means a new pin where the code changed, and a new protocol version. No measured run of an earlier version counts for AHE-G6, and no arm is carried over: all arms run again at one pin under one version. The earlier runs stay as history. The impact analysis of section 1.8a, rule 2, applies only to tests, gate verdicts and certifications outside the measured runs; those with unchanged inputs are not repeated.

### 1.9 Contract classes (referenced from task blocks)

| Class | Binding contract |
|---|---|
| C-PROD | Product change inside the owning module: red-first (H9); tier boundaries (H13); existing-owner reuse recorded (H3); positive and relevant negative tests for the changed behaviour, including tenant-isolation negatives where scope is touched; adjacent regression families of roadmap §9 W1 not narrowed (OQ-27); ADAS obligation status changes only by evidence (H15). |
| C-XP | Cross-program delivery owned outside ADAS (Execution, Memory, AHI, Governance, consumer owners): delivered by or with explicit acceptance of the named owner; ADAS consumes it through a public port; no parallel ADAS implementation of the owner's function (X-4). |
| C-GATE | Gate or qualification check: executable, deterministic, fail-closed; a negative case proves it blocks what it guards; collected by CI; machine-readable output. |
| C-DOC | Documentation: architecture/plan pairs kept consistent; no behaviour claim without evidence; registers updated only with evidence-backed status. |
| C-AUD | Independent audit or certification: independence (H7); verdict per row or package; bound to an exact SHA (H8); findings carry severity; verdict recorded in the register named by the task. |
| C-DEC | Decision record: recorded by the deciding authority with options, chosen option, consequence and binding SHA where applicable; reserved decisions per H14. |
| C-RUN | Qualification or measurement run: executed at the stated pinned SHA and protocol digest from a clean checkout; full command lines, exit codes, provider-call counts, spend and artifact digests recorded; negative results kept. |

### 1.10 Verification classes

| Class | Required verification and evidence |
|---|---|
| V-PROD | Red test at the pre-fix commit, green after (H9); targeted test files for the changed behaviour and its adjacent families pass; lint, typing and import-boundary checks pass; touched ADAS rows carry the evidence link and status of H15. |
| V-XP | Owner acceptance record naming the delivered port and SHA; an ADAS-side integration test that runs through the owner's public port on the production path; a negative test proving that the ADAS path fails closed when the owner refuses. |
| V-GATE | Positive run (exit 0) and negative run (non-zero on seeded violation); CI job present; output artifact stored. |
| V-DOC | Link check and doc-pair consistency check pass; register entries updated with evidence links. |
| V-AUD | Audit or certification report with SHA, scope, per-item verdict, independence statement. |
| V-DEC | Decision record present with the fields of C-DEC. |
| V-RUN | Run record (SHA, protocol digest where a protocol applies, commands, exit codes, provider calls, spend, digests) stored under `.tmp/proof/<id>/<run>/` and promoted to the qualification path named by the task; reproducible. |

Targeted tests of the changed behaviour are written with the change and executed in the consolidated qualification (section 1.8b, phase B). Full experiments, benchmarks, broad regression runs and qualification suites run only for the tasks that name them: AHS-W1-05 (accepted, not repeated), AHS-W2-09, AHS-W3-05, AHS-W5-06 and AHS-W6-07 (sections of the one qualification), AHS-W7-02..AHS-W7-07, AHS-W8-04 and AHS-W8-05. Results are reused by section 1.8a, rule 2. Test selection and resource limits belong to the Execution Environment, not to this document.

### 1.11 Task template (SDD block)

Every task in Part II uses these fields (each field is one line):

| Field | Meaning |
|---|---|
| **ID / Name** | `AHS-<stage>-<nn>` and name (heading `#### <ID> <Name>`) |
| **Legacy refs** | historical package, batch, finding, decision and requirement IDs |
| **Goal** | outcome the task produces |
| **Scope** | what is included; anything not listed is out of the task |
| **Requirements** | functional or qualification requirements to satisfy (with source) |
| **Contracts** | contract classes (1.9), invariants (1.6) and task-specific constraints |
| **Depends** | machine scheduling edges only. A plain ID is hard: that task must be complete first; hard edges are used only where the result itself is required (owner and frame prerequisites of W0, XP and W1, the AHE-0004 decision, verdicts over evidence, measurements, terminal order). IDs after `soft:` are the preferred implementation order and never hold a task back. `none` means that no task must be complete first |
| **Evidence inputs** | present where Depends has soft edges: tasks whose results this task consumes. IMPLEMENTED – PENDING VERIFICATION is sufficient to implement against them; this task is complete only when the inputs its Acceptance relies on are verified |
| **Results** | artifacts and state changes the task leaves behind |
| **Acceptance** | the checkable condition under which the task is complete |
| **Evidence** | verification classes (1.10) and the concrete evidence items |
| **Sources** | canonical sections the task derives from |

Source abbreviations: **RM** roadmap revision 2.0 (`plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`); **AHE-A** AHE architecture (`architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`); **TR** traceability; **REG** execution register; **HIST** historical records; **PS** ADAS plan satellite; **AS** ADAS architecture satellite (`architecture/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md`); **AHI-A** AHI architecture; **AHI-P** AHI plan; **W1Q** `qualification/ahe_w1/`; **W7Q** `qualification/ahe_w7/`.

### 1.12 Count verification and source reconciliation

Counts were verified against the canonical sources at the spec baseline:

| Item | Canonical count | Source | Covered by |
|---|---|---|---|
| Waves | 9 (W0–W8) | RM §9, §12 | 9 roadmap stages plus cross-program stage XP (section 2.0) |
| Packages | 44 (W0 3, W1 5, W2 5, W3 4, W4 5, W5 5, W6 6, W7 6, W8 5) | RM §9 | Appendix B (44 of 44 mapped) |
| Gates | 8 (AHE-G0..AHE-G7) | RM §13 | Appendix B.2 (8 of 8 mapped) |
| ADAS mandatory obligations | 83 (00:6, 10:14, 20:12, 30:11, 40:10, 50:8, 70:12, 90:10) | PS phases 00–90; TR §3 | Appendix A.1 (83 of 83 mapped) |
| ADAS optional obligations | 16 (60:8, 80:8); 99 rows in total | PS; RM §3 | Exclusions X-1, X-2 |
| ADAS architecture requirements without a complete plan row | 14 | TR §4 | Appendix A.2 (14 of 14) |
| AHI integrity obligations | 3 (findings 01–06) | AHI-P; RM §7.6 | Appendix A.3 |
| Reuse anchors | 23 (AHE-R01..R23) | AHE-A §5.16 | H3; Appendix A.4 |
| OQ / LG items | 28 / 16 | TR §7.4 | Appendix A.6 |
| Contradictions | 8 (C-1..C-8) | TR §9 | AHS-W0-01 |

Discrepancies found and how this document reconciles them (none is resolved by this document; each is assigned to the task that resolves it with evidence):

| ID | Discrepancy | Resolution path |
|---|---|---|
| RC-1 | PS and TR list AHI-ADAS-50.1..50.8 as `Planned`, while `hooks.py` and `events.py` exist in the ADAS package (PR #1180) and are not wired to a host consumer. Similar gaps exist for 70.x (`promotion_*` modules exist; no host wiring; REG G-EXT). | AHS-W0-02 records code-versus-status evidence; AHS-W4-01 and AHS-W6-01..05 deliver the host wiring; statuses change only by evidence (H15). |
| RC-2 | The register observes code at `c85c884a1`, not at the spec baseline. | AHS-W0-02 re-observes at its own SHA; every task binds its evidence to its own SHA (H8). |
| RC-3 | Roadmap and architecture revision 2.0 are not covered by OD-AHE-01 (revision 1.3) and await an independent architect audit; AHE-W0-IQ-01 qualified revision 1.3 documentation only. | AHS-W0-01, AHS-W0-03 (H6). |
| RC-4 | W2-B01 merged without accepted AHE-0004; W2 implementation (B02/B03 scope) is on `development` before formal W1 acceptance. | AHS-W1-04 records the disposition (W1D-2); AHS-W2-01 starts only on an ACCEPTED record (AHS-W1-06); AHS-W2-01..05 requalify the merged W2 code against RM §10 entry conditions instead of re-implementing it. |
| RC-5 | Contradictions C-1..C-8 between PS, AS, AHI-A and AHE-A. | AHS-W0-01. |
| RC-6 | Three decision series named `D-n` (section 1.8). | Qualified names W1D/W2D/W7D in this document. |
| RC-7 | PS §9 requires phases 10–70 for enterprise readiness although AHI-ADAS-60 is optional (C-7). | Exclusion X-1 stands; AHS-W0-01 records the reading; closure claims no enterprise readiness without AHI-ADAS-90 (RM §15). |
| RC-8 | W3 selection and W5 stopping are optional in the W1 controller and absent in the W2 controller; W4 experience is not consulted by either (REG G-W345). | AHS-W2-06 is the single integration task. |

---

## Part II – Stages and tasks

### 2.0 Stage overview

| Stage | Name | Tasks | Entry | Exit | Gate |
|---|---|---|---|---|---|
| W0 | Canonical frame for revision 2.0 | AHS-W0-01..03 | spec baseline | AHE-G0 accepted for revision 2.0 | AHE-G0 |
| XP | Cross-program foundations | AHS-XP-01..07 | AHS-W0-02 (AHS-XP-06 also needs AHS-XP-04) | each foundation accepted by its owner | (feeds G3–G6) |
| W1 | Minimum Adaptive Loop qualification | AHS-W1-01..06 | AHS-W0-03 (AHS-W1-01, AHS-W1-02) | W1-CERT; formal acceptance of AHE-W1-01..05 | AHE-G1 evidence, AHE-G2 |
| W2 | Propose–Probe–Compose and controller integration | AHS-W2-01..09 | AHS-W1-06 (AHS-W2-01); otherwise none for implementation; AHS-W1-05, own tasks (AHS-W2-09) | W2-CERT (AHS-W2-09); controller integration (AHS-W2-06) | AHE-G3 (with W3) |
| W3 | Evaluation and candidate selection | AHS-W3-01..05 | none for implementation; AHS-W2-09, AHS-XP-01, own tasks (AHS-W3-05) | AHE-G3 accepted | AHE-G3 |
| W4 | Experience and continual improvement | AHS-W4-01..05 | none for implementation | W4 exit criterion holds | AHE-G4 (with W5) |
| W5 | Adaptive resource optimization | AHS-W5-01..06 | none for implementation; AHS-W3-05, AHS-XP-02, AHS-XP-03, W4 and W5 tasks (AHS-W5-06) | AHE-G4 accepted | AHE-G4 |
| W6 | Enterprise governed evolution | AHS-W6-01..08 | none for implementation; own tasks, AHS-XP-04..07 (AHS-W6-07) | AHE-G5 accepted; activation position recorded | AHE-G5 |
| W7 | Behavioral qualification | AHS-W7-01..07 | AHS-W0-02 (AHS-W7-01); AHS-XP-01, AHS-XP-02, AHS-W2-06, AHS-W2-09, AHS-W3-05, AHS-W5-06 (AHS-W7-02..04); AHS-XP-03 (AHS-W7-04) | AHE-G6 accepted | AHE-G6 |
| W8 | Consumer adoption and closure | AHS-W8-01..06 | none for implementation (AHS-W8-01..03); AHS-W7-07, AHS-W6-07, AHS-W6-08 (AHS-W8-04 onward) | AHE-G7 accepted; closure decision | AHE-G7 |

**Task accounting:** 62 active tasks (W0 3, XP 7, W1 6, W2 9, W3 5, W4 5, W5 6, W6 8, W7 7, W8 6); 0 withdrawn. Every active task has an Acceptance field. The Entry column lists the hard prerequisites, with the task that needs them in brackets; a task may start as soon as its own hard Depends hold, whatever the state of its stage.

**Critical path:** the longest hard chain has 17 tasks: AHS-W0-01 → AHS-W0-02 → AHS-W0-03 → AHS-W1-01 → AHS-W1-04 → AHS-W1-06 → AHS-W2-01 → AHS-W2-09 → AHS-W3-05 → AHS-W5-06 → AHS-W7-02 → AHS-W7-05 → AHS-W7-06 → AHS-W7-07 → AHS-W8-04 → AHS-W8-05 → AHS-W8-06 (AHS-W7-03 and AHS-W7-04 are equally long alternatives to AHS-W7-02). After the AHE-0004 decision implementation has no hard chain; its order follows code interfaces and the soft edges. AHS-XP-01..07 stay with their owners, and nothing on the ADAS side substitutes for them (X-4).

**Parallelism (follows from Depends):** in phase A all implementation tasks of W2, W3, W4, W5, W6 and AHS-W8-01..03 may run in parallel, limited only by shared files (one writer per file set) and by interfaces they build on. In phase B the sections AHS-W2-09, AHS-W3-05, AHS-W5-06 and AHS-W6-07 may be reviewed in parallel at the qualification SHA; the first three verdicts are recorded in that order. In phase D the order of section 1.8b applies.

### Stage W0 – Canonical frame for revision 2.0

**Entry:** spec baseline. **Exit:** revision 2.0 of roadmap and architecture accepted in stated scope; ownership and external dependencies confirmed by their owners; statuses reconciled with code evidence; AHE-G0 accepted for revision 2.0.

#### AHS-W0-01 Revision 2.0 acceptance and source contradiction disposition
- **Legacy refs:** AHE-W0-01; OD-AHE-01 (revision 1.3 only); OD-AHE-02; OQ-16; LG-10; C-1..C-8; RC-3, RC-5, RC-7; AHI-ADAS-00.1..00.6.
- **Goal:** roadmap revision 2.0 and the AHE architecture revision in force are independently audited and accepted in their stated scope, and every recorded contradiction between the ADAS, AHI and AHE documents has a recorded disposition.
- **Scope:** independent architect audit of RM 2.0 and AHE-A against PS, AS, AHI-A, AHI-P; disposition of C-1 (AS §30 versus PS identifiers), C-2 (bundle mapped to 70.6), C-3 (broken hub link), C-4 (`VERIFIED` state absent from the enum), C-5 (pre-implementation audit state), C-6 (ADAS planned versus LAB subset), C-7 (enterprise readiness versus optional 60), C-8 (bundle digests present in code); confirmation that AHI-ADAS-00.1..00.6 remain satisfied.
- **Requirements:** RM §4, §8, §14.1; TR §8, §9; H6.
- **Contracts:** C-AUD; C-DEC; C-DOC (corrections, if any, made in the owning documents by their owners); H6, H14.
- **Depends:** none.
- **Results:** audit report on revision 2.0; acceptance decision for revision 2.0; one disposition per C-1..C-8 (correct, accept as stated, or record precedence).
- **Acceptance:** an independent audit report binds RM 2.0 and AHE-A to an exact SHA with a per-section verdict; the deciding authority records acceptance (or acceptance with named corrections) of revision 2.0; C-1..C-8 each carry a recorded disposition; no acceptance of revision 1.3 is cited as acceptance of 2.0.
- **Evidence:** V-AUD (audit report, SHA, independence statement); V-DEC (acceptance record); V-DOC (corrections, if any).
- **Sources:** RM header, §4, §14; TR §8, §9; HIST Part A (OD-AHE-01, AHE-W0-IQ-01); REG §2.

#### AHS-W0-02 Ownership, external dependencies and code-status reconciliation
- **Legacy refs:** AHE-W0-02; OD-AHE-02; LG-11, LG-12, LG-14, LG-16; OQ-20, OQ-26; W7D-6, W7D-7; REG §4 gaps R-11, G-EV, G-EXT, G-W345, G-SF; RC-1, RC-2.
- **Goal:** every external dependency of AHE has a named owner who accepts the deliverable and its public port, and the recorded obligation statuses match the code at an exact SHA.
- **Scope:** owner confirmation of the RM §6 boundaries for Execution (root execution composition, aggregate accounting and price source), Memory (trusted experience persistence and retrieval), AHI (three integrity obligations), Governance (durable approval adapter, promotion authority) and the consumer programs (Intelligence, Scenario Factory, reference scenario); a code observation of `intergrax/runtime/adaptive/agent_design_search/` at the task SHA listing, per ADAS obligation, the evidence of existence, production-path wiring and tests (in particular 50.x hooks and events, 70.x promotion modules, `sqlite_experience_store.py`, `sqlite_aggregate_accounting.py`, `w2_search.py`); a status proposal per H15 for the deciding authority.
- **Requirements:** RM §6, §10, §14.2; TR §3; REG §3–§4; H3, H4, H15.
- **Contracts:** C-DEC (owner acceptances); C-DOC (observation table); H14 (status changes are qualification statuses, reserved, and made only by the register owners).
- **Depends:** AHS-W0-01.
- **Results:** owner table with named owner, deliverable, public port and acceptance record per dependency (feeds AHS-XP-01..07, AHS-W8-02..04); exact-SHA reuse mapping as a code-versus-status observation; status proposals for the register owners (H15).
- **Acceptance:** Execution, Memory, AHI, Governance and every consumer program named in RM §6 each have a recorded owner acceptance of the deliverable and port, or a recorded refusal with its consequence; the code observation covers all 83 mandatory ADAS obligations at one SHA; any status change a register owner makes cites that observation.
- **Evidence:** V-DEC (owner records); V-DOC (observation table with SHA).
- **Sources:** RM §6, §10, §14.2; REG §3, §4, §6; TR §3; W7Q decision package §3, §5 (W7D-6, W7D-7).

#### AHS-W0-03 AHE-G0 for revision 2.0 and W1 contract binding
- **Legacy refs:** AHE-W0-03; AHE-G0; AHE-G1; AHE-W0-IQ-01; F-AHE-01 waiver; AHE-0004 R01–R04; AHE-0005 R01–R06.
- **Goal:** AHE-G0 is accepted for revision 2.0, and the W1 implementation contract (AHE-0004, AHE-0005) is bound to the revision 2.0 requirement set so that W1 acceptance can be judged against it.
- **Scope:** independent documentation qualification of revision 2.0 in documentation-only scope; confirmation that the F-AHE-01 historical waiver stays limited to its three commits; mapping of each AHE-0004 R01–R04 and AHE-0005 R01–R06 row to RM 2.0 requirements and to AHS-W1-01 witnesses.
- **Requirements:** RM §12 W0, §13 AHE-G0/AHE-G1; TR §7.1; H6.
- **Contracts:** C-AUD; C-DEC; H6, H7, H10.
- **Depends:** AHS-W0-01; AHS-W0-02.
- **Results:** documentation qualification report for revision 2.0; AHE-G0 acceptance record for revision 2.0; W1 contract binding table.
- **Acceptance:** AHE-G0 is recorded as accepted for revision 2.0 by its authority with the qualification report attached; the waiver scope is unchanged; every AHE-0004/0005 row maps to at least one RM 2.0 requirement and one AHS-W1-01 witness.
- **Evidence:** V-AUD; V-DEC; V-DOC (binding table).
- **Sources:** RM §12, §13; HIST A2 (AHE-W0-IQ-01, F-AHE-01, AHE-G0 subconditions), A4 (W1 contract); TR §7.1.

### Stage XP – Cross-program foundations

**Entry:** AHS-W0-02 (owner named and accepted); AHS-XP-06 also needs AHS-XP-04. **Exit:** each foundation is delivered by its owner on the production path and consumed by ADAS through a public port, with a fail-closed negative witness. These tasks are owned outside ADAS (C-XP); ADAS-side tasks never implement them inside ADAS (X-4).

#### AHS-XP-01 Execution-owned root execution composition
- **Legacy refs:** R-11; AUD-13; OQ-06; LG-16; W1D-7; W7D-6; AHE-W1-03; AHE-R07, AHE-R12, AHE-R13; AHI-ADAS-30.2, 30.3 (production part).
- **Goal:** ADAS dispatches baseline and candidate arms as real canonical task executions through an Execution-owned composition, replacing the protocol-only and test-owned execution ports on the production path.
- **Scope:** an Execution-owned public port that runs a task through the canonical runner (`unified_task_runner`), admission, sandbox and per-run budget, with the effective candidate configuration bound to the execution identity (not to metadata only), returning outcome, accounting and evidence references; LAB composition without external business effects; an ADAS adapter that uses this port as its default production path; disposition of the Execution-owned red tests recorded by REG and W1Q (budget enforcement `ue_8b1`, `ue_8b2`, `check_budget_enforcement`; `test_tool_loop_integration` orphan basis).
- **Requirements:** RM §7.3, §10 W7; AHE-A §5.11, §5.12; TR §7.3 (W7 real root composition); H4, H11, H12.
- **Contracts:** C-XP (Execution owner); C-PROD for the ADAS adapter; AHE-I2; no second execution engine (X-4).
- **Depends:** AHS-W0-02.
- **Results:** Execution-owned root execution port; ADAS execution adapter bound to it; Execution owner acceptance; dispositioned Execution red tests.
- **Acceptance:** a baseline arm and a candidate arm run through the Execution-owned port on the canonical runner in a test that fails if a test-owned port is substituted; the effective configuration digest is part of the execution identity and differs between arms whose configuration differs; a refused admission or a sandbox failure ends the arm failed with truthful references; the four Execution red tests are green or carry an owner disposition; the Execution owner accepts the port at an exact SHA.
- **Evidence:** V-XP; V-PROD (ADAS adapter); test names and SHA.
- **Sources:** REG §4 R-11, §5; W1Q current state §3 (AUD-13, budget failures), §5 (W1D-6, W1D-7); W7Q decision package (W7D-6); RM §10.

#### AHS-XP-02 Execution-owned aggregate accounting and price source
- **Legacy refs:** G-EV; OQ-13; AHE-W5-01; AHE-R12; AHI-ADAS-30.6 (accounting part); `sqlite_aggregate_accounting.py`.
- **Goal:** search-wide consumption (tokens, monetary cost, wall-clock time and parallel work, including proposal, diagnosis and assessment model calls) is accounted by the canonical execution and cost owners and is re-derivable from canonical records.
- **Scope:** owner-provided aggregate accounting port and price source; per-arm reservation and reconciliation within the existing budget authority (OQ-13: a ledger change needs its owner); ADAS consumption of the port; ADAS-local aggregate accounting replaced, or demoted to a cache of owner records.
- **Requirements:** RM §7.3; TR §7.2 (per-arm reservation and reconciliation), §7.3 (W5 charges); H11.
- **Contracts:** C-XP (Execution and cost owners); C-PROD for the ADAS consumer; no second budget authority (X-4).
- **Depends:** AHS-W0-02.
- **Results:** aggregate accounting port; price source; ADAS consumer; re-derivation check.
- **Acceptance:** for a completed LAB search, aggregate tokens and cost are re-derived from canonical execution records and equal the ADAS-reported totals; an unreconciled arm blocks further admission; a model call made for proposal or assessment appears in the aggregate; the owner accepts the port at an exact SHA.
- **Evidence:** V-XP; V-PROD; re-derivation record.
- **Sources:** REG §4 G-EV; RM §7.3, §10 W5; TR §7.2, §7.3.

#### AHS-XP-03 Memory-owned trusted experience persistence and retrieval
- **Legacy refs:** LG-11; OQ-20; W7D-7; AHE-W4-02; AHE-R18, AHE-R20; G-EXT (experience authority); `sqlite_experience_store.py`, `experience_memory.py`.
- **Goal:** qualified experience is persisted and retrieved through the Memory owner's authorized persistence, with ADAS holding references only.
- **Scope:** a Memory-owned port for publication and scoped retrieval of experience records carrying the RM §7.4 fields; trust, freshness, retention, legal hold and deletion handled by Memory; authorization of publication (who may publish, in which scope); the ADAS LAB store either removed from the production path or kept as a LAB-only reference index; Memory owner and Operator consent for LAB experience use in W7 (W7D-7).
- **Requirements:** RM §7.4, §10 W4, §14.2 (Memory persistence and trusted publication); H2, H12.
- **Contracts:** C-XP (Memory owner; Operator for the reserved decision); no second memory store (X-4); AHE-I5, AHE-I12.
- **Depends:** AHS-W0-02.
- **Results:** Memory port; publication authorization record; ADAS reference model; W7 LAB experience consent record.
- **Acceptance:** experience published through the port is retrievable only within its tenant and workspace scope; an unauthorized publication is refused and leaves no trusted record; deletion and legal hold applied by Memory are observed by ADAS retrieval; no production path writes trusted experience into an ADAS-owned store; the Memory owner accepts the port, and the publication authorization is recorded.
- **Evidence:** V-XP; V-DEC (publication authorization, W7D-7); V-PROD.
- **Sources:** RM §7.4, §10, §14.2; REG §4 G-EXT, §6; TR §7.4 (OQ-20, LG-11); W7Q decision package (W7D-7).

#### AHS-XP-04 AHI promotion authority integrity
- **Legacy refs:** AHI-PROMOTION-AUTHORITY-INTEGRITY (findings 01–03); LG-12; AHE-W6-01; AHE-R21, AHE-R22.
- **Goal:** one scope-bound decision binds proposal, gates, approval, tenant and exact version; apply enforces passed gates and lineage; every mutation checks tenant, task class, artifact type and version; a required human decision fails closed.
- **Scope:** the AHI obligation in AHI-owned code (`adaptation_executor`, `governance_pipeline` and their stores), not in ADAS; the ADAS-facing port used by AHS-W6-01.
- **Requirements:** RM §7.6; AHI-P integrity table; AHI-A integrity section.
- **Contracts:** C-XP (AHI and Governance owners); C-PROD inside AHI; no parallel remediation in ADAS (RM §7.6).
- **Depends:** AHS-W0-02.
- **Results:** obligation implemented and accepted by its owner; port description.
- **Acceptance:** negative tests show that apply is refused without a passed gate, with a foreign tenant, with a mismatched task class, artifact type or version, or without a required human decision; the AHI owner records the obligation as accepted at an exact SHA.
- **Evidence:** V-XP; V-PROD (AHI tests).
- **Sources:** RM §7.6, §10 W6; AHI-P obligations; TR §5.

#### AHS-XP-05 AHI evidence qualification integrity
- **Legacy refs:** AHI-EVIDENCE-QUALIFICATION-INTEGRITY (finding 04); AHE-W6-02.
- **Goal:** evidence completeness is stage-aware, and missing mandatory evidence never passes.
- **Scope:** the AHI obligation in AHI-owned evidence qualification; the per-stage mandatory evidence list (shadow, canary, production) consumed by AHS-W6-02.
- **Requirements:** RM §7.6; AHE-I8.
- **Contracts:** C-XP (AHI owner); C-PROD inside AHI.
- **Depends:** AHS-W0-02.
- **Results:** stage-aware completeness check; mandatory evidence list per stage; owner acceptance.
- **Acceptance:** for each promotion stage a request lacking any one mandatory evidence item is refused, and a complete request passes; the AHI owner records the obligation as accepted at an exact SHA.
- **Evidence:** V-XP; V-PROD.
- **Sources:** RM §7.6; AHI-P obligations; TR §5.

#### AHS-XP-06 AHI activation consistency integrity
- **Legacy refs:** AHI-ACTIVATION-CONSISTENCY-INTEGRITY (findings 05–06); AHE-W6-04, AHE-W6-05; AHE-R21, AHE-R23.
- **Goal:** promotion and rollback are recoverable and transactional, with operation identity, expected and new version, idempotency, reconciliation and compare-and-set or fencing.
- **Scope:** the AHI obligation in AHI-owned activation and rollback; restart reconciliation.
- **Requirements:** RM §7.6; TR §7.3 (W6 CAS and fencing, idempotent activation, restart lineage).
- **Contracts:** C-XP (AHI owner); C-PROD inside AHI.
- **Depends:** AHS-XP-04.
- **Results:** transactional activation and rollback; owner acceptance.
- **Acceptance:** a concurrent activation with a stale expected version is refused; a repeated activation with the same operation identity is idempotent; a crash between stages reconciles to one consistent version after restart; rollback restores the recorded previous version; the AHI owner records acceptance at an exact SHA.
- **Evidence:** V-XP; V-PROD (concurrency, idempotency and restart tests).
- **Sources:** RM §7.6; AHI-P obligations; TR §5, §7.3.

#### AHS-XP-07 Governance durable approval adapter
- **Legacy refs:** REG external dependency "Governance approval adapter"; RM §7.6 (in-memory approval limitation); AHI-ADAS-70.5 (store part); AHE-W6-01.
- **Goal:** human approvals for promotion stages are recorded durably by the Governance owner and are verifiable by reference; a caller-supplied approval reference grants no authority.
- **Scope:** Governance-owned durable approval store and lookup port; separate approvals for shadow, canary and production; approval timeout behaviour; the ADAS link to the store (70.5 link part, delivered in AHS-W6-01).
- **Requirements:** RM §7.6; AS separate shadow, canary and production approvals and approval timeout (TR §4); AHE-I11.
- **Contracts:** C-XP (Governance owner); no second approval authority (X-4).
- **Depends:** AHS-W0-02.
- **Results:** durable approval port; owner acceptance.
- **Acceptance:** an approval survives restart and is retrievable only within its scope; an approval for one stage does not authorize another; an expired or forged reference is refused; the Governance owner accepts the port at an exact SHA.
- **Evidence:** V-XP.
- **Sources:** RM §7.6; REG §6; TR §4, §7.1 (approval reference grants no authority).

### Stage W1 – Minimum Adaptive Loop qualification

**Entry:** AHS-W0-03 (for AHS-W1-01 and AHS-W1-02; AHS-W1-03 follows AHS-W1-02, AHS-W1-04 follows AHS-W1-01, AHS-W1-06 follows AHS-W1-04). **Exit:** W1-CERT recorded; formal acceptance of AHE-W1-01..05; AHE-G1 evidence closed and AHE-G2 accepted. The W1 product code is on `development`; this stage closes witnesses, CI collection, red-check dispositions and the AHE-0004 acceptance, and does not re-implement W1.

#### AHS-W1-01 W1 behavioral witness completion
- **Legacy refs:** AHE-W1-01..05; W1-B01..B03; AHE-0004 R01–R04; AHE-0005 R01–R06; AUD-01..07, AUD-08, AUD-10; OQ-04; OQ-05; AHE-A §5.30; G-AUD; AS operational envelope in six record types; AS archive write failure handling (TR §4).
- **Goal:** every W1 contract row and every §5.30 witness row has an executable witness at one SHA, including the missing AUD-08 witness.
- **Scope:** a witness matrix mapping AHE-0004 R01–R04, AHE-0005 R01–R06, AUD-01..AUD-10 and the §5.30 positive and ten negative rows (MergeStrategy `LAST_WINS` versus `CONCAT`) to test names; a new witness for AUD-08; the TR §7.1 behaviours (cancellation, baseline and candidate accounting failure, admission rejection, no sealed bundle on failure, unknown consumption never zero, scoped reads, deterministic digests, import without side effects).
- **Requirements:** RM §9 W1, §11; TR §7.1; AHE-A §5.30.
- **Contracts:** C-PROD (tests only, unless a witness exposes a defect, which is then fixed red-first in ADAS); H5, H9.
- **Depends:** AHS-W0-03.
- **Results:** witness matrix; AUD-08 witness; any defect fixed red-first.
- **Acceptance:** every row of the matrix names at least one passing test at one SHA; AUD-08 has an executable witness; no row is satisfied by a written statement alone unless AHE-A §5.30 allows a certifier statement and that statement is attached.
- **Evidence:** V-PROD; witness matrix with SHA.
- **Sources:** W1Q current state §3; HIST A4; TR §7.1; AHE-A §5.30; REG §5.

#### AHS-W1-02 ADAS test collection in CI and regression inventory
- **Legacy refs:** OQ-08; OQ-27; LG-03; AUD-09 (CI part); AHE-W1-05.
- **Goal:** CI collects the ADAS test families on every relevant change, and the W1 regression inventory of RM §9 W1 is fixed and never narrowed.
- **Scope:** a CI job, or an extension of an existing job, collecting the ADAS tests under `tests/**/adaptive/**`; an inventory of regression families (focused ADAS unit and integration, adjacent adaptive runtime, evaluation, experiments, budget); a negative check that removing a family fails the inventory check.
- **Requirements:** TR §7.4 (OQ-08, OQ-27); RM §9 W1, §11.
- **Contracts:** C-GATE; H7.
- **Depends:** AHS-W0-03.
- **Results:** CI collection; inventory file; inventory check.
- **Acceptance:** a CI run on a change touching the ADAS package executes the ADAS families and fails on a seeded failing ADAS test; the inventory check fails when a family is removed.
- **Evidence:** V-GATE (positive and negative CI runs).
- **Sources:** TR §7.4; RM §9 W1; W1Q current state §3.

#### AHS-W1-03 Certification candidate with dispositioned red checks
- **Legacy refs:** AUD-09; W1D-6; LG-01; OQ-01; OQ-02; OQ-03; REG §5 open qualification items; Execution red tests (shared with AHS-XP-01).
- **Goal:** a certification candidate SHA exists on which the regression gate is green or every red job carries an owner disposition.
- **Scope:** identification of red jobs at the candidate SHA; owner assignment and disposition per red job (fix, classified non-ADAS failure with an owner, or waiver by its authority); the candidate SHA record.
- **Requirements:** RM §12 W1 (independent certification); W1Q §5 (W1D-6).
- **Contracts:** C-DEC (dispositions by owners); C-RUN; H7, H14.
- **Depends:** AHS-W1-02.
- **Results:** candidate SHA; red-job disposition table.
- **Acceptance:** at the candidate SHA every required check is green or has a recorded owner disposition; no ADAS test is red; the candidate SHA is an ancestor of `development`.
- **Evidence:** V-RUN; V-DEC.
- **Sources:** W1Q current state §3, §5; REG §5.

#### AHS-W1-04 AHE-0004 acceptance and historical finding position
- **Legacy refs:** W1D-1..W1D-5, W1D-8, W1D-9; F-AHE-05; F-AHE-08; AUD-11; AUD-12; OD-AHE-03; OD-AHE-04; OD-AHE-05; OD-AHE-07; LG-02; LG-05; commit `96079e545`; PR #865, #879; AHE-0006; T-IGX-122-A, T-IGX-132-A, T-IGX-135-A; OD-AHE-W1-CLOSURE-01; OD-AHE-W1-DELIVERY-RECOVERY-01; LG-07, LG-08; RC-4.
- **Goal:** AHE-0004 (the W1 resource and evidence handling correction) is accepted or rejected by record, as RM §10 requires before the first W2 stage, and the position of the open historical findings that touch W1 is stated without rewriting history.
- **Scope:** acceptance decision on AHE-0004 by its acceptance authority, judged against the AHE-0004 R01–R04 witnesses of AHS-W1-01; a position statement listing, as they stand, F-AHE-05, F-AHE-08, commit `96079e545` (AUD-11), PR #865/#879 merged before replay (AUD-12) and the W1Q items W1D-2..W1D-5, W1D-8 and W1D-9 with their current record. Settlement of F-AHE-05, F-AHE-08 and historical noncompliance cases stays reserved to the authorized authority (RM §14.2) and is not a precondition of W1 or W2; this task does not request it. Historical tickets, plans and reports (including AHE-0006 and the T-IGX tickets) are not updated as delivery artifacts.
- **Requirements:** RM §10 W2 (first stage), §14.2, §15 item 5; TR §6, §7.2; H10, H14.
- **Contracts:** C-DEC (AHE-0004 acceptance authority); C-DOC (position statement); X-9; H10, H14.
- **Depends:** AHS-W1-01.
- **Results:** AHE-0004 acceptance record; historical finding position statement (feeds AHS-W1-05 and the N6 statement of AHS-W8-05).
- **Acceptance:** AHE-0004 is accepted or rejected by record citing the R01–R04 witnesses; the position statement lists each item with its current record and source; historical FAIL records remain FAIL; no history, historical ticket or report is rewritten.
- **Evidence:** V-DEC; V-DOC.
- **Sources:** W1Q current state §3–§5; HIST A2, Part B; REG §6; RM §14.

#### AHS-W1-05 W1 independent certification and formal acceptance
- **Legacy refs:** AHE-W1-01..05; AHE-G1 (evidence closure); AHE-G2; W1D-1, W1D-7; OD-AHE-08; LG-04; LG-15; OQ-09; OQ-28; AHI-ADAS-10.1..10.14 (LAB scope); AHI-ADAS-20.5, 20.11 (configuration-only); AHI-ADAS-40.1 (W1 scope).
- **Goal:** W1 is independently certified at one SHA, and AHE-W1-01..05 are formally accepted, closing the AHE-G1 evidence and accepting AHE-G2 in LAB scope.
- **Scope:** certification of the complete executable baseline–propose–probe–select loop without production effects, at the candidate SHA of AHS-W1-03, using the witness matrix of AHS-W1-01; the W1D-7 judgement recorded (test-owned execution port sufficient for W1 LAB; production port mandatory before W7); ADAS 10.x obligation statuses set by evidence.
- **Requirements:** RM §12 W1, §13 AHE-G1/AHE-G2; H5, H6, H7.
- **Contracts:** C-AUD (certification authority); C-DEC (formal acceptance); C-RUN (W1 qualification run).
- **Depends:** AHS-W1-01; AHS-W1-02; AHS-W1-03; AHS-W1-04.
- **Results:** W1-CERT SHA; certification report; formal acceptance of AHE-W1-01..05; AHE-G1 evidence closed; AHE-G2 accepted (LAB).
- **Acceptance:** an independent certification report at W1-CERT gives a per-package verdict for AHE-W1-01..05 and a per-row verdict for the witness matrix; the authority records formal acceptance of AHE-W1-01..05, AHE-G1 evidence closure and AHE-G2 acceptance, each stating LAB scope.
- **Evidence:** V-AUD; V-DEC; V-RUN.
- **Sources:** RM §9 W1, §12, §13; W1Q current state §5; REG §2, §3.

#### AHS-W1-06 AHE-0004 accepted for W2 entry
- **Legacy refs:** AHE-0004 R01–R04; RM §10 W2 first stage; RC-4.
- **Goal:** the first W2 stage (AHS-W2-01) starts only on a recorded positive AHE-0004 decision; the completion of AHS-W1-04, which records either outcome, never stands for it.
- **Scope:** reading and citing the AHE-0004 decision record of AHS-W1-04. This task makes no decision, requests none and changes no record; the decision and its authority stay those of AHS-W1-04 (C-DEC, H14). Until a record states ACCEPTED, the orchestrator holds the task with the goal engine's existing Operator wait on it (`operator AHE-0004 accepted`), which only that record resolves, and in any case never accepts the task without that record; a REJECTED record, or none, leaves the task open and AHS-W2-01 blocked, while tasks that do not depend on it stay runnable.
- **Requirements:** RM §10 (AHE-0004 accepted before the first W2 stage).
- **Contracts:** C-DEC (read only; the AHE-0004 acceptance authority is unchanged); H14; X-9.
- **Depends:** AHS-W1-04.
- **Results:** reference (path and SHA) to the AHE-0004 ACCEPTED record, the W2 entry condition of AHS-W2-01.
- **Acceptance:** the AHE-0004 decision record of AHS-W1-04 states ACCEPTED, recorded by the AHE-0004 acceptance authority and citing the R01–R04 witnesses; a REJECTED record or no record does not meet this criterion.
- **Evidence:** V-DEC (the cited record).
- **Sources:** RM §10; W1Q current state §3–§5.

### Stage W2 – Propose–Probe–Compose and controller integration

**Entry:** AHS-W1-06 (AHE-0004 recorded as ACCEPTED) for AHS-W2-01, a recorded decision, not a certification; none for implementing the other tasks. AHS-W2-09 is given in the consolidated qualification. **Exit:** W2-CERT (RM §12 W2): independently verified Propose–Probe–Compose behaviour with a positive witness covering propose, probe, compose, select and restart, and independent certification of the W2 exit. The production controller integration (AHS-W2-06) wires the W3, W4 and W5 components into one controller path; it is not part of W2-CERT and is a prerequisite of W7 measurement. The W2 code (`w2_search.py`, `w2_store.py`, `composition.py`, `strategies.py`, `static_gate.py`) is on `development`; these tasks requalify and integrate it.

#### AHS-W2-01 Invariant and domain refinement with static gate completion
- **Legacy refs:** AHE-W2-01; W2-B01; OD-AHE-W2; OP-4; OP-5; LG-09; W2D-1′, W2D-4; AHI-ADAS-20.5, 20.7, 20.8 (configuration part), 20.9, 20.11, 20.12; AS static checks (scenario mapping, prompt asset, schema); AS no hidden network access; OQ-07.
- **Goal:** the static gate validates every admitted configuration surface before evaluation, including capability, tool policy, forbidden configuration references, scenario mapping, prompt asset and schema checks, and domain deltas are refused outside their task class and tenant.
- **Scope:** completion of `static_gate.py` for 20.7, 20.8 (configuration part), 20.9 and the AS static checks; a no-network check for candidate configuration; domain delta binding to task class and tenant; W1 digests and rows unchanged (OQ-07).
- **Requirements:** RM §9 W2, §7.2; TR §7.2 (domain delta rejection; W1 digests unchanged), §4 (static checks; no hidden network); PS 20.5–20.12.
- **Contracts:** C-PROD; AHE-I1, AHE-I2; H5 (configuration-only is not scaffold).
- **Depends:** AHS-W1-06.
- **Results:** completed static gate; tests; 20.x statuses set by evidence.
- **Acceptance:** for each check, a seeded violating candidate is rejected before any execution dispatch, with a structured reason and an archive record; a valid candidate passes; a domain delta for another task class or tenant is refused; W1 serialized records and bundle digests are byte-identical to those at the pinned pre-W2 W1 baseline SHA recorded by this task (re-checked at W1-CERT by AHS-W1-05).
- **Evidence:** V-PROD.
- **Sources:** RM §9 W2; TR §3 (20.x), §4, §7.2; PS phase 20.

#### AHS-W2-02 Bounded multiple candidate proposal
- **Legacy refs:** AHE-W2-02; W2-B02; W2D-3, W2D-4; AHI-ADAS-40.2, 40.7, 40.8; OQ-17.
- **Goal:** the rule-based strategy proposes up to the W2D-4 cap of distinct candidates per search, rejecting duplicate and baseline-equivalent proposals, with an `AgentDesignContext` carrying scope, objective and baseline.
- **Scope:** qualification of `AgentDesignStrategy` and `RuleBasedVariantStrategy`; the `AgentDesignContext` model (40.2) used by strategies; caps of at most 3 candidates, 4 roots, 1 iteration and width 2 (W2D-4); rule-based only (W2D-3).
- **Requirements:** RM §9 W2; TR §7.2 (distinct candidates up to the cap); PS 40.2, 40.7, 40.8.
- **Contracts:** C-PROD; H11.
- **Depends:** none; soft: AHS-W2-01; AHS-W1-05.
- **Evidence inputs:** AHS-W2-01; AHS-W1-05.
- **Results:** qualified strategy; context model; tests.
- **Acceptance:** a search never proposes more candidates than the cap; duplicate and baseline-equivalent proposals are not admitted; the context is the only source of scope for proposal, and a foreign scope is refused.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W2; TR §6 (W2D-3, W2D-4), §7.2; PS phase 40.

#### AHS-W2-03 Sequential and parallel probing under the existing budget authority
- **Legacy refs:** AHE-W2-03; W2-B02; W2D-1′ (`max_parallel_nodes` in {1, 2, 4}); OQ-10, OQ-13; AHI-ADAS-40.3, 40.4.
- **Goal:** candidate arms run sequentially or in parallel with per-arm reservation and serial reconciliation inside the existing budget authority, and both modes yield equivalent evidence.
- **Scope:** per-arm child grants; only trial execution runs in parallel; an unknown-accounting arm blocks new admission; comparability binding (task input, dataset, model settings, per-arm envelope); cancellation and deadline stop dispatch and keep dispatched references.
- **Requirements:** RM §9 W2, §7.3; TR §7.2 (reservation, comparability, equivalence, cancellation, child grants); H11.
- **Contracts:** C-PROD; no second budget authority (X-4); AHE-I10.
- **Depends:** none; soft: AHS-W2-02.
- **Evidence inputs:** AHS-W2-02.
- **Results:** qualified probing; tests for each of 1, 2 and 4 parallel nodes.
- **Acceptance:** a comparability mismatch fails closed before dispatch; every arm has a distinct root ID and no shared state; repeated gate failure stops the search; parallel reservations never exceed the search limit; sequential and parallel runs of the same search produce equivalent evidence apart from timing; one unknown-accounting arm blocks further admission; cancellation keeps dispatched references and dispatches nothing new.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W2; TR §6 (W2D-1′), §7.2; PS 40.3, 40.4.

#### AHS-W2-04 Composition and multi-parent lineage
- **Legacy refs:** AHE-W2-04; W2-B03; AHI-ADAS-10.9..10.12 (lineage), 40.6; AHE-A §5.30 MergeStrategy witness; OQ-12.
- **Goal:** evaluated candidates compose into a new candidate with its own identity, an order-independent composite digest and immutable multi-parent lineage, stored additively.
- **Scope:** conflict rules (same-field conflict, unevaluated or unsupported parent, cross-tenant or cross-objective parent refused); `merge_strategy` semantics; additive persistence of composite parents with W1 models unchanged; tenant-isolation verdict on multi-parent lineage; equivalent in-memory and SQLite behaviour.
- **Requirements:** RM §9 W2, §7.2; TR §7.2 (composition rows; separate W2 models; tenant verdict).
- **Contracts:** C-PROD; AHE-I5; H12.
- **Depends:** none; soft: AHS-W2-03.
- **Evidence inputs:** AHS-W2-03.
- **Results:** qualified composition; lineage queries; tenant-isolation verdict.
- **Acceptance:** each conflict class is refused with a structured reason; the composite digest is independent of parent order and differs from every parent; lineage survives restart in SQLite; a cross-tenant parent is refused without exposing its contents.
- **Evidence:** V-PROD; tenant-isolation verdict.
- **Sources:** RM §9 W2; TR §7.2; AHE-A §5.30; PS 10.9–10.12.

#### AHS-W2-05 Composite verification and selection
- **Legacy refs:** AHE-W2-05; W2-B03; AHI-ADAS-40.5, 40.6.
- **Goal:** a composite is validated and evaluated in its own right; ranking keeps rejected candidates, abstains when evidence is insufficient and rejects a regressing composite.
- **Scope:** composite static gate and evaluation; selection outcomes `SELECT_CANDIDATE`, `RETAIN_BASELINE` and `ABSTAIN` (not lifecycle states); the search result model; positive witness propose → probe → compose → select → restart.
- **Requirements:** RM §9 W2, §12 W2; TR §7.2 (composite needs its own evaluation; ranking abstains; positive witness).
- **Contracts:** C-PROD; AHE-I6, AHE-I8.
- **Depends:** none; soft: AHS-W2-04.
- **Evidence inputs:** AHS-W2-04.
- **Results:** positive witness test; regressing-composite negative test; result model.
- **Acceptance:** the positive witness passes end to end, including restart; a composite whose parents succeeded but which itself regresses is rejected; insufficient evidence yields `RETAIN_BASELINE` or `ABSTAIN`; an exhausted budget means no composite is selected; a selection outcome never changes a lifecycle state.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W2, §12; TR §7.2; PS 40.5, 40.6.

#### AHS-W2-06 Controller integration with selection, experience and stopping on the production path
- **Legacy refs:** G-W345; RC-8; R-11 (consumer side); AHI-ADAS-40.1, 40.10; AHE-W2-05 (exit); AHE-W3-04, AHE-W4-03, AHE-W5-03 (integration side); OQ-21, OQ-22.
- **Goal:** one production search controller path runs the full lifecycle of section 1.2 up to selection or abstention: scoped experience retrieval before proposal, W2 proposal and probing on the Execution-owned root composition, W3 multi-criteria and blinded selection, W5 stopping and economic limits, and archival of all outcomes.
- **Scope:** unification of the `search_controller.py` and `w2_search.py` seams so that the W3, W4 and W5 components are mandatory stages of the production controller, not optional hooks; dispatch through AHS-XP-01; accounting through AHS-XP-02; experience retrieval through AHS-W4-03; hook dispatch and lifecycle events at each stage (AHS-W4-01); controller tests.
- **Requirements:** RM §2.2, §9 W2–W5, §10 W7, §12 W3–W5; REG §4 (G-W345, R-11); PS 40.1, 40.10; H3, H4. Wiring of existing components (REUSE/WIRING); not part of the W2 exit certification.
- **Contracts:** C-PROD; no competing controller (X-4); AHE-I2, AHE-I10.
- **Depends:** none; soft: AHS-W2-05; AHS-W3-04; AHS-W4-03; AHS-W5-03; AHS-XP-01; AHS-XP-02.
- **Evidence inputs:** AHS-W2-05; AHS-W3-04; AHS-W4-03; AHS-W5-03; AHS-XP-01; AHS-XP-02.
- **Results:** a single production controller path; integration tests; 40.1 and 40.10 statuses set by evidence.
- **Acceptance:** one integration test runs baseline, retrieval, proposal, validation, parallel probing on the Execution-owned port, composition, re-evaluation and selection in one controller call, and fails if any stage is skipped or a test-owned port is used; W3 and W5 cannot be bypassed on the production path, and W4 retrieval can be switched off only by an explicit, recorded protocol setting (used by the W7 arm without experience), never silently; every stage emits its lifecycle event and archive record.
- **Evidence:** V-PROD; V-XP (ports consumed).
- **Sources:** REG §4; RM §2.2, §10; PS 40.1, 40.10; TR §7.4 (OQ-21, OQ-22 proposals).

#### AHS-W2-07 Scaffold and model-driven strategy treatment
- **Legacy refs:** W2D-2; W2D-3; G-SF; OQ-15; OQ-17; F-AHE-06; AHI-ADAS-20.1..20.4, 20.6, 20.8 (file/path part), 20.10, 40.9.
- **Goal:** the treatment in force for scaffold materialization (AHI-ADAS-20 rows) and the `MetaAgentSearchStrategy` stub (40.9) is stated with its source: deferred under the recorded decisions D-2 (W2D-2) and D-3 (W2D-3), unless the Operator and the ADAS owner have un-deferred them (RM §14.2).
- **Scope:** a treatment table per listed row citing D-2, D-3 or a later un-deferral record; this task requests no new decision; un-deferral stays reserved to the Operator and the ADAS owner and is taken only if they choose to.
- **Requirements:** RM §14.2 (un-deferring scaffold is reserved to the Operator and the ADAS owner); RM §7.7; PS phase 20, 40.9.
- **Contracts:** C-DOC; H14 (un-deferral reserved).
- **Depends:** none; soft: AHS-W0-02.
- **Evidence inputs:** AHS-W0-02.
- **Results:** treatment table per row 20.1–20.4, 20.6, 20.8 (file/path part), 20.10 and 40.9 (outcome A: un-deferred by record; outcome B: deferral in force).
- **Acceptance:** each listed row cites its treatment source (D-2, D-3 or an un-deferral record); no row is treated as un-deferred without that record.
- **Evidence:** V-DOC.
- **Sources:** RM §9 W2, §14.2; TR §3 (20.x, 40.9), §6 (D-2, D-3), §7.4 (OQ-15, OQ-17).

#### AHS-W2-08 Scaffold bridge and contract-level static checks (conditional outcome)
- **Legacy refs:** AHI-ADAS-20.1..20.4, 20.6, 20.8 (file/path part), 20.10, 20.12 (bridge part), 10.5 (scaffold part), 30.3 (scaffolded candidate), 40.9; AHE-R13, AHE-R15.
- **Goal:** the treatment of AHS-W2-07 is carried out: under outcome A a sandbox-only scaffold bridge with AgentContract validation, forbidden import and path checks and a smoke-test presence check exists through the existing scaffold and sandbox owners; under outcome B nothing is built and the rows keep their current status.
- **Scope:** outcome A (un-deferred): an `AgentScaffoldBridge` facade over the existing scaffold path, sandbox materialization only, pattern validation, output manifest, contract validation, file and path checks, smoke-test presence check, bridge tests, and the 40.9 stub if the un-deferral covers it; outcome B (deferral in force): no work.
- **Requirements:** PS phase 20, 40.9; RM §7.2 (no fabricated scaffold artifacts), §7.7; X-3 (no platform source change by candidates).
- **Contracts:** C-PROD (outcome A); X-4 (no second scaffold mechanism); H5.
- **Depends:** none; soft: AHS-W2-07; AHS-W2-01; AHS-W1-05.
- **Evidence inputs:** AHS-W2-07; AHS-W2-01; AHS-W1-05.
- **Results:** outcome A: bridge and tests; outcome B: none (the AHS-W2-07 table is the record).
- **Acceptance:** outcome A: a scaffolded candidate materializes only in the sandbox, a forbidden import or path is rejected before evaluation, a missing smoke test is rejected, and no file outside the sandbox changes; outcome B: no scaffold code is added and the AHS-W2-07 table cites the deferral in force.
- **Evidence:** V-PROD (outcome A); V-DOC of AHS-W2-07 (outcome B).
- **Sources:** PS phase 20; RM §7.2, §7.7, §14.2.

#### AHS-W2-09 W2 exit certification
- **Legacy refs:** AHE-W2-01..05; W2 exit; AHE-G3 (W2 part); OQ-08.
- **Goal:** the W2 exit is independently certified at one SHA.
- **Scope:** certification of the evidence of AHS-W2-01..05 and AHS-W2-08, including the positive witness (AHS-W2-05), tenant-isolation negatives and W6-control negatives (foreign scope, poisoned draft, gate bypass) without claiming AHI-ADAS-90; a CI run collecting the ADAS tests (AHS-W1-02).
- **Requirements:** RM §12 W2, §14.2; TR §7.2.
- **Contracts:** C-AUD; C-RUN; H7.
- **Depends:** AHS-W1-05; AHS-W2-01; AHS-W2-02; AHS-W2-03; AHS-W2-04; AHS-W2-05; AHS-W2-08.
- **Results:** W2-CERT SHA; certification report; formal acceptance of AHE-W2-01..05.
- **Acceptance:** an independent certification report at W2-CERT gives a per-package verdict for AHE-W2-01..05; the authority records formal acceptance; no ADAS phase is recorded closed by W2 alone; the execution-budget regression set is not narrowed and is collected by CI (or replay evidence formally accepted, OQ-08).
- **Evidence:** V-AUD; V-RUN; V-DEC.
- **Sources:** RM §12 W2; TR §7.2.

### Stage W3 – Evaluation and candidate selection

**Entry:** none for implementation; AHS-W3-05 is given in the consolidated qualification. **Exit:** AHE-G3 accepted: selection cannot override mandatory failures and supports explicit abstention; it uses multiple criteria, blinded pairwise comparison and rubric assessment with uncertainty, rejects improvements that come from evaluation leakage, overfitting or measurement noise, and keeps rejected candidates and their reasons.

#### AHS-W3-01 Multi-criteria evaluation on canonical evidence
- **Legacy refs:** AHE-W3-01; AHI-ADAS-30.1, 30.2, 30.3, 30.4, 30.6 (vector part), 30.7; AHE-R08, AHE-R09.
- **Goal:** every candidate and baseline arm is scored on a multi-criteria vector (deterministic and business criteria, task quality, output completeness, safety, cost, latency, reliability, human intervention, evidence quality and uncertainty) computed by the canonical Evaluation owner from the execution records of AHS-XP-01.
- **Scope:** `SearchEvaluator` and `DatasetSelector` over the existing evaluation engine; comparison of baseline and candidate on the same frozen dataset partition; per-criterion thresholds and hard safety constraints; insufficient sample size leads to abstention; evaluation never runs on a test-owned port on the production path.
- **Requirements:** RM §9 W3, §7.3; PS 30.1–30.4, 30.6, 30.7; H4, H9.
- **Contracts:** C-PROD; no second evaluation engine (X-4); AHE-I6, AHE-I7.
- **Depends:** none; soft: AHS-W2-03; AHS-XP-01.
- **Evidence inputs:** AHS-W2-03; AHS-XP-01.
- **Results:** evaluator integration; vector model; tests.
- **Acceptance:** every criterion of the vector is reported per arm with its uncertainty; negative and adversarial scenario pass rates are captured from executed scenarios, not synthesized (30.5); a candidate better on quality but violating a hard safety constraint is rejected; a candidate and its baseline are evaluated on the same dataset partition identified by digest; fewer samples than the declared minimum yield abstention; every score references canonical execution and evaluation records.
- **Evidence:** V-PROD.
- **Sources:** RM §7.3, §9 W3; PS phase 30; TR §3, §7.3.

#### AHS-W3-02 Blinded pairwise comparison
- **Legacy refs:** AHE-W3-02; AHI-ADAS-30.8 (comparison part); OQ-19 (blinding map custody, proposal).
- **Goal:** pairwise comparisons of baseline and candidate outputs are blinded to arm identity and position, and their verdicts carry uncertainty.
- **Scope:** blinding of arm identity, configuration and order; position-swap repetition; agreement and uncertainty reporting; reuse of the existing evaluation judge path.
- **Requirements:** RM §9 W3, §7.3.
- **Contracts:** C-PROD; AHE-I6.
- **Depends:** none; soft: AHS-W3-01.
- **Evidence inputs:** AHS-W3-01.
- **Results:** blinded comparison; tests.
- **Acceptance:** the comparator input contains no arm identity or configuration field; a position swap is executed and disagreement is reported as uncertainty; a judge outage yields abstention, not a default win.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W3; TR §7.4.

#### AHS-W3-03 Open-ended task rubric assessment
- **Legacy refs:** AHE-W3-03; OQ-18 (live model assessment needs spend authorization).
- **Goal:** open-ended tasks receive rubric-based advisory assessment with a versioned rubric, reported uncertainty and independent evidence; the assessment never overrides a mandatory deterministic or safety failure.
- **Scope:** versioned rubric bound to the objective; rubric score and confidence; assessment calls accounted through AHS-XP-02 when available, otherwise through the per-run budget; a deterministic LAB assessor unless live model assessment has its spend authorization (OQ-18).
- **Requirements:** RM §9 W3, §7.3.
- **Contracts:** C-PROD; C-DEC (OQ-18 spend authorization, if live assessment is used); H11.
- **Depends:** none; soft: AHS-W3-01.
- **Evidence inputs:** AHS-W3-01.
- **Results:** rubric assessment; tests.
- **Acceptance:** each assessment records rubric version, score and confidence; a candidate failing a mandatory criterion is rejected whatever its rubric score; a changed rubric version makes earlier assessments non-comparable and the selector refuses to mix them; assessment consumption appears in the accounting.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W3; TR §7.4.

#### AHS-W3-04 Selection robustness and per-run report
- **Legacy refs:** AHE-W3-04; AHI-ADAS-30.8, 30.10, 30.11, 40.5 (selection part); AS per-run report and objective approval trace (TR §4).
- **Goal:** selection cannot override mandatory failures, is free of order bias, abstains or falls back to the baseline on insufficient evidence, rejects improvements explained by evaluation leakage, overfitting or measurement noise, and every search emits a per-run report that preserves rejected candidates and their reasons.
- **Scope:** leakage check (candidate configuration or proposal input referencing held-out data), overfitting check (improvement on tuning partition not reproduced on a validation partition), noise check (improvement within measured variance); per-run report (30.10) and report persistence (30.11).
- **Requirements:** RM §9 W3, §12 W3; PS 30.8, 30.10, 30.11; H9.
- **Contracts:** C-PROD; AHE-I8.
- **Depends:** none; soft: AHS-W3-02; AHS-W3-03.
- **Evidence inputs:** AHS-W3-02; AHS-W3-03.
- **Results:** robustness checks; per-run report; tests.
- **Acceptance:** a tie keeps the baseline; negative and adversarial scenario results (30.5) feed the per-run report; a candidate with any mandatory failure is never selected; permuting candidate order does not change the selection; insufficient evidence yields explicit abstention or baseline fallback; seeded leakage, overfitting and noise-only candidates are each rejected with their reason recorded; the per-run report lists every candidate with outcome and reason and is retrievable after restart.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W3, §12; PS phase 30.

#### AHS-W3-05 AHE-G3 acceptance
- **Legacy refs:** AHE-G3; AHE-W3-01..04; W3 exit.
- **Goal:** AHE-G3 is accepted on independent evidence covering W2 exit and W3.
- **Scope:** independent review of W2-CERT and AHS-W3-01..04 evidence at one SHA; G3 decision.
- **Requirements:** RM §12 W3, §13 AHE-G3.
- **Contracts:** C-AUD; C-DEC; C-RUN; H7.
- **Depends:** AHS-W2-09; AHS-XP-01; AHS-W3-01; AHS-W3-02; AHS-W3-03; AHS-W3-04.
- **Results:** G3 review report; G3 decision; formal acceptance of AHE-W3-01..04.
- **Acceptance:** an independent review at one SHA gives per-criterion verdicts for the W2 and W3 exit criteria of RM §12 bound to AHE-G3; the authority records AHE-G3 and formal acceptance of AHE-W3-01..04.
- **Evidence:** V-AUD; V-DEC; V-RUN.
- **Sources:** RM §12, §13.

### Stage W4 – Experience and continual improvement

**Entry:** none for implementation; the wave is accepted with W5 in AHS-W5-06. **Exit:** qualified experience is stored through Memory, retrieved by scope before proposal, ranked by applicability, aged and demoted, never auto-promoted, and every use is traceable (RM §12 W4).

#### AHS-W4-01 Experience identity, lifecycle events and hook dispatch
- **Legacy refs:** AHE-W4-01; AHI-ADAS-10.12 (experience part), 30.8 (event part), 50.1, 50.2, 50.5, 50.6, 50.7, 50.8; AHE-R19; AS operator override / human review hook; AS event fields including baseline agent and task class (TR §4); OQ-21.
- **Goal:** each experience record has a stable identity tied to its source search, candidate and evidence, and every search stage emits typed lifecycle events and dispatches hooks through the existing hook and event infrastructure.
- **Scope:** experience record identity and RM §7.4 fields; lifecycle events for each stage of section 1.2; hook dispatch with fail-closed behaviour for mandatory hooks (50.x); an operator-override or human-review hook that cannot bypass gates; event fields per AS including baseline agent and task class; events carry references, not payloads.
- **Requirements:** RM §7.4, §9 W4; PS phase 50; H12.
- **Contracts:** C-PROD; reuse of the existing event bus and hooks (no new event system).
- **Depends:** none; soft: AHS-W1-05; AHS-W0-02.
- **Evidence inputs:** AHS-W1-05; AHS-W0-02.
- **Results:** identity model; event catalogue; hook dispatch; tests.
- **Acceptance:** every stage of a LAB search emits its event with references only; a failing mandatory hook stops the stage fail-closed; the experience identity is deterministic for the same source and differs across tenants.
- **Evidence:** V-PROD.
- **Sources:** RM §7.4, §9 W4; PS phase 50; REG §3.

#### AHS-W4-02 Experience persistence through Memory
- **Legacy refs:** AHE-W4-02; AHI-ADAS-30.9; LG-11; OQ-20.
- **Goal:** only qualified experience (evaluated, selected or rejected with reason, from a completed search with complete evidence) is published to Memory through AHS-XP-03.
- **Scope:** publication of qualified experience; refusal of unqualified or partial records; ADAS-side references; removal of ADAS-owned trusted writes from the production path.
- **Requirements:** RM §2.3, §7.4, §9 W4; H1, H2.
- **Contracts:** C-PROD; C-XP consumed; AHE-I5.
- **Depends:** none; soft: AHS-W4-01; AHS-XP-03; AHS-W3-04.
- **Evidence inputs:** AHS-W4-01; AHS-XP-03; AHS-W3-04.
- **Results:** publication path; tests.
- **Acceptance:** experience from an incomplete or unevaluated search is not published; published experience is found through the Memory port with its evidence references; no production path writes to an ADAS-owned trusted store.
- **Evidence:** V-PROD; V-XP.
- **Sources:** RM §7.4, §9 W4; TR §7.4.

#### AHS-W4-03 Scoped retrieval, applicability and ranking
- **Legacy refs:** AHE-W4-03; AHI-ADAS-30.9 (retrieval part); AHE-R18, AHE-R20.
- **Goal:** before proposal, the controller retrieves experience by tenant, workspace, task class and objective, ranks it by applicability, freshness and evidence strength, and uses it only as proposal input.
- **Scope:** scope filters; applicability and ranking; freshness ageing; retrieved experience never bypasses validation or evaluation; trace of which experience influenced which proposal.
- **Requirements:** RM §2.2, §9 W4; H2, H3.
- **Contracts:** C-PROD; AHE-I5.
- **Depends:** none; soft: AHS-W4-02.
- **Evidence inputs:** AHS-W4-02.
- **Results:** retrieval and ranking; trace; tests.
- **Acceptance:** experience from another tenant or task class is never retrieved; stale experience ranks below fresh experience of equal strength; a proposal derived from experience still passes the static gate and evaluation; the trace links proposal to experience identities.
- **Evidence:** V-PROD.
- **Sources:** RM §2.2, §9 W4.

#### AHS-W4-04 Continual improvement across searches
- **Legacy refs:** AHE-W4-04; AHI-ADAS-40.2 (experience-informed context); AS ProcessPatternMiner as an objective source (TR §4).
- **Goal:** later searches demonstrably use earlier qualified experience, and experience that later underperforms is demoted rather than reused.
- **Scope:** feedback of outcomes onto used experience; demotion and expiry; ProcessPatternMiner as an objective source per AS; no automatic promotion of configuration from experience (H2).
- **Requirements:** RM §9 W4, §12 W4; H1.
- **Contracts:** C-PROD.
- **Depends:** none; soft: AHS-W4-03.
- **Evidence inputs:** AHS-W4-03.
- **Results:** feedback and demotion; tests.
- **Acceptance:** across a set of distinct tasks of the same task class, searches with experience retrieval show a measured effect versus searches without it (with interval) and no safety or mandatory-criterion regression; each later search records which experience it used; experience linked to a later regression is demoted and not retrieved above its threshold; no configuration becomes active as a result of experience alone.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W4, §12.

#### AHS-W4-05 Knowledge quality controls
- **Legacy refs:** AHE-W4-05; AHI-ADAS-50.3, 50.4, 90.1..90.5 (experience part); AS rejected and rolled-back records not silently deleted; AS retention per objective and compaction (TR §4).
- **Goal:** experience is protected against poisoning, contradiction and leakage of sensitive content, with retention and deletion honoured.
- **Scope:** custom evaluator and ranker hooks (50.3, 50.4); provenance verification on publication; contradiction detection between records; redaction of sensitive content before publication; quarantine of suspect records; retention per objective and compaction; rejected and rolled-back records kept within retention; retention and deletion through Memory.
- **Requirements:** RM §9 W4, §7.4; PS 50.3, 50.4; TR §4.
- **Contracts:** C-PROD; H12.
- **Depends:** none; soft: AHS-W4-02.
- **Evidence inputs:** AHS-W4-02.
- **Results:** quality controls; tests.
- **Acceptance:** a custom evaluator hook adds output but cannot mark an unsafe candidate safe (50.3); a custom ranker hook adjusts ranking only within policy constraints (50.4); stale knowledge and counterexamples are not retrieved as trusted; a record under legal hold is not deleted; a failed write is reported explicitly; a record without verifiable provenance is refused; a seeded poisoned record is quarantined and never retrieved; a sensitive field is redacted before publication; deletion in Memory removes the record from retrieval.
- **Evidence:** V-PROD.
- **Sources:** RM §7.4, §9 W4; PS phase 50; TR §4.

### Stage W5 – Adaptive resource optimization

**Entry:** none for implementation; AHS-W5-06 is given in the consolidated qualification (AHE-G4 spans W4 and W5). **Exit:** AHE-G4 accepted: search-wide budgets are enforced through existing authorities, experimentation is bounded and stops early on evidence, model and tool choices are optimized within policy, and economic value is reported with uncertainty.

#### AHS-W5-01 Search-wide budget enforcement
- **Legacy refs:** AHE-W5-01; G-EV; AHI-ADAS-40.3 (budget part), 90.6 (budget part); AHE-R12; AS maximum runtime cost regression and stop conditions (TR §4).
- **Goal:** every search has a declared envelope (tokens, cost, time, parallelism, number of executions and number of candidates) enforced by the existing budget authority through AHS-XP-02; exhaustion stops dispatch and preserves evidence.
- **Scope:** envelope declaration; reservation before dispatch; enforcement on exhaustion; reporting of consumption against envelope; no ADAS-side authority.
- **Requirements:** RM §7.3, §9 W5; H11.
- **Contracts:** C-PROD; C-XP consumed; no second budget authority (X-4).
- **Depends:** none; soft: AHS-XP-02; AHS-W2-03.
- **Evidence inputs:** AHS-XP-02; AHS-W2-03.
- **Results:** enforcement path; tests.
- **Acceptance:** a search whose next arm would exceed the envelope does not dispatch it; aggregate reservations plus consumption never exceed the envelope (hard aggregate limit), including with arms in flight; the execution and candidate counts are enforced like the other limits; the report shows envelope, reserved and consumed values re-derivable from canonical records.
- **Evidence:** V-PROD; V-XP.
- **Sources:** RM §7.3, §9 W5; REG §4.

#### AHS-W5-02 Bounded adaptive experimentation
- **Legacy refs:** AHE-W5-02; AHI-ADAS-30.7 (budget-aware part).
- **Goal:** additional experiments are run only when justified by their expected value, within the envelope and the W2D caps.
- **Scope:** adaptive allocation of trials among candidates; caps from W2D-4 never exceeded; allocation decisions recorded.
- **Requirements:** RM §9 W5; H11.
- **Contracts:** C-PROD.
- **Depends:** none; soft: AHS-W5-01.
- **Evidence inputs:** AHS-W5-01.
- **Results:** adaptive allocation; tests.
- **Acceptance:** allocation never exceeds caps or envelope; each additional experiment records the expected-value justification and its inputs; an experiment with no positive expected value is not dispatched.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W5.

#### AHS-W5-03 Early stopping
- **Legacy refs:** AHE-W5-03; AHI-ADAS-40.4 (stopping part).
- **Goal:** a search terminates deterministically at its defined limits, and stops early when evidence shows no candidate can beat the baseline within remaining budget or when a candidate is dominated, with the stopping reason recorded.
- **Scope:** stopping rules on evidence and remaining budget; dominated-candidate pruning; stop reason in the per-run report.
- **Requirements:** RM §9 W5, §2.2.
- **Contracts:** C-PROD.
- **Depends:** none; soft: AHS-W5-01.
- **Evidence inputs:** AHS-W5-01.
- **Results:** stopping rules; tests.
- **Acceptance:** stops occur and are recorded for an invalid candidate, a safety failure and a reached objective; a seeded hopeless search stops before exhausting its envelope with a recorded reason; a dominated candidate receives no further trials; a stop never discards completed evidence.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W5.

#### AHS-W5-04 Model and tool optimization within policy
- **Legacy refs:** AHE-W5-04; AHI-ADAS-20.9 (model/tool part).
- **Goal:** the search produces evidence-backed recommendations within admitted capabilities, optimizing cost and latency alongside quality; model or tool choices become a variable only after an explicit surface-admission decision (RM §2.4), and a recommendation is never an activation.
- **Scope:** recommendations over admitted surfaces only (W2: `merge_strategy`, `max_parallel_nodes`); any further surface needs its recorded admission decision; allowed-set enforcement; cost and latency criteria in the vector; refusal of non-allowed models or tools.
- **Requirements:** RM §9 W5, §7.2; X-3.
- **Contracts:** C-PROD; X-8 (no new vendors).
- **Depends:** none; soft: AHS-W5-02.
- **Evidence inputs:** AHS-W5-02.
- **Results:** constrained optimization; tests.
- **Acceptance:** a candidate varying a non-admitted surface is rejected by the static gate; a candidate referencing a model or tool outside the allowed set is rejected; a recommendation changes no active configuration; a cheaper candidate with equal quality ranks above a more expensive one.
- **Evidence:** V-PROD.
- **Sources:** RM §7.2, §9 W5.

#### AHS-W5-05 Economic evaluation
- **Legacy refs:** AHE-W5-05; AHI-ADAS-30.6 (economic part).
- **Goal:** each search reports cost per verified successful task and the expected value of its selected outcome with uncertainty, so that experimentation cost can be compared with benefit.
- **Scope:** cost of search; estimated per-task saving or quality gain with interval; no superiority claim beyond the evidence (X-6).
- **Requirements:** RM §9 W5, §11; X-6.
- **Contracts:** C-PROD.
- **Depends:** none; soft: AHS-W5-02; AHS-W3-01.
- **Evidence inputs:** AHS-W5-02; AHS-W3-01.
- **Results:** economic report; tests.
- **Acceptance:** the report shows cost per verified successful task for baseline and selected configuration and search cost re-derivable from canonical records and an interval estimate of benefit; when the interval includes zero the report states no demonstrated benefit; zero verified successes are reported as undefined cost, never as zero or infinity.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W5, §11.

#### AHS-W5-06 AHE-G4 acceptance
- **Legacy refs:** AHE-G4; AHE-W4-01..05; AHE-W5-01..05.
- **Goal:** AHE-G4 is accepted on independent evidence covering W4 and W5.
- **Scope:** independent review of AHS-W4-01..05 and AHS-W5-01..05 at one SHA; G4 decision.
- **Requirements:** RM §12 W4–W5, §13 AHE-G4.
- **Contracts:** C-AUD; C-DEC; C-RUN.
- **Depends:** AHS-W3-05; AHS-XP-02; AHS-XP-03; AHS-W4-01; AHS-W4-02; AHS-W4-03; AHS-W4-04; AHS-W4-05; AHS-W5-01; AHS-W5-02; AHS-W5-03; AHS-W5-04; AHS-W5-05.
- **Results:** G4 review report; G4 decision; formal acceptance of AHE-W4-01..05 and AHE-W5-01..05.
- **Acceptance:** an independent review at one SHA gives per-criterion verdicts for the W4 and W5 exit criteria of RM §12 bound to AHE-G4; the authority records AHE-G4 and formal acceptance of the ten packages.
- **Evidence:** V-AUD; V-DEC; V-RUN.
- **Sources:** RM §12, §13.

### Stage W6 – Enterprise governed evolution

**Entry:** none for implementation; AHS-W6-07 is given in the consolidated qualification, AHS-W6-08 follows it. **Exit:** AHE-G5 accepted: a selected candidate reaches production only through the AHI promotion authority with complete evidence, separate approvals, shadow and canary, consistent activation, verification and rollback; enterprise isolation holds; the production activation position is recorded.

#### AHS-W6-01 Promotion authority wiring
- **Legacy refs:** AHE-W6-01; AHI-ADAS-70.1, 70.2, 70.5, 70.8, 10.6; LG-12; AS promotion thresholds, approval timeout and objective approval trace (TR §4).
- **Goal:** a selected candidate becomes a promotion proposal only through the AHI promotion authority with a durable Governance approval, and ADAS holds no promotion authority.
- **Scope:** ADAS adapter that submits a selected candidate with evidence references to the AHI authority (AHS-XP-04); approval lookup through AHS-XP-07; removal or demotion of ADAS-local promotion modules to adapters; candidate state stays separate from authorized promotion (H1).
- **Requirements:** RM §2.3, §7.6, §9 W6; PS 70.1, 70.2, 70.5, 70.8; H1, H13.
- **Contracts:** C-PROD; C-XP consumed; no second promotion mechanism (X-4).
- **Depends:** none; soft: AHS-XP-04; AHS-XP-07; AHS-W3-04.
- **Evidence inputs:** AHS-XP-04; AHS-XP-07; AHS-W3-04.
- **Results:** adapter; tests; 70.x statuses by evidence.
- **Acceptance:** a selected candidate without a durable approval is refused by the authority; an ADAS code path that would activate configuration without the authority does not exist (negative test); the candidate's lifecycle state changes only by authority decision.
- **Evidence:** V-PROD; V-XP.
- **Sources:** RM §7.6, §9 W6; PS phase 70; REG §4.

#### AHS-W6-02 Promotion evidence completeness
- **Legacy refs:** AHE-W6-02; AHI-ADAS-70.1, 70.2 (evidence part), 10.8.
- **Goal:** every promotion request from ADAS carries the stage-specific mandatory evidence defined by AHS-XP-05, and incomplete requests are refused.
- **Scope:** evidence bundle assembly from canonical references; per-stage completeness; sealed bundle digest.
- **Requirements:** RM §7.6, §9 W6; AHE-I8.
- **Contracts:** C-PROD; C-XP consumed.
- **Depends:** none; soft: AHS-XP-05; AHS-W6-01.
- **Evidence inputs:** AHS-XP-05; AHS-W6-01.
- **Results:** evidence assembly; tests.
- **Acceptance:** for each stage a request missing one mandatory item is refused before submission and by the authority; a complete request passes with a stable bundle digest.
- **Evidence:** V-PROD.
- **Sources:** RM §7.6, §9 W6.

#### AHS-W6-03 Shadow and canary execution
- **Legacy refs:** AHE-W6-03; AHI-ADAS-70.3, 70.4, 50.7 (event part); AS separate shadow, canary and production approvals; OQ-23.
- **Goal:** shadow and canary are qualified in LAB or a controlled harness (no production exposure; OQ-23, RM §14.2): an approved candidate runs in shadow without effects and then in a bounded canary under separate approvals restricted to an explicit canary tenant allow-list, with automatic stop on guardrail breach.
- **Scope:** shadow execution on replayed or controlled-harness traffic without effects; canary tenant allow-list with no default broad rollout (TR §7.3); canary percentage and duration bounded by approval; guardrail metrics; automatic abort; events for every transition.
- **Requirements:** RM §9 W6; PS 70.3, 70.4; TR §4.
- **Contracts:** C-PROD; reuse of existing rollout mechanisms (no new rollout system).
- **Depends:** none; soft: AHS-W6-01.
- **Evidence inputs:** AHS-W6-01.
- **Results:** shadow and canary integration; tests.
- **Acceptance:** all runs are LAB or controlled-harness runs with no production traffic or tenant exposure; shadow produces no external effect; a tenant outside the canary allow-list is never included; canary cannot start without its own approval; a seeded guardrail breach aborts the canary and restores the previous version; every transition emits an event.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W6; PS phase 70; TR §4.

#### AHS-W6-04 Activation consistency
- **Legacy refs:** AHE-W6-04; AHI-ADAS-70.6, 70.7.
- **Goal:** activation of a promoted configuration is transactional through AHS-XP-06, and the active production configuration is always one recorded version.
- **Scope:** ADAS-side use of operation identity, expected version and idempotency; bundle-to-version binding (70.6); post-activation identity check (70.7).
- **Requirements:** RM §7.6, §9 W6; PS 70.6, 70.7.
- **Contracts:** C-PROD; C-XP consumed.
- **Depends:** none; soft: AHS-XP-06; AHS-W6-01.
- **Evidence inputs:** AHS-XP-06; AHS-W6-01.
- **Results:** activation integration; tests.
- **Acceptance:** the activated version digest equals the approved bundle digest; a stale-version activation is refused; a repeated activation is idempotent.
- **Evidence:** V-PROD.
- **Sources:** RM §7.6; PS phase 70.

#### AHS-W6-05 Post-activation verification and rollback
- **Legacy refs:** AHE-W6-05; AHI-ADAS-70.9, 70.10, 70.11, 50.7 (rollback event); AHE-R23; AS verification window and rollback triggers; AS rollback failure handling (TR §4).
- **Goal:** after activation the production configuration is verified against its expected behaviour, and a failed verification or an operator request rolls back to the recorded previous version.
- **Scope:** verification through the existing verification loop; automatic rollback on failure; manual rollback; rollback lineage and events.
- **Requirements:** RM §9 W6, §12 W6; PS 70.9–70.11.
- **Contracts:** C-PROD; C-XP consumed.
- **Depends:** none; soft: AHS-W6-04.
- **Evidence inputs:** AHS-W6-04.
- **Results:** verification and rollback; tests.
- **Acceptance:** a seeded failing verification triggers rollback to the previous version within the declared window; manual rollback restores the previous version; lineage records both activation and rollback; after a restart during verification or rollback the ADAS side resumes with the same authority reference and lineage, and recovery grants no new authority.
- **Evidence:** V-PROD.
- **Sources:** RM §9 W6; PS phase 70.

#### AHS-W6-06 Enterprise isolation and ADAS-90 hardening
- **Legacy refs:** AHE-W6-06; AHI-ADAS-70.12, 90.1..90.9; AS no hidden network access; PS §9 closeout criteria (hardening).
- **Goal:** tenant, workspace and data isolation, permission checks, poisoning and adversarial resistance, audit, retention and security hardening of the adaptive harness meet the AHI-ADAS-90 obligations on the production path.
- **Scope:** isolation across search, evidence, experience and promotion; access control on every port; audit trail completeness; secrets never in configuration, logs or evidence; retention; 90.1–90.9 statuses by evidence.
- **Requirements:** RM §9 W6, §15 (AHI-ADAS-90); PS 70.12, phase 90; H12.
- **Contracts:** C-PROD; X-8.
- **Depends:** none; soft: AHS-W6-05; AHS-W4-05; AHS-W5-01.
- **Evidence inputs:** AHS-W6-05; AHS-W4-05; AHS-W5-01.
- **Results:** hardening; tenant-isolation tests; audit completeness check.
- **Acceptance:** cross-tenant and over-permission access attempts at each port are refused; seeded poisoning and adversarial candidates are rejected; every promotion and activation has a complete audit record; a seeded secret in candidate configuration is rejected; each of 90.1–90.9 has evidence or a recorded deferral.
- **Evidence:** V-PROD; V-AUD (isolation verdict).
- **Sources:** RM §9 W6, §15; PS phase 90.

#### AHS-W6-07 AHE-G5 acceptance
- **Legacy refs:** AHE-G5; AHE-W6-01..06.
- **Goal:** AHE-G5 is accepted on independent evidence covering W6.
- **Scope:** independent review of AHS-W6-01..06 and the consumed XP foundations at one SHA; G5 decision.
- **Requirements:** RM §12 W6, §13 AHE-G5.
- **Contracts:** C-AUD; C-DEC; C-RUN.
- **Depends:** AHS-XP-04; AHS-XP-05; AHS-XP-06; AHS-XP-07; AHS-W6-01; AHS-W6-02; AHS-W6-03; AHS-W6-04; AHS-W6-05; AHS-W6-06.
- **Results:** G5 review report; G5 decision; formal acceptance of AHE-W6-01..06.
- **Acceptance:** an independent review at one SHA gives per-criterion verdicts for the W6 exit criteria of RM §12 bound to AHE-G5; the authority records AHE-G5 and formal acceptance of AHE-W6-01..06.
- **Evidence:** V-AUD; V-DEC; V-RUN.
- **Sources:** RM §12, §13.

#### AHS-W6-08 Production activation position
- **Legacy refs:** X-7; OQ-23; RM §14.2 (production enablement reserved).
- **Goal:** the production activation position after AHE-G5 is recorded: production activation stays prohibited (RM §14.2) unless the AHI and Governance owners and the Operator decide otherwise for a named scope.
- **Scope:** record of the position in force at AHE-G5 with its source; an Operator decision with scope, options and consequence only if the Operator chooses to take one; no production configuration change by this task.
- **Requirements:** RM §14.2; X-7.
- **Contracts:** C-DOC; C-DEC only for an Operator decision; H14.
- **Depends:** AHS-W6-07.
- **Results:** activation position record.
- **Acceptance:** the activation position is recorded with its source (prohibition in force, or an Operator decision with scope); no production configuration changes without an Operator decision; no decision is required for closure.
- **Evidence:** V-DOC (V-DEC if an Operator decision exists).
- **Sources:** RM §14.2.

### Stage W7 – Behavioral qualification

**Entry:** AHS-W0-02 for the protocol (AHS-W7-01); runners and data are prepared in phase A. Measured runs (AHS-W7-02 onward) need the recorded protocol freeze and W7-PIN (section 1.8b, phase D), AHS-XP-01, AHS-XP-02, AHS-W2-06, AHS-W2-09, AHS-W3-05 and AHS-W5-06; AHS-W7-04 also needs AHS-XP-03. **Exit:** AHE-G6 accepted: a frozen protocol measured control, adaptive and adaptive-plus-experience arms on real root execution with holdout and safety checks, and the business value dossier states only what the evidence supports.

#### AHS-W7-01 Frozen measurement protocol
- **Legacy refs:** AHE-W7-01; W7D-1..W7D-5, W7D-8; OQ-24; OQ-25; LG-13.
- **Goal:** the W7 measurement protocol is approved by the Architect and frozen before any measurement run (RM §14.2).
- **Scope:** protocol content covering task set and holdout (W7D-1), metrics and numeric thresholds (W7D-2), sample size and statistics (W7D-3), arms and comparison rules (W7D-4), budget (W7D-5), reporting, claim rules and independent evaluator (W7D-8); Architect approval; protocol digest.
- **Requirements:** RM §9 W7, §11; W7Q decision package; X-6.
- **Contracts:** C-DEC (Architect approval); C-DOC.
- **Depends:** AHS-W0-02.
- **Results:** approved and frozen protocol with digest.
- **Acceptance:** the Architect approval of the protocol, sample size and numeric thresholds is recorded (RM §14.2) and covers the W7D-1..W7D-5 and W7D-8 content; the protocol digest is recorded before the first measurement run; any later change creates a new protocol version and invalidates earlier runs for G6.
- **Evidence:** V-DEC; V-DOC.
- **Sources:** W7Q decision package; RM §9 W7, §11.

#### AHS-W7-02 Baseline and budget-matched control measurement
- **Legacy refs:** AHE-W7-02; W7-PIN; W7D-6.
- **Goal:** the control arm (current production configuration, no adaptation) is measured under the frozen protocol on real root execution, budget-matched to the adaptive arms and with repeated-baseline runs that measure baseline variance.
- **Scope:** pinned SHA (W7-PIN); real root execution through AHS-XP-01; accounting through AHS-XP-02; raw records retained.
- **Requirements:** RM §9 W7; protocol of AHS-W7-01; H4.
- **Contracts:** C-RUN; C-XP consumed.
- **Depends:** AHS-W7-01; AHS-XP-01; AHS-XP-02; AHS-W2-06; AHS-W2-09; AHS-W3-05; AHS-W5-06.
- **Results:** control measurement at W7-PIN.
- **Acceptance:** the run references the protocol digest and W7-PIN, uses the Execution-owned port for every task, matches the adaptive arms' budget, includes the repeated-baseline runs the protocol requires, and retains raw records re-derivable to the reported metrics.
- **Evidence:** V-RUN.
- **Sources:** RM §9 W7; W7Q.

#### AHS-W7-03 Adaptive arm measurement
- **Legacy refs:** AHE-W7-03.
- **Goal:** the adaptive arm (search and selection without experience) is measured under the frozen protocol.
- **Scope:** same task set, pin and budget rules as AHS-W7-02; selected configurations evaluated on the holdout only after selection.
- **Requirements:** RM §9 W7; protocol.
- **Contracts:** C-RUN.
- **Depends:** AHS-W7-01; AHS-XP-01; AHS-XP-02; AHS-W2-06; AHS-W2-09; AHS-W3-05; AHS-W5-06; soft: AHS-W7-02.
- **Evidence inputs:** none beyond Depends (interleaved arms of one protocol).
- **Results:** adaptive measurement.
- **Acceptance:** the run references the protocol digest and W7-PIN; no holdout task is visible to search or selection; raw records are retained.
- **Evidence:** V-RUN.
- **Sources:** RM §9 W7; W7Q.

#### AHS-W7-04 Adaptive plus experience arm measurement
- **Legacy refs:** AHE-W7-04; W7D-7.
- **Goal:** the adaptive arm with experience retrieval is measured under the frozen protocol using Memory-published LAB experience.
- **Scope:** experience through AHS-XP-03 under the W7D-7 consent; no experience derived from holdout tasks.
- **Requirements:** RM §9 W7; protocol; H2.
- **Contracts:** C-RUN; C-XP consumed.
- **Depends:** AHS-W7-01; AHS-XP-01; AHS-XP-02; AHS-XP-03; AHS-W2-06; AHS-W2-09; AHS-W3-05; AHS-W5-06; soft: AHS-W7-02; AHS-W7-03.
- **Evidence inputs:** none beyond Depends (interleaved arms of one protocol).
- **Results:** adaptive-plus-experience measurement.
- **Acceptance:** the run references the protocol digest and W7-PIN; every used experience record is traceable and none derives from holdout tasks; raw records are retained.
- **Evidence:** V-RUN.
- **Sources:** RM §9 W7; W7Q.

#### AHS-W7-05 Holdout and safety evaluation
- **Legacy refs:** AHE-W7-05.
- **Goal:** an evaluator independent of the search confirms results on the holdout set without evaluation contamination, and negative safety evidence shows no degradation beyond protocol thresholds.
- **Scope:** holdout evaluation of selected configurations; safety and regression metrics per protocol.
- **Requirements:** RM §9 W7, §11; protocol.
- **Contracts:** C-RUN.
- **Depends:** AHS-W7-01; AHS-W7-02; AHS-W7-03; AHS-W7-04.
- **Results:** holdout and safety report.
- **Acceptance:** the evaluator is independent of the search and of the implementers (W7D-8); holdout results of every adaptive arm, including the experience arm, and safety metrics are reported against the protocol thresholds with intervals; any threshold breach is reported as such.
- **Evidence:** V-RUN.
- **Sources:** RM §9 W7, §11.

#### AHS-W7-06 Business value dossier
- **Legacy refs:** AHE-W7-06; X-6.
- **Goal:** a dossier compares the three arms under the protocol and states only claims supported by the evidence.
- **Scope:** quality, cost, latency, success and intervention analysis with intervals; negative findings and limitations; claims checked against W7D-8 rules.
- **Requirements:** RM §9 W7, §11; X-6.
- **Contracts:** C-DOC; C-AUD (claim check).
- **Depends:** AHS-W7-04; AHS-W7-05.
- **Results:** dossier.
- **Acceptance:** every claim cites measurement records and passes the W7D-8 claim rules; where an interval includes no effect the dossier says so.
- **Evidence:** V-DOC; V-AUD.
- **Sources:** RM §9 W7, §11; W7Q.

#### AHS-W7-07 AHE-G6 acceptance
- **Legacy refs:** AHE-G6; AHE-W7-01..06; LG-06.
- **Goal:** AHE-G6 is accepted on independent review of the W7 protocol, runs and dossier.
- **Scope:** independent review at W7-PIN; G6 decision.
- **Requirements:** RM §12 W7, §13 AHE-G6.
- **Contracts:** C-AUD; C-DEC.
- **Depends:** AHS-W7-06.
- **Results:** G6 review report; G6 decision; formal acceptance of AHE-W7-01..06.
- **Acceptance:** an independent review gives per-criterion verdicts for the W7 exit criteria of RM §12 bound to AHE-G6; the authority records AHE-G6 and formal acceptance of AHE-W7-01..06.
- **Evidence:** V-AUD; V-DEC.
- **Sources:** RM §12, §13.

### Stage W8 – Consumer adoption and closure

**Entry:** none for implementing AHS-W8-01..03, whose Acceptance is judged on W7 evidence (RM §10 W8); AHS-W7-07, AHS-W6-07 and AHS-W6-08 for AHS-W8-04 onward. **Exit:** AHE-G7 accepted on a final audit, the reference business scenario uses the adaptive harness through its public contracts, and the closure decision is recorded.

#### AHS-W8-01 Consumer contracts
- **Legacy refs:** AHE-W8-01; LG-14; OQ-26.
- **Goal:** consumers use the adaptive harness only through documented public contracts (search request, result, experience retrieval, promotion proposal), versioned and stable.
- **Scope:** public contract definitions and version policy; contract tests; no consumer import of internal modules (layer boundaries).
- **Requirements:** RM §9 W8, §7.1; AGENTS.md boundaries.
- **Contracts:** C-PROD; C-DOC.
- **Depends:** none; soft: AHS-W7-07.
- **Evidence inputs:** AHS-W7-07.
- **Results:** contracts; contract tests.
- **Acceptance:** contract tests pass; records written before the contract version remain readable; an import-boundary check fails if a consumer imports an internal ADAS module.
- **Evidence:** V-PROD; V-GATE.
- **Sources:** RM §7.1, §9 W8.

#### AHS-W8-02 Intelligence program integration
- **Legacy refs:** AHE-W8-02; II-W7; LG-14.
- **Goal:** the Intelligence program consumes the adaptive harness through the contracts of AHS-W8-01, accepted by its owner.
- **Scope:** consumer integration owned by the Intelligence owner; integration test.
- **Requirements:** RM §9 W8, §10.
- **Contracts:** C-XP (Intelligence owner).
- **Depends:** none; soft: AHS-W8-01; AHS-W7-07; AHS-W7-06.
- **Evidence inputs:** AHS-W8-01; AHS-W7-07; AHS-W7-06.
- **Results:** integration; owner acceptance.
- **Acceptance:** an integration test runs an Intelligence scenario through the public contract; each II-W7-01..06 mapping row cites its W7 evidence (AHE-A §5.13); the owner records acceptance at an exact SHA.
- **Evidence:** V-XP.
- **Sources:** RM §9 W8, §10.

#### AHS-W8-03 Scenario Factory integration
- **Legacy refs:** AHE-W8-03.
- **Goal:** the Scenario Factory produces adaptive-harness scenarios through the public contracts, accepted by its owner.
- **Scope:** scenario templates for search and experience use; integration test.
- **Requirements:** RM §9 W8, §10.
- **Contracts:** C-XP (Scenario Factory owner).
- **Depends:** none; soft: AHS-W8-01; AHS-W7-07.
- **Evidence inputs:** AHS-W8-01; AHS-W7-07.
- **Results:** scenario integration; owner acceptance.
- **Acceptance:** no duplicate scenario harness is introduced; a generated scenario runs through the public contract; the owner records acceptance at an exact SHA.
- **Evidence:** V-XP.
- **Sources:** RM §9 W8, §10.

#### AHS-W8-04 Reference business scenario
- **Legacy refs:** AHE-W8-04.
- **Goal:** one reference business scenario measures end-to-end adaptive benefit and runs the full lifecycle of section 1.2 end to end in LAB, from search to an authorized promotion proposal, with no production effect unless AHS-W6-08 enabled it.
- **Scope:** scenario execution; evidence of each of the five states kept separate (H1).
- **Requirements:** RM §2.2, §2.3, §9 W8.
- **Contracts:** C-RUN; C-PROD.
- **Depends:** AHS-W8-01; AHS-W8-02; AHS-W8-03; AHS-W7-07; AHS-W6-07; AHS-W6-08.
- **Results:** scenario run and report.
- **Acceptance:** the scenario report states the end-to-end adaptive benefit measured against the baseline with an interval (or no demonstrated benefit) under the W7 protocol rules; it shows each lifecycle stage and each of the five states with separate records; no state is inferred from another.
- **Evidence:** V-RUN.
- **Sources:** RM §2.2, §2.3, §9 W8.

#### AHS-W8-05 Final audit and AHE-G7
- **Legacy refs:** AHE-W8-05; AHE-G7; FINAL-AUDIT; AHI-ADAS-90.10; AHE-W8-01..04.
- **Goal:** an independent final audit confirms every closure criterion of Part IV, and AHE-G7 is accepted.
- **Scope:** audit of all gates, wave exits, closure criteria N1–N5 and audit checks N7–N14, AHI integrity, five-state separation, history preservation and claims; the N6 position statement (position of the ADAS obligations not yet `ACCEPTED` (Appendix A.1), open historical findings from AHS-W1-04, AHI integrity obligations); 90.10 final readiness statement.
- **Requirements:** RM §13 AHE-G7, §15; Part IV.
- **Contracts:** C-AUD; C-DEC.
- **Depends:** AHS-W8-04; AHS-W7-07; AHS-W6-07; AHS-W6-08; AHS-W5-06; AHS-W3-05; AHS-W2-09; AHS-W2-07; AHS-W2-06; AHS-W1-06; AHS-W1-05; AHS-W0-03.
- **Results:** final audit report; G7 decision.
- **Acceptance:** the final audit gives a verdict for each closure criterion N1–N5 and each audit check N7–N14 at one SHA; the N6 position statement is prepared as information, not as a verdict item; the authority records AHE-G7.
- **Evidence:** V-AUD; V-DEC.
- **Sources:** RM §13, §15.

#### AHS-W8-06 Closure decision package
- **Legacy refs:** AHE closure; RM §15.
- **Goal:** the closure decision is recorded on the roadmap §15 criteria (N1–N5) as evidenced by the final audit.
- **Scope:** closure package listing gates, acceptances, limitations, the production activation position (AHS-W6-08) and the N6 position statement.
- **Requirements:** RM §15; X-7.
- **Contracts:** C-DEC.
- **Depends:** AHS-W8-05; AHS-W6-08.
- **Results:** closure decision.
- **Acceptance:** the closure decision is recorded citing the final audit; the N6 position statement accompanies the decision as information and settles none of the listed items.
- **Evidence:** V-DEC.
- **Sources:** RM §15.

## Part III – Dependency graph and return rules

### 3.1 Graph

Hard edges only; soft edges are in the task blocks.

```text
W0-01 -> W0-02 -> XP-01..05, XP-07, W7-01 ;  XP-04 -> XP-06
W0-02 -> W0-03 -> W1-01 -> W1-04 -> W1-05, W1-06 ;  W0-03 -> W1-02 -> W1-03 -> W1-05
W1-06 -> W2-01   (AHE-0004 recorded as ACCEPTED)
phase A   W2-01..08, W3-01..04, W4-01..05, W5-01..05, W6-01..06, W8-01..03   (no other hard edge)
phase B   W1-05 + W2-01..05 + W2-08       -> W2-09 (W2-CERT)
          W2-09 + XP-01 + W3-01..04       -> W3-05 (G3)
          W3-05 + XP-02 + XP-03 + W4-01..05 + W5-01..05 -> W5-06 (G4)
          W6-01..06 + XP-04..07           -> W6-07 (G5) -> W6-08 (activation position)
phase C   publication of the qualified candidate
phase D   W7-01 + XP-01 + XP-02 + W2-06 + W2-09 + W3-05 + W5-06 -> W7-02, W7-03, W7-04 (+XP-03)
          W7-02 + W7-03 + W7-04 -> W7-05 -> W7-06 -> W7-07 (G6)
          W7-07 + W8-01..03 + W6-07 + W6-08 -> W8-04 -> W8-05 (G7, all gates) -> W8-06
```

The authoritative dependencies are the **Depends** fields of Part II; this drawing summarizes them. The graph is acyclic, including the soft edges, and every task is a direct or indirect hard prerequisite of AHS-W8-06, so nothing can be closed around (both verified with the `igx_goal` parser at publication).

### 3.2 Why the remaining hard edges are hard

| Edge | Reason |
|---|---|
| W0, XP, W1 | owners named, frame and foundations accepted before they are relied on |
| AHS-W1-06 → AHS-W2-01 | the AHE-0004 acceptance is a substantive recorded decision (RM §10), not a certification |
| packages → AHS-W2-09, AHS-W3-05, AHS-W5-06, AHS-W6-07 | a verdict needs the evidence it judges |
| AHS-W1-05 → AHS-W2-09; AHS-W2-09, AHS-XP-01 → AHS-W3-05; AHS-W3-05, AHS-XP-02, AHS-XP-03 → AHS-W5-06 | RM §10 names these acceptances as needs of the dependent wave; they order verdicts of one report, not implementation |
| AHS-W7-01, foundations, AHS-W2-06, AHS-W2-09, AHS-W3-05, AHS-W5-06 → measured runs | protocol fixed before measurement; capabilities under test accepted at the pin (RM §10 W7; protocol section 6.1) |
| arms → AHS-W7-05 → AHS-W7-06 → AHS-W7-07 | evaluation, dossier and review need complete runs |
| AHS-W7-07, AHS-W8-01..03, AHS-W6-07, AHS-W6-08 → AHS-W8-04 → AHS-W8-05 → AHS-W8-06 | W7 evidence (RM §10 W8), the position in force, one final audit, then the decision |

### 3.3 Change and refusal rules

- A failed acceptance returns only the failing condition to the task that owns it. Other tasks stay as they are unless their relevant inputs changed (section 1.8a, rules 2 and 3).
- A change after a certification or pin starts an impact analysis. Only checks and runs with changed relevant inputs are repeated; the other evidence is carried forward with its original SHA. The earlier record stays as history (H10). Measured W7 runs are never carried forward to a new pin or protocol version (section 1.8b, phase D, item 5).
- A refusal by an external owner (AHS-W0-02, AHS-XP-01..07, AHS-W8-02/03) blocks only the tasks whose Acceptance needs that deliverable; an escalation states options and consequences (H14). No ADAS-side substitute is built (X-4).
- A reserved decision recorded against continuation (for example AHS-W2-07 outcome B, AHS-W6-08 not enabled) is a complete outcome; dependent acceptance uses the corresponding admissible outcome and the final audit records it.

### 3.4 Adoption by the running goal

After the Operator merges this revision, the existing `adaptive-harness` goal adopts it once with `igx_goal spec-sync`; no new goal is opened. Accepted tasks, delivered work and evidence are kept. The returned `removed`, `ambiguous`, `reopened` and `unreadable` lists are inspected. A remaining wait or edge that demands an intermediate certification, pin or pull request is updated through the supported goal operations only after its origin is identified. No unrun test and no unmerged change is recorded as successful.

## Part IV – Final acceptance

AHE is CLOSED only when the five closure criteria of roadmap §15 (N1–N5) hold at the closure SHA and AHS-W8-06 records the closure decision. This specification adds no closure condition. N6 restates the closing paragraph of roadmap §15: information that accompanies the closure decision, not a condition. N7–N14 are audit checks, not conditions: each restates a requirement that the roadmap already makes binding through the package evidence of §11 and the wave exits of §12, which N1 and N2 cover. They tell the final audit where that evidence is.

**Closure criteria (roadmap §15)**

| # | Condition | Source | Proving task(s) |
|---|---|---|---|
| N1 | All 44 roadmap packages have the evidence of RM §11 and independent acceptance | RM §15.1, §11 | all; Appendix B |
| N2 | All nine wave exit criteria of RM §12 hold, including the certifications they name | RM §15.2, §12 | AHS-W0-03, AHS-W1-05, AHS-W2-09, AHS-W3-05, AHS-W5-06, AHS-W6-07, AHS-W7-07, AHS-W8-05 |
| N3 | AHE-G0..AHE-G7 accepted by their authorities | RM §15.3, §13 | AHS-W0-03, AHS-W1-05, AHS-W3-05, AHS-W5-06, AHS-W6-07, AHS-W7-07, AHS-W8-05 |
| N4 | The final independent audit accepts exact-SHA evidence | RM §15.4 | AHS-W8-05 |
| N5 | No production or superiority claim exceeds the qualified scope; historical FAIL records stay FAIL | RM §15.5; X-6; X-9 | AHS-W1-04, AHS-W7-06, AHS-W8-05 |

**Accompanying statement (roadmap §15 closing paragraph; not a condition)**

| # | Statement | Source | Prepared by |
|---|---|---|---|
| N6 | The closure decision is expected to be accompanied by the then-current position of the open historical findings, the ADAS obligations not yet `ACCEPTED` (Appendix A.1) and the AHI integrity obligations. The statement is information for the deciding authority and settles none of them. | RM §15 (closing paragraph) | AHS-W1-04 (historical findings), AHS-W8-05 (statement), AHS-W8-06 (attached) |

**Audit checks within N1 and N2 (no additional condition)**

| # | Check | Roadmap requirement already binding | Proving task(s) |
|---|---|---|---|
| N7 | The three AHI integrity obligations are delivered by AHI and consumed by ADAS on the production path | RM §7.6, §10 W6, §12 W6 | AHS-XP-04, AHS-XP-05, AHS-XP-06, AHS-W6-01, AHS-W6-02, AHS-W6-04 |
| N8 | Baseline and candidate arms run through the Execution-owned root execution composition (R-11) | RM §7.3, §10 W7, §12 W7 | AHS-XP-01, AHS-W2-06, AHS-W7-02 |
| N9 | The lifecycle of RM §2.2 runs as one controller path, so W3 selection and W5 limits cannot be bypassed and W4 retrieval precedes proposal | RM §2.2, §12 W3, W4, W5 | AHS-W2-06 |
| N10 | Search-wide consumption is enforced by existing budget authorities and re-derivable from canonical records | RM §7.3, §12 W5 | AHS-XP-02, AHS-W5-01 |
| N11 | Trusted experience is published and retrieved only through Memory, within scope, with quality controls | RM §7.4, §10 W4, §12 W4 | AHS-XP-03, AHS-W4-02, AHS-W4-03, AHS-W4-05 |
| N12 | The five states are recorded separately; no state is inferred from another | RM §2.3, §15.5 | AHS-W2-05, AHS-W4-02, AHS-W6-01, AHS-W6-04, AHS-W8-04 |
| N13 | Promotion reaches production only through the AHI authority with durable approvals, shadow, canary, verification and rollback; production activation stays prohibited unless the AHI and Governance owners and the Operator decide otherwise | RM §7.6, §12 W6, §14.2; X-7 | AHS-XP-07, AHS-W6-01..AHS-W6-05, AHS-W6-08 |
| N14 | Behavioral qualification used a frozen protocol, real root execution, holdout and independent evaluation; the dossier reports negative findings and limitations | RM §9 W7, §12 W7 | AHS-W7-01..AHS-W7-07 |

Claiming production enterprise readiness additionally requires AHI-ADAS-90 (ADAS plan closeout criteria; RM §15; AHS-W6-06, AHS-W8-05). This conditions that claim only, not closure.

## Part V – Template use

This document follows the structure of the ARCH-FREEZE delivery specification: Part I frame, Part II stage and task blocks parsed by the goal tooling (`#### <ID> <Name>` headings; single-line `- **Depends:**` and `- **Acceptance:**` fields), Part III graph and change rules, Part IV final acceptance, appendices with requirement and historical-package matrices. A later revision changes tasks only by editing their blocks; a removed task keeps its heading with `WITHDRAWN` and the deciding reference, and nothing depends on it.

## Appendix A – Requirement → task matrices

### A.1 Mandatory ADAS obligations (83)

| ADAS obligation | Requirement (PS) | Roadmap package (TR §3) | AHS task(s) |
|---|---|---|---|
| AHI-ADAS-00.1 | Add ADAS architecture satellite | AHE-W0-01 | AHS-W0-01 |
| AHI-ADAS-00.2 | Add canonical ADAS section to AHI hub | AHE-W0-01 | AHS-W0-01 |
| AHI-ADAS-00.3 | Add Phase AHI-ADAS to plan hub | AHE-W0-01 | AHS-W0-01 |
| AHI-ADAS-00.4 | Add ADR-ADAPT-002 | AHE-W0-01 | AHS-W0-01 |
| AHI-ADAS-00.5 | Add enterprise contract/evidence/retention/active-registration detail | AHE-W0-01 | AHS-W0-01 |
| AHI-ADAS-00.6 | Add implementation plan satellite | AHE-W0-01 | AHS-W0-01 |
| AHI-ADAS-10.1 | Package skeleton `intergrax/runtime/adaptive/agent_design_search` | AHE-W1-01 | AHS-W1-01, AHS-W1-05 |
| AHI-ADAS-10.2 | `AdasOperationalEnvelope` | AHE-W1-01 | AHS-W1-01, AHS-W1-05 |
| AHI-ADAS-10.3 | `AgentDesignObjective` | AHE-W1-01 | AHS-W1-01, AHS-W1-05 |
| AHI-ADAS-10.4 | `AgentDesignSearchRun` | AHE-W1-01 | AHS-W1-01, AHS-W1-05 |
| AHI-ADAS-10.5 | `AgentCandidateDraft` | AHE-W1-01 | AHS-W1-05, AHS-W2-08 |
| AHI-ADAS-10.6 | `AgentCandidateRecord` + `AgentCandidateStatus` | AHE-W1-01 | AHS-W1-05, AHS-W6-01 |
| AHI-ADAS-10.7 | `AgentCandidateEvaluationResult` | AHE-W1-01 | AHS-W1-01, AHS-W1-05 |
| AHI-ADAS-10.8 | `AgentCandidateEvidenceBundle` | AHE-W1-01 | AHS-W1-05, AHS-W6-02 |
| AHI-ADAS-10.9 | `AgentDesignArchive` protocol | AHE-W1-01, AHE-W2-04 | AHS-W1-05, AHS-W2-04 |
| AHI-ADAS-10.10 | In-memory archive | AHE-W1-01, AHE-W2-04 | AHS-W1-05, AHS-W2-04 |
| AHI-ADAS-10.11 | SQLite archive | AHE-W1-01, AHE-W2-04 | AHS-W1-05, AHS-W2-04 |
| AHI-ADAS-10.12 | Archive lineage queries | AHE-W1-01, AHE-W2-04, AHE-W4-01 | AHS-W2-04, AHS-W4-01 |
| AHI-ADAS-10.13 | Package exports | AHE-W1-01 | AHS-W1-01, AHS-W1-05 |
| AHI-ADAS-10.14 | Unit tests for contracts and archive | AHE-W1-01 | AHS-W1-01, AHS-W1-05 |
| AHI-ADAS-20.1 | `AgentScaffoldBridge` protocol/facade | AHE-W2 (deferred) | AHS-W2-07, AHS-W2-08 |
| AHI-ADAS-20.2 | Sandbox materialization path | AHE-W2 (deferred) | AHS-W2-07, AHS-W2-08 |
| AHI-ADAS-20.3 | Scaffold pattern validation | AHE-W2 (deferred) | AHS-W2-07, AHS-W2-08 |
| AHI-ADAS-20.4 | Scaffold output manifest | AHE-W2 (deferred) | AHS-W2-07, AHS-W2-08 |
| AHI-ADAS-20.5 | `AgentStaticGate` | AHE-W1-02, AHE-W2-01, AHE-W2-02 | AHS-W2-01 |
| AHI-ADAS-20.6 | AgentContract validation | AHE-W2 (deferred) | AHS-W2-07, AHS-W2-08 |
| AHI-ADAS-20.7 | Capability validation | AHE-W2-01 | AHS-W2-01 |
| AHI-ADAS-20.8 | Forbidden import/path checks | AHE-W2-01 | AHS-W2-01, AHS-W2-08 |
| AHI-ADAS-20.9 | Tool policy validation | AHE-W2-01 | AHS-W2-01 |
| AHI-ADAS-20.10 | Smoke test presence check | AHE-W2 (deferred) | AHS-W2-07, AHS-W2-08 |
| AHI-ADAS-20.11 | Static gate result model | AHE-W1-02, AHE-W2-01, AHE-W2-04 | AHS-W2-01 |
| AHI-ADAS-20.12 | Unit tests for bridge/gate | AHE-W1-05, AHE-W2-01 | AHS-W2-01, AHS-W2-08 |
| AHI-ADAS-30.1 | `AgentCandidateEvaluator` facade | AHE-W1-03, AHE-W3-01 | AHS-W3-01 |
| AHI-ADAS-30.2 | Baseline runner adapter | AHE-W1-03, AHE-W3-01 | AHS-W3-01, AHS-XP-01 |
| AHI-ADAS-30.3 | Candidate runner adapter | AHE-W1-03 | AHS-W3-01, AHS-W2-08 |
| AHI-ADAS-30.4 | Golden scenario adapter | AHE-W3-01, AHE-W3-03, AHE-W3-04 | AHS-W3-01 |
| AHI-ADAS-30.5 | Negative/adversarial scenario adapter | AHE-W3-01, AHE-W3-03, AHE-W3-04 | AHS-W3-01, AHS-W3-04 |
| AHI-ADAS-30.6 | Cost/latency/token collection | AHE-W3-01, AHE-W5-01, AHE-W5-05 | AHS-W3-01, AHS-W5-05, AHS-XP-02 |
| AHI-ADAS-30.7 | `compute_agent_candidate_utility()` | AHE-W1-04, AHE-W3-01, AHE-W5-02 | AHS-W3-01, AHS-W5-02 |
| AHI-ADAS-30.8 | Evidence bundle assembly for evaluation | AHE-W1-04, AHE-W4-01 | AHS-W3-04, AHS-W4-01 |
| AHI-ADAS-30.9 | Archive write after evaluation | AHE-W1-04, AHE-W4-02 | AHS-W4-02 |
| AHI-ADAS-30.10 | Evaluation report CLI/helper | AHE-W3-04 | AHS-W3-04 |
| AHI-ADAS-30.11 | Unit/integration tests | AHE-W1-05, AHE-W3-04 | AHS-W3-04 |
| AHI-ADAS-40.1 | `AgentDesignSearchController` | AHE-W1-02, AHE-W2-03, AHE-W2-04 | AHS-W2-06 |
| AHI-ADAS-40.2 | `AgentDesignContext` | AHE-W2-01, AHE-W4-04 | AHS-W2-02, AHS-W4-04 |
| AHI-ADAS-40.3 | `AgentDesignSearchPolicy` | AHE-W1-03, AHE-W2-02, AHE-W2-03, AHE-W5-01 | AHS-W2-03, AHS-W5-01 |
| AHI-ADAS-40.4 | Stop conditions | AHE-W2-03, AHE-W5-03 | AHS-W2-03, AHS-W5-03 |
| AHI-ADAS-40.5 | Ranking and selection | AHE-W2-05, AHE-W3-04 | AHS-W2-05, AHS-W3-04 |
| AHI-ADAS-40.6 | Search result model | AHE-W1-04, AHE-W2-04, AHE-W2-05 | AHS-W2-05 |
| AHI-ADAS-40.7 | `AgentDesignStrategy` protocol | AHE-W2-02, AHE-W4-04 | AHS-W2-02 |
| AHI-ADAS-40.8 | `RuleBasedVariantStrategy` | AHE-W1-02, AHE-W2-02 | AHS-W2-02 |
| AHI-ADAS-40.9 | `MetaAgentSearchStrategy` stub | AHE-W2-02 (tracked) | AHS-W2-07, AHS-W2-08 |
| AHI-ADAS-40.10 | Controller tests | AHE-W1-05, AHE-W2-03, AHE-W2-05 | AHS-W2-06 |
| AHI-ADAS-50.1 | `AgentDesignHook` protocol | AHE-W4-01 | AHS-W4-01 |
| AHI-ADAS-50.2 | Hook dispatcher | AHE-W4-01 | AHS-W4-01 |
| AHI-ADAS-50.3 | Custom evaluator hook | AHE-W4-05 | AHS-W4-05 |
| AHI-ADAS-50.4 | Custom ranker hook | AHE-W4-05 | AHS-W4-05 |
| AHI-ADAS-50.5 | `AgentDesignEvent` model | AHE-W4-01 | AHS-W4-01 |
| AHI-ADAS-50.6 | Event emitter adapter | AHE-W4-01 | AHS-W4-01 |
| AHI-ADAS-50.7 | Lifecycle event coverage | AHE-W4-01, AHE-W6-03, AHE-W6-05 | AHS-W4-01, AHS-W6-03, AHS-W6-05 |
| AHI-ADAS-50.8 | Hook/event tests | AHE-W4-01 | AHS-W4-01 |
| AHI-ADAS-70.1 | `AgentCandidatePromotionRequest` | AHE-W6-01, AHE-W6-02 | AHS-W6-01, AHS-W6-02 |
| AHI-ADAS-70.2 | Promotion gate adapter | AHE-W6-01, AHE-W6-02 | AHS-W6-01, AHS-W6-02 |
| AHI-ADAS-70.3 | Shadow registration bridge | AHE-W6-03 | AHS-W6-03 |
| AHI-ADAS-70.4 | Canary allocation bridge | AHE-W6-03 | AHS-W6-03 |
| AHI-ADAS-70.5 | Human approval store/link | AHE-W6-01 | AHS-W6-01, AHS-XP-07 |
| AHI-ADAS-70.6 | Active registration mode A - registry pointer | AHE-W6-04 | AHS-W6-04 |
| AHI-ADAS-70.7 | Active registration mode E - tenant/application binding | AHE-W6-04 | AHS-W6-04 |
| AHI-ADAS-70.8 | Optional modes B–D declarations | AHE-W6-01 | AHS-W6-01 |
| AHI-ADAS-70.9 | Rollback pointer model | AHE-W6-05 | AHS-W6-05 |
| AHI-ADAS-70.10 | Candidate verification target | AHE-W6-05 | AHS-W6-05 |
| AHI-ADAS-70.11 | Rollback integration | AHE-W6-05 | AHS-W6-05 |
| AHI-ADAS-70.12 | Promotion tests | AHE-W6-05, AHE-W6-06 | AHS-W6-06 |
| AHI-ADAS-90.1 | Retention policy enforcement | AHE-W4-05, AHE-W6-06 | AHS-W4-05, AHS-W6-06 |
| AHI-ADAS-90.2 | PII/secret scanning | AHE-W4-05, AHE-W6-06 | AHS-W4-05, AHS-W6-06 |
| AHI-ADAS-90.3 | Legal hold support | AHE-W4-05, AHE-W6-06 | AHS-W4-05, AHS-W6-06 |
| AHI-ADAS-90.4 | Tenant deletion / purge workflow | AHE-W4-05, AHE-W6-06 | AHS-W4-05, AHS-W6-06 |
| AHI-ADAS-90.5 | Cross-tenant isolation tests | AHE-W4-05, AHE-W6-06 | AHS-W4-05, AHS-W6-06 |
| AHI-ADAS-90.6 | Budget exhaustion tests | AHE-W5-01, AHE-W6-06 | AHS-W5-01, AHS-W6-06 |
| AHI-ADAS-90.7 | Static gate bypass tests | AHE-W6-06 | AHS-W6-06 |
| AHI-ADAS-90.8 | Evidence export | AHE-W6-06 | AHS-W6-06 |
| AHI-ADAS-90.9 | Security review checklist | AHE-W6-06 | AHS-W6-06 |
| AHI-ADAS-90.10 | Closeout report | AHE-W6-06, AHE-W8-05 | AHS-W8-05 |

Optional phases AHI-ADAS-60 and AHI-ADAS-80 (16 rows) are outside mandatory AHE scope (X-1, X-2, OQ-16) and have no task.

### A.2 ADAS architecture requirements without a complete plan row (14, TR §4)

| Requirement (AS) | Roadmap package | AHS task(s) |
|---|---|---|
| ProcessPatternMiner as an objective source (AS:453-482) | AHE-W4-04 | AHS-W4-04 |
| Operator override / request human review hook (AS:1021-1057) | AHE-W4-01, AHE-W6-01 | AHS-W4-01, AHS-W6-01 |
| No hidden network access (AS:1352) | AHE-W2-01, AHE-W6-06 | AHS-W2-01, AHS-W6-06 |
| Rejected and rolled-back records not silently deleted within retention (AS:1217) | AHE-W4-05, AHE-W6-06 | AHS-W4-05, AHS-W6-06 |
| Failure handling: approval timeout, rollback failure, archive write failure (AS:1461-1486) | AHE-W6-01, AHE-W6-05, AHE-W1-01 | AHS-W6-01, AHS-W6-05, AHS-W1-01 |
| Operational envelope in six record types (AS:732) | AHE-W1-01 | AHS-W1-01 |
| Event fields including baseline agent and task class (AS:1065-1092) | AHE-W4-01 | AHS-W4-01 |
| Promotion thresholds (AS:1141-1149) | AHE-W6-01, AHE-W6-02 | AHS-W6-01, AHS-W6-02 |
| Separate shadow, canary and production approvals (AS:1282-1294) | AHE-W6-01, AHE-W6-03 | AHS-W6-01, AHS-W6-03 |
| Verification window and rollback triggers (AS:694-700, 1327-1335) | AHE-W6-05 | AHS-W6-05 |
| Maximum runtime cost regression and stop conditions (AS:1400-1416) | AHE-W5-01, AHE-W5-03 | AHS-W5-01, AHS-W5-03 |
| Static checks: scenario mapping, prompt assets, schema (AS:1235-1238) | AHE-W2-01 | AHS-W2-01, AHS-W2-08 |
| Per-run report and objective approval trace (AS:1423-1455) | AHE-W3-04, AHE-W6-01 | AHS-W3-04, AHS-W6-01 |
| Retention per objective and compaction (AS:1210-1212) | AHE-W4-05, AHE-W6-06 | AHS-W4-05, AHS-W6-06 |

### A.3 Principles, closeout and AHI integrity (TR §5)

| Requirement | AHS task(s) |
|---|---|
| Extend AHI; no parallel governance, scaffold, evaluation registry, policy engine or tracing (PS §3.1–3.3, §4) | all tasks (H3, X-4); AHS-W8-05 audits |
| No direct production mutation (PS §3.4) | AHS-W6-01, AHS-W6-04, AHS-W6-08 (H1, AHE-I9) |
| Evidence over declaration (PS §3.5) | AHS-W6-02, AHS-XP-05 |
| Human approval by default for production promotion (PS §3.6) | AHS-W6-01, AHS-W6-03, AHS-XP-07 |
| Tenant isolation by default (PS §3.7) | AHS-W1-01, AHS-W2-04, AHS-W4-03, AHS-W6-06 |
| Budget before autonomy (PS §3.8) | AHS-W1-05, AHS-W2-02, AHS-XP-02, AHS-W5-01 |
| Static gate before evaluation (PS §3.9) | AHS-W1-05, AHS-W2-01, AHS-W2-08 |
| Verification before success (PS §3.10) | AHS-W6-05 |
| Closeout: phases 10–70 complete and 90 hardened (PS §9) | AHS-W6-06, AHS-W8-05 |
| Out of scope: RL training, fine-tuning, production mutation, runtime writes, high-risk auto-promotion, unsanitized cross-tenant learning | X-1..X-9; AHS-W8-05 audits |
| AHI-PROMOTION-AUTHORITY-INTEGRITY | AHS-XP-04, AHS-W6-01 |
| AHI-EVIDENCE-QUALIFICATION-INTEGRITY | AHS-XP-05, AHS-W6-02 |
| AHI-ACTIVATION-CONSISTENCY-INTEGRITY | AHS-XP-06, AHS-W6-04, AHS-W6-05 |

### A.4 Reuse anchors (AHE-A §5.16)

Every task records its decision in the order REUSE → WIRING → EXTEND → NEW (H3). The anchors bind as follows.

| Anchor | Capability | Disposition (AHE-A) | AHS task(s) |
|---|---|---|---|
| AHE-R01 | Execution outcome collection | REUSE/WIRING | AHS-W1-01, AHS-W4-01 |
| AHE-R02 | Adaptation proposal engine | REUSE | AHS-W2-02 |
| AHE-R03 | Profile versions | REUSE | AHS-W1-01, AHS-W6-04 |
| AHE-R04 | Existing profile contracts | REUSE | AHS-W1-01, AHS-W2-01 |
| AHE-R05 | Experiment lifecycle | REUSE/WIRING | AHS-W1-01, AHS-W2-06 |
| AHE-R06 | Experiment identity and persistence | REUSE/WIRING | AHS-W1-01, AHS-W2-04 |
| AHE-R07 | Canonical task execution | REUSE | AHS-XP-01, AHS-W2-06 |
| AHE-R08 | Runtime evaluation | REUSE/WIRING | AHS-W3-01 |
| AHE-R09 | Typed evaluation runs | REUSE/WIRING | AHS-W3-01 |
| AHE-R10 | Comparative evaluation | REUSE | AHS-W3-04, AHS-W7-06 |
| AHE-R11 | Existing utility calculation | REUSE | AHS-W3-04, AHS-W5-05 |
| AHE-R12 | Per-run resource limits | REUSE | AHS-XP-01, AHS-XP-02, AHS-W5-01 |
| AHE-R13 | Sandbox and isolation | REUSE/WIRING | AHS-XP-01, AHS-W2-08 |
| AHE-R14 | Candidate contracts and archive (AHI-ADAS-10) | IMPLEMENT EXISTING PLANNED SCOPE | AHS-W1-01, AHS-W1-05 |
| AHE-R15 | Candidate static validation (AHI-ADAS-20) | IMPLEMENT/WIRING | AHS-W2-07, AHS-W2-08 |
| AHE-R16 | Candidate evaluation facade (AHI-ADAS-30) | IMPLEMENT/WIRING | AHS-W3-01 |
| AHE-R17 | Search controller and strategies (AHI-ADAS-40) | IMPLEMENT/WIRING | AHS-W2-02, AHS-W2-06, AHS-W5-02 |
| AHE-R18 | Procedural knowledge | REUSE/WIRING | AHS-XP-03, AHS-W4-03 |
| AHE-R19 | Process pattern evidence | REUSE/WIRING | AHS-W4-01, AHS-W4-04 |
| AHE-R20 | Recovery-specific experience | REUSE/WIRING | AHS-XP-03, AHS-W4-03 |
| AHE-R21 | Promotion lifecycle | REUSE/QUALIFY | AHS-XP-04, AHS-XP-06, AHS-W6-01 |
| AHE-R22 | Adaptation governance | REUSE/QUALIFY | AHS-XP-04, AHS-W6-01 |
| AHE-R23 | Verification and rollback | REUSE/QUALIFY | AHS-XP-06, AHS-W6-05 |

### A.5 Operator and planning decisions (TR §6; W1Q; W7Q)

| Decision | Effect kept | AHS task(s) |
|---|---|---|
| OD-AHE-01 | approves roadmap revision 1.3 only; revision 2.0 needs its own approval | AHS-W0-01, AHS-W0-03 |
| OD-AHE-02 | responsibility boundaries | AHS-W0-01, AHS-W0-02 |
| OD-AHE-03, OD-AHE-04, OD-AHE-05, OD-AHE-07 | historical W1 scope, exception, variant and coverage records; not extended | AHS-W1-04 |
| OD-AHE-08 | W1-02..05 LAB; formal W1-01 acceptance before closure | AHS-W1-05 |
| OD-AHE-W1-CLOSURE-01, OD-AHE-W1-DELIVERY-RECOVERY-01 | historical publication and recovery records | AHS-W1-04 |
| OD-AHE-W2 option A (staged); OP-4; OP-5 | staged configuration-only LAB; planning defaults grant no authority | AHS-W2-01 |
| W2D-1 (D-1 → D-1′) | merge strategy and parallel width rules | AHS-W2-01, AHS-W2-03 |
| W2D-2 (D-2) | scaffold deferred (reserved) | AHS-W2-07 |
| W2D-3 (D-3) | deterministic rule-based proposals only for W2 | AHS-W2-02, AHS-W2-07 |
| W2D-4 (D-4) | per-search caps (≤3 candidates, ≤4 roots, 1 iteration, width 2, finite budgets) | AHS-W2-01, AHS-W2-02, AHS-W5-02 |
| F-AHE-01 waiver | original scope only; not extended | AHS-W0-03 |
| W1D-1 | formal W1 acceptance | AHS-W1-05 |
| W1D-2..W1D-5, W1D-8, W1D-9 | historical W1Q proposals; listed in the position statement; no decision requested; no historical ticket or report updated | AHS-W1-04 |
| W1D-6 | independent W1 certification on real roots | AHS-W1-03, AHS-XP-01 |
| W1D-7 | W1 acceptance boundary and R-11 staging | AHS-W1-05, AHS-XP-01 |
| W7D-1..W7D-5 | protocol, thresholds, task set, holdout, spend (protocol content under one Architect approval) | AHS-W7-01 |
| W7D-6 | R-11 owner deliverable before W7 | AHS-W0-02, AHS-XP-01, AHS-W7-02 |
| W7D-7 | experience publication authorization | AHS-W0-02, AHS-XP-03, AHS-W7-04 |
| W7D-8 | independent evaluator and claim rules | AHS-W7-01, AHS-W7-06 |

### A.6 Open questions and legacy sentence templates (TR §7.4)

| ID | TR class | AHS task(s) or historical disposition |
|---|---|---|
| OQ-01, OQ-02, OQ-03 | historical | AHS-W1-03 (surviving: exact-candidate certification; partial is not PASS; owner boundaries) |
| OQ-04 | historical | AHS-W1-01 (surviving: cancel behavior binding) |
| OQ-05 | binding | AHS-W1-01 |
| OQ-06 | binding | AHS-XP-01 |
| OQ-07 | binding | AHS-W2-01 |
| OQ-08 | binding | AHS-W1-02, AHS-W2-09 |
| OQ-09 | historical | AHS-W1-05 (surviving: verdict authority LG-06) |
| OQ-10 | binding (superseded by D-1′) | AHS-W2-03 |
| OQ-11 | historical | none (nothing survives; publication follows the Execution Environment) |
| OQ-12 | binding | AHS-W2-04 |
| OQ-13 | binding | AHS-XP-02, AHS-W2-03 |
| OQ-14 | historical | none (nothing survives; PR granularity is not a product requirement) |
| OQ-15 | proposal | AHS-W2-07 |
| OQ-16 | binding | AHS-W0-01 |
| OQ-17 | proposal | AHS-W2-02, AHS-W2-07 |
| OQ-18 | authorization constraint | AHS-W3-03 |
| OQ-19 | proposal | AHS-W3-02 |
| OQ-20 | binding | AHS-W0-02, AHS-XP-03, AHS-W4-02 |
| OQ-21, OQ-22 | proposal | AHS-W2-06, AHS-W4-01 |
| OQ-23 | authorization constraint | AHS-W6-03, AHS-W6-08 |
| OQ-24 | authorization constraint | AHS-W7-01 |
| OQ-25 | proposal | AHS-W7-01 |
| OQ-26 | binding | AHS-W0-02, AHS-W8-01 |
| OQ-27 | binding | AHS-W1-02 |
| OQ-28 | historical | AHS-W1-05 (surviving: independent certification binding) |
| LG-01 | historical | AHS-W1-03 (surviving: no waiver or test weakening) |
| LG-02 | historical | AHS-W1-04 |
| LG-03 | historical | AHS-W1-02 (surviving: CI collection OQ-08) |
| LG-04 | authorization constraint | AHS-W1-05 |
| LG-05 | historical | AHS-W1-04 |
| LG-06 | authorization constraint | AHS-W7-07 |
| LG-07, LG-08 | authorization constraint | AHS-W1-04 |
| LG-09 | historical | AHS-W2-01 (surviving: AHE-0004 acceptance as its entry condition) |
| LG-10 | historical | AHS-W0-01 (surviving: execution of each wave beyond what is already decided is reserved to the Operator, RM §14.2; this specification requires no separate record of it) |
| LG-11 | authorization constraint | AHS-W0-02, AHS-XP-03, AHS-W4-02 |
| LG-12 | authorization constraint | AHS-W0-02, AHS-XP-04, AHS-W6-01 |
| LG-13 | authorization constraint | AHS-W7-01 |
| LG-14 | authorization constraint | AHS-W0-02, AHS-W8-01, AHS-W8-02 |
| LG-15 | authorization constraint | AHS-W1-05 (G2); later gates by their gate tasks (B.2) |
| LG-16 | authorization constraint | AHS-W0-02, AHS-XP-01 |

### A.7 Plans, execution-plan rows and invariants

| Source rows | AHS task(s) |
|---|---|
| TR §2 AHE architecture rows (lifecycle, surfaces, PPC, selection, experience, resources, gates, Intelligence mapping, Scenario Factory, research limits, contracts, boundaries, archive, W1 witness, status vocabulary) | W1-01..05 (contracts, archive, witness); W2-01..09 (surfaces, PPC); W3-01..05 (selection); W4-01..05 (experience); W5-01..06 (resources); W6-01..08 (gates); W8-02 (Intelligence mapping); W8-03, W8-04 (Scenario Factory); W7-06 (research limits); W0-02 (boundaries) |
| TR §7.1 W1 contracts and regression behavior | AHS-W1-01, AHS-W1-02, AHS-W1-03, AHS-W1-05 |
| TR §7.2 approved W2 plan | AHS-W2-01..AHS-W2-05, AHS-W2-09 |
| TR §7.3 EP W3 rows | AHS-W3-01..AHS-W3-04 |
| TR §7.3 EP W4 rows | AHS-W4-01..AHS-W4-05 |
| TR §7.3 EP W5 rows (incl. zero successes as undefined cost) | AHS-W5-01, AHS-W5-03, AHS-W5-05 |
| TR §7.3 EP W6 rows (incl. canary allow-list) | AHS-W6-01..AHS-W6-05 |
| TR §7.3 EP W7 rows (incl. R-11) | AHS-XP-01, AHS-W7-01..AHS-W7-06 |
| TR §7.3 EP W8 rows | AHS-W8-01 |
| AHE-I1 no permission expansion | AHS-W2-01, AHS-W6-06 |
| AHE-I2 no bypass of canonical execution | AHS-XP-01, AHS-W2-01, AHS-W2-06 |
| AHE-I3 no bypass of mandatory governance | AHS-W6-01, AHS-XP-04 |
| AHE-I4 no duplicated external business effects | AHS-W6-03, AHS-XP-01 |
| AHE-I5 no cross-tenant access | AHS-XP-03, AHS-W2-04, AHS-W4-02, AHS-W4-03 |
| AHE-I6 selected is not promoted | AHS-W2-05, AHS-W3-01, AHS-W3-02, AHS-W8-04 |
| AHE-I7 model judgments are not correctness proof | AHS-W3-01, AHS-W3-03 |
| AHE-I8 missing mandatory evidence is not PASS | AHS-XP-05, AHS-W2-05, AHS-W3-04, AHS-W6-02 |
| AHE-I9 no unauthorized production modification | AHS-W6-04, AHS-W6-08 |
| AHE-I10 no unbounded recursion | AHS-W2-03, AHS-W2-06, AHS-W5-03 |
| AHE-I11 no self-approval or self-certification | AHS-XP-07, AHS-W6-01 |
| AHE-I12 no competing truth owner | AHS-XP-03, AHS-W0-02 |

## Appendix B – Historical package and gate → task matrices

### B.1 Roadmap packages (44)

| Package | AHS task(s) |
|---|---|
| AHE-W0-01 | AHS-W0-01 |
| AHE-W0-02 | AHS-W0-02 |
| AHE-W0-03 | AHS-W0-03 |
| AHE-W1-01 | AHS-W1-01, AHS-W1-05 |
| AHE-W1-02 | AHS-W1-05 |
| AHE-W1-03 | AHS-XP-01, AHS-W1-05 |
| AHE-W1-04 | AHS-W1-05 |
| AHE-W1-05 | AHS-W1-05 |
| AHE-W2-01 | AHS-W2-01, AHS-W2-07, AHS-W2-08 |
| AHE-W2-02 | AHS-W2-02 |
| AHE-W2-03 | AHS-W2-03 |
| AHE-W2-04 | AHS-W2-04 |
| AHE-W2-05 | AHS-W2-05, AHS-W2-06, AHS-W2-09 |
| AHE-W3-01 | AHS-W3-01 |
| AHE-W3-02 | AHS-W3-02 |
| AHE-W3-03 | AHS-W3-03 |
| AHE-W3-04 | AHS-W3-04 |
| AHE-W4-01 | AHS-W4-01 |
| AHE-W4-02 | AHS-W4-02, AHS-XP-03 |
| AHE-W4-03 | AHS-W4-03 |
| AHE-W4-04 | AHS-W4-04 |
| AHE-W4-05 | AHS-W4-05 |
| AHE-W5-01 | AHS-W5-01, AHS-XP-02 |
| AHE-W5-02 | AHS-W5-02 |
| AHE-W5-03 | AHS-W5-03 |
| AHE-W5-04 | AHS-W5-04 |
| AHE-W5-05 | AHS-W5-05 |
| AHE-W6-01 | AHS-W6-01, AHS-XP-04, AHS-XP-07 |
| AHE-W6-02 | AHS-W6-02, AHS-XP-05 |
| AHE-W6-03 | AHS-W6-03 |
| AHE-W6-04 | AHS-W6-04, AHS-XP-06 |
| AHE-W6-05 | AHS-W6-05 |
| AHE-W6-06 | AHS-W6-06 |
| AHE-W7-01 | AHS-W7-01 |
| AHE-W7-02 | AHS-W7-02 |
| AHE-W7-03 | AHS-W7-03 |
| AHE-W7-04 | AHS-W7-04 |
| AHE-W7-05 | AHS-W7-05 |
| AHE-W7-06 | AHS-W7-06 |
| AHE-W8-01 | AHS-W8-01 |
| AHE-W8-02 | AHS-W8-02 |
| AHE-W8-03 | AHS-W8-03 |
| AHE-W8-04 | AHS-W8-04 |
| AHE-W8-05 | AHS-W8-05 |

AHS-W1-02 (CI collection), AHS-W1-03 (owner fixes of red checks) and AHS-W1-04 (AHE-0004 acceptance and historical-finding position) serve the W1 packages through AHS-W1-05 and have no package of their own. Tasks without a roadmap package of their own: AHS-W1-06 (W2 entry on an ACCEPTED AHE-0004), AHS-W2-06 (REG G-W345), AHS-W2-09 (W2 certification), AHS-W3-05 (G3), AHS-W5-06 (G4), AHS-W6-07 (G5), AHS-W6-08 (activation position), AHS-W7-07 (G6), AHS-W8-06 (closure), AHS-XP-01..07 (owner obligations of RM §10, §14.2).

### B.2 Gates (8)

| Gate | Meaning (RM §13) | AHS task |
|---|---|---|
| AHE-G0 | architecture and roadmap acceptance | AHS-W0-03 |
| AHE-G1 | W1 contract and scope authorization; evidence closes at formal W1 acceptance | AHS-W0-03, AHS-W1-05 |
| AHE-G2 | executable bounded LAB adaptive loop | AHS-W1-05 |
| AHE-G3 | Propose–Probe–Compose and selection qualification | AHS-W2-09, AHS-W3-05 |
| AHE-G4 | trusted experience and resource optimization qualification | AHS-W5-06 |
| AHE-G5 | enterprise governed evolution qualification | AHS-W6-07 |
| AHE-G6 | independent behavioral qualification | AHS-W7-07 |
| AHE-G7 | consumer adoption and final independent acceptance | AHS-W8-05 |
