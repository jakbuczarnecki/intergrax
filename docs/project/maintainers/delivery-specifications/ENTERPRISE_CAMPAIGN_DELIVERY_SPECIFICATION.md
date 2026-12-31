# Enterprise Campaign Delivery Specification

**Document class:** executive delivery specification (Specification-Driven Development).
**Parent document:** [`ENTERPRISE_CAMPAIGN_ROADMAP.md`](../qualification/ENTERPRISE_CAMPAIGN_ROADMAP.md) – defines the goal, scope, invariants, dependencies and Operator-reserved decisions of the undertaking. Binding companions: [`ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md`](../qualification/ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md), [`ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`](../qualification/ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md), [`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`](../plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md).
**Canonical role:** this document is the **only** canonical source of detailed task definitions for the Enterprise Campaign (EC). Every other task list, WBS, DAG, ticket, execution plan or report (EC-P plan, EQO master WBS and DAG, EC receipts, T-IGX tickets) is historical or derived and serves only as requirement or traceability source; where it disagrees with this document, this document wins. Where this document disagrees with the parent roadmap on a goal, scope, criterion or reserved decision, the roadmap wins and this document is corrected.
**Spec baseline:** `development` at `c44eadcab` (2026-12-10). The document is state-free: it defines *what* must be true, not *what is currently true*. Current status lives in the registers named in section 1.4. The gap class given in each task (section 1.8) is the classification at the spec baseline and only orients the work; acceptance does not depend on it. The execution model is the forward closure flow of sections 1.8a, 1.8b and Part III.

---

## Part I – Frame

### 1.1 Purpose and use

A reader who receives only this document (plus read access to the repository) must be able to:

1. identify the complete list of tasks that bring the Enterprise Campaign to **EC PRODUCT COMPLETE** and to **EC CLOSED**;
2. execute each task from its definition alone, without reconstructing scope from historical plans, tickets or receipts;
3. verify each task, each stage and the whole undertaking against unambiguous criteria.

The document is independent of any tool, model, agent runtime or orchestration mechanism. It defines outcomes, contracts, dependencies and evidence; it does not define who executes a task, how work is coordinated, how changes are versioned or published, or which tests run while a change is being made. The one exception is the campaign-specific order of work in sections 1.8a and 1.8b: implementation first, then one consolidated qualification, then publication and closure. It changes neither the global execution policy nor any other campaign. Test selection during implementation belongs to the Execution Environment; this document names only the behaviours, named regressions, negative controls and qualification checkpoints that acceptance requires.

### 1.2 Overarching goal

> **EC CLOSED.** The Governed Contractor Application (GCA), composed in STRICT posture, executes a real **authenticated** `external_contractor.adapt` run through its own authorization boundary, with tenant isolation, durable tenant-bound state, post-run governance, admission control and evidence – not merely a host start, an agent listing or a contract test; all EC04 requirements **R01–R20** are satisfied together on one qualified revision; the **151** source work items, the **240** Campaign A findings and the **1073** evidence-debt rows are each dispositioned with evidence; and all closure criteria **C01–C25** hold under the closure rule of the closure criteria document.

Two milestones, distinct and never merged:

| Milestone | Definition | Depends on ARCH-FREEZE |
|---|---|---|
| **EC PRODUCT COMPLETE** | Stages S0–S6 accepted (roadmap rows EC-01..EC-25): every product requirement R01–R19 delivered and jointly requalified (R20) on one revision of `development`; every EC-owned finding, debt row and work item dispositioned or bound to an exact external blocker. | Content: no. No ladder result is an input to its implementation, qualification or acceptance. Date: yes. Its results must be on `development` (P4), and by Operator order that publication follows ARCH-FREEZE closure (1.8b C). |
| **EC CLOSED** | EC PRODUCT COMPLETE plus stage S7 accepted (roadmap row EC-26) and C01–C25 met. | Yes: ARCH-FREEZE FCS and M3 (and the results named in section 1.5) are required inputs. |

If only ARCH-FREEZE results are missing, the recorded state is "EC product complete, closure blocked" (roadmap section 12). EC CLOSED is not ARCH-FREEZE closure, not an FRZ promotion and not a live provider admission.

### 1.3 Scope

In scope (all of it is mandatory for EC CLOSED):

| Scope area | Content | Stage(s) |
|---|---|---|
| S-A Baseline | Revision pins, ticket and register census, governance-fast failure classes, A4-007, inventory (EC-24, EQO-W0) | S0 |
| S-B Strict GCA product | R01–R09: single projection owner, OTLP transport, P2C admission, launcher lease, strict composition, policy and identity provenance, durable authority, durable tenant-bound stores, post-run governance on every run path, GCA host governance composition, authenticated STRICT execution, adjacent controls; R19 owner binding; EC-20 regressions | S1 |
| S-C Compatibility and production delta | R10–R12 (EC-08) | S2 |
| S-D Findings and evidence debt | R13 (186 W4 findings, EC-09), residue of EC-10..EC-13 delivered by ARCH-FREEZE, R14 (1073 debt rows, EC-14) | S3 |
| S-E Independent residual tracks | SCHED-01 recertification (EC-21), TRACE-X residual disposition (EC-22) | S4 |
| S-F Qualification campaigns | Evidence reuse (R15), Campaign B (R17: 13 W2 items, WB01–WB12, 51 findings), Campaign C (R16: 18 surfaces, 2 findings), cross-cutting findings (EC-25 pre-freeze part), completeness (R18) | S5 |
| S-G Joint qualification | R20: R01–R19 together on one revision (EC-23) – milestone EC PRODUCT COMPLETE | S6 |
| S-H Closure | Post-FCS and post-M3 work: change impact, evidence reconciliation, binding to ARCH-FREEZE requalifications, Campaign D final challenge, C01–C25 matrix, closure record (EC-26) | S7 |

Owned elsewhere and consumed, never re-implemented here: ARCH-FREEZE (225 FRZ rows, the freeze ladder G2 → R → FCS → M3 → ENTRY → CLOSED, PT-Q nodes, delivery of EC-10..EC-13 and of two EC-20 cases, A4-040 and the GCA strict serving command), ENT-AUDIT-X, EVOL-X, IIAC (entry into force), Intergrax Intelligence, domain gates of other programs.

### 1.4 Registers (state lives here, not in this document)

| Register | Path (under `docs/project/maintainers/qualification/`) | Role |
|---|---|---|
| State ledger | `ENTERPRISE_CAMPAIGN_STATE_LEDGER.md` | per-row status of EC-01..EC-26 |
| Requirement trace | `ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md` | R01–R20 binding text, 151 WBS mapping, 240 finding routes, C01–C25 routes |
| Closure criteria | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` | C01–C25, closure rule, finding, defect and debt rules, WB finding map, Campaign C surfaces |
| Finding matrix | `enterprise_quality_oversight/eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`, `EQO_B1_ADVERSARIAL_TEST_MATRIX.jsonl`, `EQO_B2_DISPOSITION.jsonl` | 240 findings, B1 51, B2 186 |
| W4 accounting | `enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl` | per-finding `acceptance_preserved` |
| Evidence-debt register (EDER) | `enterprise_debt_register/register.jsonl` | 1073 rows, per-row `closure_condition` |
| Master WBS and DAG (historical) | `enterprise_quality_oversight/eqo_closure/EQO_MASTER_COMPLETION_WBS.json`, `EQO_MASTER_DEPENDENCY_DAG.json` | 151 work items, 340 edges (requirement source only) |
| Campaign C drift | `enterprise_quality_oversight/eqo_closure/EQO_C_DRIFT.jsonl` | 18 surface classes |
| Known-red settlement | `kr_settlement.jsonl`; ARCH-FREEZE `known_red_register.v1.json` | KR-01..KR-28 |
| ARCH-FREEZE ladder and decisions | `ARCH_FREEZE_SHA_LADDER.md`, `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | G2, R, FCS, M3 records; reserved decisions |
| Platform roadmap | `../plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | invariants 1–30, SCHED-01, TRACE-X, TENANT-X, ENT-AUDIT-X, PDC-X rows |

### 1.5 Exclusions and external inputs (recorded, never PASS-claimed by EC)

| ID | Item | Treatment | Source |
|---|---|---|---|
| X-1 | Scenario tracks, new vendors, Docker, production configuration, deployment | Out of scope | Roadmap scope; Operator freeze |
| X-2 | Live integration qualification (Path B), live provider admission | Out of scope; EC CLOSED never claims it | Roadmap scope; parent §1.2, §2.0.3 |
| X-3 | FRZ requirement delivery, ladder rungs, PT-Q nodes | ARCH-FREEZE owns; EC consumes results (C06, C09, C24) | Roadmap §10 |
| X-4 | IIAC entry into force | IIAC owner / Operator; EC consumes the recorded state (C19) | Roadmap §10, §11 (5) |
| X-5 | A4-040 and the GCA strict serving command (`uvicorn.run`) | ARCH-FREEZE owns delivery; EC requires a recorded result (fix or Operator-accepted exception) before S7 completes | Roadmap §10, §11 (3) |
| X-6 | EVOL-X, ENT-AUDIT-X, Intergrax Intelligence functionality | Owned by their programs; EC defines only consumption | Roadmap scope |

External inputs consumed by S7 (never scheduled by this document): ARCH-FREEZE FCS record (AFS-W4-04), M3 record (AFS-W6-11), PT-Q05..PT-Q13 results, PT-Q02 (needs only G2; consumes EC inputs from S3 and S5), FRZ mandatory evidence (C06), IIAC IN_FORCE record (AFS-W4-02, C19), the A4-040 result.

### 1.6 Invariants and binding contracts (apply to every task)

| ID | Invariant |
|---|---|
| Q1 | History is preserved; evidence is append-only; historical FAIL, BLOCKED and counts are preserved, never rewritten. |
| Q2 | Independence: every audit, acceptance or qualification marked independent is performed by a party independent of the producer of the audited change and bound to an exact revision. |
| Q3 | Red-first: every product correction is preceded by a failing test or gate that proves the defect, then turned green by the fix. In the forward closure flow the failing state is proven as section 1.8a point 7 says. |
| Q4 | Real composition: evidence runs the real product composition with negative cases; fakes only at external ports and disclosed in the evidence. |
| Q5 | Evidence integrity: every result records command, real process exit code, revision and tree, provenance; it is bound to a revision on `development` that is an ancestor of the qualified candidate, or it is rerun; no required gate is bypassed. A hung process, a ticket label, an author's report or green CI alone is not acceptance. |
| Q6 | Selective invalidation: a change marks INVALIDATED only the evidence whose inputs it affects, by the change-impact rule of section 1.8a; a new revision alone invalidates nothing and reopens no stage; every verdict stays bound to the revision it was given on; unavailable measurements are recorded as unavailable; an exact blocker is never converted into a pass. |
| I-1 | Parent invariants 1–30 (`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` §1) hold. |
| I-2 | Tier boundaries: `intergrax/` imports nothing from `agents/` or `applications/`; `agents/` imports nothing from `applications/`. |
| I-3 | Contracts over implementations; one semantic owner per mechanism; no parallel mechanism is introduced where an owner mechanism exists (Single Semantic Ownership). |
| I-4 | Explicit typed authority; fail closed; no LAB or default fallback in PRODUCT or STRICT posture (C15); no foreign execution authority (C16). |
| I-5 | Tenant isolation: tenant-bound state and evidence never cross tenants (C17). |
| I-6 | Held paths are frozen from ARCH-FREEZE G2: an EC change to a held path lands before G2, through an ARCH-FREEZE invalidation decided by its authority, or, after ARCH-FREEZE is CLOSED, under its post-freeze policy (1.8b C). EC never moves a ladder rung. |
| I-7 | No secrets in source, arguments or logs; no new vendor, Docker or production configuration. |
| I-8 | Operator-reserved decisions (section 1.7) are recorded only by the deciding authority; no task infers, simulates or pre-empts them. |
| I-9 | Existing Code First: a correct existing mechanism is reused; when only proof is missing, the task delivers proof, not a re-implementation. |

### 1.7 Milestone chain and reserved decisions

`S0..S5 implementation -> consolidated qualification -> [ARCH-FREEZE CLOSED, with FCS and M3] -> publication -> S6 (EC PRODUCT COMPLETE) -> S7 (EC CLOSED)`

This is the order of acceptance of the milestones. The order of work is section 1.8b.

| Point | Definition | Decided by |
|---|---|---|
| Baseline revision | Revision on `development` pinned by ECS-S0-01 | recorded |
| Product-final revision | Revision after the last EC product change (ECS-S1-13 accepted and any later product correction of S3/S5) | recorded |
| Joint qualification revision | Revision at which ECS-S6-01 qualifies R01–R19 together | recorded |
| FCS, M3 | ARCH-FREEZE ladder records | ARCH-FREEZE deciding authority |
| Freeze candidate | Revision on which S7 and Campaign D (ECS-S7-05) run: the published revision of `development` that contains the EC changes and has FCS and M3 as ancestors, with every held-path difference from G2 covered by the post-freeze policy. Without an EC product change after M3 it is the M3 revision itself. It is not a ladder rung and changes none. | recorded by ECS-S7-01 from the ARCH-FREEZE records |
| Closure revision | Revision publishing the closure record (ECS-S7-09) | recorded |

Operator-reserved decisions (roadmap §11), each consumed by the named tasks and never taken by a task:

| ID | Decision | Consumed by |
|---|---|---|
| D-1 | Production threshold values for strict GCA governance; any change of the initial actions | ECS-S1-11, ECS-S1-12 |
| D-2 | Confirmation of evidence-debt owners; a new accepted exception; a change to or from a BLOCKS impact; an accepted limitation of a finding | ECS-S3-06, ECS-S3-12, ECS-S3-14, ECS-S5-40, ECS-S5-27, ECS-S7-07 |
| D-3 | A4-040 disposition (within ARCH-FREEZE) | ECS-S5-23, ECS-S5-14, ECS-S7-07 |
| D-4 | Scope exclusion, criterion weakening, requirement change, new vendor, paid cost, production configuration, live provider admission | every task (escalation only) |
| D-5 | Freeze rungs, repository protection settings, IIAC entry into force, Path B qualification | ECS-S3-03, ECS-S5-35, ECS-S7-01, ECS-S7-04 |

### 1.8 Definitions

| Term | Meaning |
|---|---|
| GCA | Governed Contractor Application (`applications/governed_contractor_application/`) and its strict host. |
| Authenticated strict run | A completed `external_contractor.adapt` execution via the GCA host in STRICT posture (`production_mode=True`) through the host's own authorization boundary, with an explicit STRICT posture witness in the evidence. A smoke with `production_mode=False` is invalid (R01). |
| Disposition | One of: delivered fix, completed requalification, settling owner decision, justified no-action, Operator-accepted limitation. An exact blocker is not a disposition. |
| Exact blocker | A recorded statement naming the missing input, its owner, the revision and what unblocks it. |
| Implemented, pending verification | The change exists on a branch and its required tests are written, but qualification, or confirmation of applicable existing evidence, is still owed. It is not a PASS, is counted as neither complete nor accepted, and satisfies no Acceptance criterion. |
| Qualification candidate | The one immutable revision that contains all implemented EC changes and on which the consolidated qualification runs. When it is accepted it is the product-final and the joint qualification revision (1.7). |
| Evidence portfolio | The single indexed set of runs, audits and dispositions, kept in the existing registers (1.4) and evidence paths, from which every task takes its evidence. |
| Evidence reuse classes | REUSED, INVALIDATED, REEXECUTED, REVALIDATION_REQUIRED (R15). |
| Campaign A / B / C / D | A: 240 findings; B: adversarial W2/W3 campaign (13 W2 items, WB01–WB12, 51 findings); C: pre-freeze drift campaign (18 surfaces, 2 findings); D: final enterprise challenge on the freeze candidate. |
| Gap classes | **G-IMP** missing implementation; **G-INT** missing integration with the real product path; **G-DEF** real defect; **G-EVD** missing test or evidence; **G-IQ** missing independent qualification; **G-DEC** Operator-reserved decision pending. |
| Residue (EC-10..EC-13) | The part of a requirement whose delivery ARCH-FREEZE owns and which EC verifies; a residue found is corrected in the owner's mechanism. |

### 1.8a Execution rules of the forward closure flow

**Precedence.** For the order of work, evidence reuse and the effect of a change, this section, section 1.8b and Part III take precedence over any other wording in this document. They change no requirement (R01–R20), no criterion (C01–C25, P1–P4), no task Acceptance (the freeze-candidate record of ECS-S7-01 is stated in that task) and no Operator-reserved decision. The invariants of section 1.6 hold; Q6 is stated there in its selective form, and point 7 below says when the Q3 proof is produced. The [closure criteria](../qualification/ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md) stay binding as written.

1. **Implementation never waits for a verdict.** A missing audit, certification, acceptance, stage exit or reuse classification does not stop implementation, test writing or preparation of any task. Only a missing code or data input does, and only for the part that consumes it. That part is a local dependency, not a blocked campaign.
2. **One worklist, one evidence portfolio.** Remaining work is one list derived from the registers (1.4), with the states *implemented, pending verification*; *verified*; *decision pending*; *accepted*. Findings and debt rows with the same cause, owner or fix are handled as one batch: one change, one test set, one evidence item cited by every row it settles. Each row still has its own disposition (C-DSP), but no row, finding or sub-task has its own certification, audit round or full run.
3. **Change impact is selective.** A change affects an evidence item if it touches anything that item depends on in one of the eight dimensions of R15: oracle, code, dependencies, configuration, environment, inputs, provenance or policy, transitive inputs and execution context included. For each change after an evidence revision, the impact record lists the affected items.
   - Affected: INVALIDATED. Only those items are rerun.
   - Not affected: the item stays valid **on its own revision** and is REUSED only with recorded equality on all eight R15 dimensions, judged over what the item depends on (ECS-S5-01, ECS-S5-43) and confirmed by a party independent of the change (Q2). A non-impact analysis may show that equality; it never replaces it. A dimension that is not shown equal makes the item uncertain or affected. The verdict is never relabelled to another revision.
   - Uncertain: REVALIDATION_REQUIRED for that item only. If the affected set cannot be determined, the smallest suite that covers the uncertainty runs once on the qualification candidate.
4. **Shared runs, separate verdicts.** Campaigns A, B, C and D, the joint qualification and the criteria consume the same portfolio. A scope proven by a valid item is not executed again for another campaign, task or criterion. Checks with a different subject keep their own verdict and independence: the author never audits own work, and the Campaign D challenger is independent of the producers. A probe that is unique to a campaign still runs, once.
5. **One full run.** Existing runs are inventoried first. A full requalification runs once, on the last eligible qualification candidate. A documentation commit, a new merge commit with an equal tree, a new ladder rung or another task ID is no reason to repeat it. A red run stays red and a skipped job is not a PASS.
6. **Scoped repair.** A failed test, a negative audit or a Campaign D finding invalidates only the criteria it concerns. Findings of one qualification pass are collected, fixed in batches with the defect closure chain, and only the affected obligations are verified again. No stage and no campaign restarts.
7. **Red-first in this flow (Q3).** The regression test is written with the fix. The failing state is proven during qualification, by running that test against the preserved revision without the fix. Without that proof the correction is not accepted.
8. **Decisions.** Needed Operator decisions (1.7) are collected in one list with options and a recommendation. A pending decision holds only the work that consumes it.
9. **Protections.** Repository guards, required reviews, tenant isolation, fail-closed authority and the real GCA STRICT path (R01) hold in every phase. A refused publication is not an implementation dependency, and no guard is bypassed because of it.

### 1.8b Phases of the forward closure flow

The phases are working modes of the same tasks. They are not new tasks, stages or acceptance gates, and nothing certifies the passage from one to the next.

| Phase | Work | Ends when |
|---|---|---|
| A Implementation | all remaining product changes, tests, runners and record drafts | no available implementation work is left; what remains is exactly blocked |
| B Consolidated qualification | one qualification candidate, all remaining runs and independent audits | every S0–S6 Acceptance has its evidence or an exact external blocker |
| C Publication and freeze-bound work | after ARCH-FREEZE closure: publication to `development`, EC PRODUCT COMPLETE, then S7 on the freeze candidate (1.7) | ECS-S7-01..ECS-S7-07 have their evidence |
| D Closure | ECS-S7-08, ECS-S7-09 | EC CLOSED |

**A Implementation.** Existing EC work on `development`, branches and pull requests is inventoried, and every unique change is integrated once on one EC integration branch. All remaining implementation of every stage proceeds in parallel, limited only by real code inputs. Required tests, including negative and tenant-isolation cases, are written with the code. Which tests a change needs is still chosen as section 1.1 says; running them, full CI, qualification, certification and independent audits belong to phase B; mandatory repository safeguards still apply to every commit and publication. Work owned by ARCH-FREEZE, Intergrax Intelligence, the Adaptive Harness or another program (1.5) is consumed, never rebuilt.

**B Consolidated qualification.** The integration branch is brought level with `development`, and the result is fixed as the qualification candidate. The remaining runs of ECS-S1-13..ECS-S5-42, the final reuse classification (ECS-S5-43), the completeness matrix (ECS-S5-44) and the joint record (ECS-S6-01) are executed against it as one portfolio, in parallel where independent. All failures are collected before repair (1.8a point 6). A repair creates a new candidate, and only affected items run again on it.

**C Publication and freeze-bound work.** By Operator order of 2026-12-26, EC product changes are published to `development` only after ARCH-FREEZE is closed and the admissible publication path is confirmed (I-6, D-5). This is a publication constraint, not a technical dependency: it holds up neither the work of phase A nor that of phase B, only the acceptance of tasks whose evidence is bound to the unpublished candidate, of ECS-S6-01 and of what follows it.

- **Publication path.** The path is the ARCH-FREEZE post-freeze policy in [`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`](../qualification/INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md) in its `POST_FREEZE` phase: a held-path exception record with its recertification, an Architecture Reopen Record for a Class C change, and the scoped requalification and identity checks that the policy requires. The consolidated qualification supplies that evidence; no second qualification is opened for it. If the policy does not admit a change, that change is an exact blocker for the Operator and is not published.
- **G2, FCS and M3 stay as recorded.** They describe the product without the later EC changes. EC invalidates none of them and moves no rung. EC product work that is not on `development` at the final G2 is not part of that freeze; this is its EC-side disposition for the ARCH-FREEZE rule that EC work is landed or dispositioned before G2, and ARCH-FREEZE records its own side.
- **Findings with impact BLOCKS are not deferred** (C24). Such a finding goes to the ARCH-FREEZE authority as soon as it is known, with its fix, and follows the invalidation path of I-6. It does not wait for this phase.
- **Evidence.** Publication keeps the qualification candidate as an ancestor of `development`. If the published product tree equals the qualified tree, the evidence stands (P4, Q5); otherwise the difference goes through the change-impact rule. Roadmap §8 and Q5 are not relaxed: a task is accepted only on evidence whose revision is on `development`. Until publication, a task whose evidence is bound to the qualification candidate on the integration branch is therefore qualified but not accepted, and that evidence is complete and is not produced again. Publication puts the candidate itself on `development`; the task is then accepted on the same evidence, before ECS-S6-01. Evidence whose revision is not on `development` after publication is rerun. **EC PRODUCT COMPLETE** is recorded when stages S0–S6 are accepted (1.2) and P1–P4 hold on `development`.
- **S7 and ancestry.** S7 then runs on the freeze candidate of 1.7. An EC evidence revision newer than FCS is not an ancestor of FCS, so ECS-S7-01 lists it for ECS-S7-02, which replays on the freeze candidate what the change-impact rule finds affected. Every evidence revision is an ancestor of the freeze candidate or explicitly invalidated. ARCH-FREEZE results bound to M3 are cited as M3 results and are not claimed for the EC changes; those are covered by the evidence of phase B and ECS-S7-02. Campaign D runs once, on the freeze candidate recorded by ECS-S7-01, with every disposition settled that does not itself wait for a freeze-bound input; those are settled in ECS-S7-07. The dossier names the rows still waiting. ECS-S7-05 is accepted, with its Acceptance unchanged, once ECS-S7-07 has settled those rows and the challenger has confirmed them on the same candidate; the other probes do not run again.

**D Closure.** The C01–C25 matrix is verified independently and the closure record is published. **EC CLOSED** is recorded only when all of Part IV holds.

### 1.9 Contract classes (referenced from task blocks)

| Class | Binding contract |
|---|---|
| C-PROD | Product change: red-first (Q3); tier boundaries (I-2); one owner (I-3); fail closed (I-4); no new vendor (I-7); unit and integration tests for the changed behaviour with negative cases; lands on held paths only as I-6 allows. |
| C-GATE | Gate or guard: executable, deterministic, fail-closed; a negative test proves it blocks the violation it guards; machine-readable output. |
| C-DOC | Documentation or register: no product-behaviour claim without evidence; counts recomputed, never edited; architecture/plan doc pairs consistent. |
| C-AUD | Independent audit: Q2; verdict per item; bound to an exact revision; findings carry severity. |
| C-DEC | Decision record by the deciding authority with options, chosen option, consequence and binding revision. |
| C-RUN | Qualification run on a stated revision from a clean checkout: full command lines, real exit codes, artifact digests; known-red classified. |
| C-DSP | Disposition record: one disposition (1.8) per item with evidence link, or an exact blocker; no item missing, none double. |

### 1.10 Verification classes

| Class | Required verification and evidence |
|---|---|
| V-PROD | Red test before the fix, green after; named regressions and negative cases pass; quality gates (lint, typing, import boundaries) pass on the change. |
| V-GATE | Positive run (exit 0 on a clean tree) and negative run (non-zero on a seeded violation). |
| V-DOC | Link and doc-pair checks pass; register counters recomputed. |
| V-AUD | Audit report with revision, scope, per-item verdict and independence statement. |
| V-DEC | Decision-register row with the fields of C-DEC. |
| V-RUN | Run record (revision, commands, exit codes, digests) stored under the run's evidence path; reproducible. |
| V-DSP | Disposition table with per-item evidence link; counts reconcile to the source register; zero unaccounted. |

### 1.11 Task template (SDD block)

Every task in Part II uses these fields (the template's ten fields, with **Legacy refs** given as its own line):

| Field | Meaning |
|---|---|
| **ID / Name** | `ECS-<stage>-<nn>` and name |
| **Legacy refs** | historical IDs (EC rows, EQO WBS items, EC-P tasks, tickets, findings) |
| **Goal** | outcome the task produces |
| **Scope** | what is included, with the baseline gap class (1.8); anything not listed is out of the task |
| **Requirements** | functional or qualification requirements to satisfy |
| **Contracts** | contract classes (1.9) and invariants (1.6) plus task-specific constraints |
| **Depends** | scheduling edges. The goal engine opens a task only when every task before `soft:` is accepted, so only an input that exists no earlier than that acceptance stands there: a recorded external input, the published joint revision with the freeze candidate and its replays, the Campaign D findings, or the terminal closure order. After `soft:` stand **code inputs** (the delivered code is needed, not its acceptance; listed in Part III) and **evidence inputs**. The accepted results of both are required for the final acceptance of this task but never delay its implementation or preparation; a code input orders the work that consumes the code. A task is accepted only when every task of this document listed in this field, before or after `soft:`, is accepted; text in parentheses is explanation, not a dependency. `none` means no input from another task |
| **Results** | artifacts and state changes produced |
| **Acceptance** | verifiable criteria; all must hold |
| **Evidence** | verification class (1.10) plus task-specific evidence |
| **Sources** | requirements, criteria, findings and source documents |

Stage blocks group scope. Their **closure evidence** says what must be proven for the group; it is no entry gate for other work. A stage is accepted only when every task in it is accepted and its closure evidence holds; the milestones of section 1.2 require it. Parametric tasks (`#### <ID> .. <ID>`) are used only for structurally identical instances and carry a per-instance table whose last column lists instance prerequisites.

---

## Part II – Stages and tasks

### 2.0 Stage overview and closure path

| Stage | Name | Real input from outside the stage | Closure evidence |
|---|---|---|---|
| S0 | Baseline | none | baseline revision pinned; registers reconciled; governance-fast failures classified; A4-007 closed |
| S1 | Strict GCA product | none | R01–R09 accepted separately; authenticated strict run 3/3; EC-20 regressions green; R19 owner binding |
| S2 | Compatibility and production delta | none for preparation; measured on the qualification candidate | R10, R11, R12 accepted on the product-final revision |
| S3 | Findings and evidence debt | none | 186 W4 findings and 1073 debt rows dispositioned or exact-blocked; EC-10..EC-13 residue verified |
| S4 | Independent residual tracks | none | SCHED-Q1..Q15 accepted; TRACE-X residuals independently dispositioned |
| S5 | Qualification campaigns | none for corrections and preparation | Campaigns B and C closed; cross-cutting findings settled (pre-freeze part); evidence reuse finally classified; completeness matrix accepted |
| S6 | Joint qualification | the qualification candidate | S0–S5 accepted; R20 record accepted: **EC PRODUCT COMPLETE** |
| S7 | Closure | recorded ARCH-FREEZE FCS and M3 | C01–C25 met; closure record published: **EC CLOSED** |

Closure path:
`remaining implementation (S1–S5, one integration branch) -> qualification candidate -> consolidated evidence of S1–S5 with ECS-S5-43, ECS-S5-44, ECS-S6-01 -> [ARCH-FREEZE CLOSED, with FCS and M3] -> publication -> EC PRODUCT COMPLETE -> ECS-S7-01..ECS-S7-07 -> ECS-S7-08 -> ECS-S7-09`.

Task accounting: 93 task IDs; 93 active tasks; 0 withdrawn. Per stage (active / IDs): S0 3/3, S1 16/16, S2 3/3, S3 15/15, S4 2/2, S5 44/44 (two parametric tasks: 13 W2 instances and 12 WB instances), S6 1/1, S7 9/9.

Parallelism: everything runs in parallel except the scheduling edges listed in Part III. Stage numbers are scope groups, not an order of work. The register work on evidence debt (ECS-S3-10..ECS-S3-15) and on findings (ECS-S3-05..ECS-S3-09, Campaigns B and C) is done in batches (1.8a point 2).

---

### Stage S0 – Baseline

**Closure evidence:** ECS-S0-01..ECS-S0-03 accepted; the baseline revision is recorded and used by every S5 task as starting pin.

#### ECS-S0-01 Baseline pins, census and register reconciliation
- **Legacy refs:** EC-24, EQO-W0-01, EQO-W0-02, EQO-W0-05, EC-P-00, EC-P-00b, EC-P-01, EC-P-22.
- **Goal:** one recorded baseline revision on `development` against which every finding, register and work item is reconciled.
- **Scope:** revision pins of all EC registers (1.4); census of historical tickets and EC receipts; inventory of EC registers and evidence paths; reconciliation of finding and register counts (240, 186, 51, 1073, 151). Gap class: G-EVD.
- **Requirements:** every register count recomputed on the baseline revision; every register row has exactly one owning ECS task (Appendix A); inconsistencies between registers listed with their resolution.
- **Contracts:** C-DOC; Q1, Q5.
- **Depends:** none.
- **Results:** baseline record (revision, tree, register digests, counts); census and inventory tables; reconciliation list.
- **Acceptance:** baseline revision is on `development`; recomputed counts equal 240 / 186 / 51 / 1073 / 151 or each difference is listed with cause; 0 register rows without an owning ECS task.
- **Evidence:** V-DOC; V-RUN for the count computation.
- **Sources:** roadmap EC-24; trace WBS W0; closure criteria C11, C18.

#### ECS-S0-02 Governance-fast failure classification
- **Legacy refs:** EQO-W0-03 (#680 vs KR-08), EC-24.
- **Goal:** every governance-fast failure on the baseline revision is classified by cause.
- **Scope:** governance-fast profile result on the baseline revision; known-red register correlation. Gap class: G-EVD.
- **Requirements:** each failing check has a root-cause class (product defect, test defect, environment, known-red with KR id) and an owner; a known-red entry is never treated as a waiver (C14).
- **Contracts:** C-RUN; Q5.
- **Depends:** soft: ECS-S0-01.
- **Results:** failure classification table.
- **Acceptance:** 0 unclassified failures; every class names an owner and either a fixing ECS task, an owning program task or a KR id with its class.
- **Evidence:** V-RUN with exit codes.
- **Sources:** roadmap EC-24; C14.

#### ECS-S0-03 A4-007 closure
- **Legacy refs:** EQO-W0-04 (A4-007 vs merge #675), EQOA-A4-007, EC-24.
- **Goal:** finding A4-007 is closed by a negative test or by naming the call site.
- **Scope:** the A4-007 behaviour on the baseline revision. Gap class: G-EVD.
- **Requirements:** a negative test proves the guarded behaviour, or the exact call site is named with evidence that the finding's condition is unreachable.
- **Contracts:** C-PROD where a test is added.
- **Depends:** soft: ECS-S0-01.
- **Results:** negative test or call-site record (evidence for the A4-007 disposition, which ECS-S5-19 records).
- **Acceptance:** the negative test fails on a seeded violation and passes on the product, or the call site is recorded with reachability evidence and is linked from ECS-S5-19.
- **Evidence:** V-PROD or V-DOC.
- **Sources:** roadmap EC-24; WB05 map.

---

### Stage S1 – Strict GCA product

**Closure evidence:** R01–R09 accepted separately (R05, R06, R07, R08, R09 each with its own evidence); the authenticated strict run (1.8) is green 3/3 with STRICT witness; EC-20 regressions green with real process exit codes; R19 owner binding recorded.

Stage-wide contracts: C-PROD and Q4 for every product change; I-6 for held paths; the GCA host and its governance are composed from the product's existing owner mechanisms (`build_registry_projection`, `OtlpTransportPort`, `HostTaskExecutionPort`, `RunRecordStore`, `ReplayArtifactStore`, the canonical governance boundary) – no parallel mechanism.

#### ECS-S1-01 Single registry projection owner
- **Legacy refs:** EC-01, R01, EC-P-07, EC-P-09, NEW-NEXUS, T-IGX-098-A (package 0).
- **Goal:** `build_registry_projection` is the sole registry projection and the four rejected mechanisms are absent.
- **Scope:** absence of `_STRICT_HOST_RUNTIME_CONTEXT_BUILDER`, `register_strict_external_work_host_runtime_context_builder`, `_ensure_strict_external_work_runtime_context_builder_registered`, `_materialize_registry_projection_from_registry`; Nexus gate; plugin ABI and D4 regressions; invalidity of any GCA smoke with `production_mode=False`. Gap class: G-EVD (implemented; revalidation on the current revision).
- **Requirements:** R01 binding text; no non-qualifying GCA candidate in the product.
- **Contracts:** C-PROD; C-GATE for the absence check; I-3.
- **Depends:** none.
- **Results:** absence-gate result; Nexus gate result; regression results.
- **Acceptance:** the four rejected symbols are absent from the product tree (gate exit 0, seeded reintroduction exits non-zero); `build_registry_projection` is the only projection producer; Nexus gate 8/8; plugin ABI and D4 regressions pass; all on one identified revision.
- **Evidence:** V-GATE; V-RUN.
- **Sources:** roadmap EC-01; trace R01; EC01_EC20_EC24_EVIDENCE_RECEIPT.md.

#### ECS-S1-02 OTLP transport collectors
- **Legacy refs:** EC-02, R02, EC-P-16, T-IGX-098-C (package A).
- **Goal:** the locked OpenTelemetry SDK contract behind the existing `OtlpTransportPort` is proven against real HTTP and gRPC collectors.
- **Scope:** real HTTP and gRPC protobuf collectors; canonical identity; resource and scope preservation; record mapping, serialization, explicit result, attribute preservation, timeout units, flush before close, idempotent close. Gap class: G-EVD (reuse proof while code is unchanged).
- **Requirements:** R02 binding text; redacted sentinel absent from exported payloads; HTTP 400 and gRPC INVALID_ARGUMENT fail closed; an unused port fails within 3 s at a 0.5 s timeout; the gRPC endpoint is SDK-owned; no forced insecure flag; no false pass or silent loss.
- **Contracts:** C-PROD for any correction; Q4 (collectors are real, not fakes).
- **Depends:** none.
- **Results:** collector contract results; reuse record when the transport code is unchanged since its last qualification.
- **Acceptance:** every R02 element has a passing test against a real collector on an identified revision; each negative (400, INVALID_ARGUMENT, unused port ≤ 3 s, sentinel) fails closed; reuse is accepted only under ECS-S5-01 equality rules.
- **Evidence:** V-RUN; V-PROD for corrections.
- **Sources:** roadmap EC-02; trace R02.

#### ECS-S1-03 P2C admission seven-case contract
- **Legacy refs:** EC-03, R03, EC-P-16, T-IGX-098-C.
- **Goal:** admission qualification 7/7 on the real admission path, with OTLP delivery not blocking valid admission.
- **Scope:** right tenant admitted, wrong tenant denied; occupancy held during the delegate; zero in flight after success, failure and denial; recording transport only at the external port; the real admission path. Gap class: G-EVD.
- **Requirements:** R03 binding text; fail-closed, identity, authorization and ownership-release assertions kept.
- **Contracts:** C-PROD for corrections; Q4.
- **Depends:** soft: ECS-S1-02.
- **Results:** seven-case admission results with OTLP configured.
- **Acceptance:** 7/7 cases pass on the real admission path with a valid OTLP configuration; OTLP delivery latency or failure does not block a valid admission; in-flight count is 0 after each terminal outcome.
- **Evidence:** V-RUN.
- **Sources:** roadmap EC-03; trace R03.

#### ECS-S1-04 Launcher lease lifecycle
- **Legacy refs:** EC-04, R04, EC-P-02, EC-P-08, T-IGX-104-A, EC-0009, OD-EC-R04-LIFECYCLE-REPAIR-01.
- **Goal:** the launcher-owned lease is released correctly on every startup outcome.
- **Scope:** failed startup and failed attachment; error preservation; composition-owned store ownership; normal shutdown and reopen; strict non-durable setup. Gap class: G-EVD (reuse proof).
- **Requirements:** R04 binding text: 4/4 lifecycle contracts with valid OTLP configuration; production refusal of a missing endpoint stays.
- **Contracts:** C-PROD for corrections; I-4.
- **Depends:** none.
- **Results:** lifecycle contract results.
- **Acceptance:** lease released on failed startup and failed attachment; original and cleanup errors both preserved; a composition-owned store is not closed by the launcher; shutdown and reopen succeed; strict non-durable setup fails; missing OTLP endpoint is refused in production; 4/4 pass.
- **Evidence:** V-RUN.
- **Sources:** roadmap EC-04; trace R04.

#### ECS-S1-05 Strict runtime composition and typed authority
- **Legacy refs:** EC-05, R05, EC-P-03, EC-P-04, EC-P-12, T-IGX-097-B (package B), OD-EC-P2-SCOPE.
- **Goal:** the strict GCA runtime is composed with `production_mode=True` from instance-scoped typed authority on the real composition and registry.
- **Scope:** instance-scoped typed authority; exact environment and dependency admission; real TOOL dependency-concurrency admission; canonical governance boundary; absent or mismatched dependency handling. Gap class: G-INT.
- **Requirements:** R05 binding text; no LAB fallback; absent or mismatched dependency fails closed.
- **Contracts:** C-PROD; I-3, I-4, I-6.
- **Depends:** soft: ECS-S1-01.
- **Results:** strict composition path; tests with negatives.
- **Acceptance:** composition runs with `production_mode=True` on the real registry projection; the environment and dependency set admitted equals exactly the declared set; a run without strict composition is refused; an absent dependency and a mismatched dependency each fail closed with a typed error; TOOL dependency-concurrency admission is exercised on the real path; no LAB or default authority is reachable in STRICT (negative test).
- **Evidence:** V-PROD.
- **Sources:** roadmap EC-05; trace R05.

#### ECS-S1-06 Policy bundle and identity provenance
- **Legacy refs:** EC-05, R06, EC-P-13, NEW-PRELLM.
- **Goal:** every strict decision carries real policy-bundle and identity provenance.
- **Scope:** immutable policy bundle distinct from live policy; real bundle id, revision and digest; decision provenance including the pre-LLM default-allow decision; tenant and principal; task, run, execution, attempt and artifact binding; authoritative re-projection. Gap class: G-INT.
- **Requirements:** R06 binding text; no synthetic bundle id.
- **Contracts:** C-PROD; I-3.
- **Depends:** soft: ECS-S1-05.
- **Results:** provenance in decision records; tests.
- **Acceptance:** recorded decisions carry the real bundle id, revision and digest of an immutable bundle; a mutation of live policy after bundle creation does not change the bundle; tenant, principal, task, run, execution, attempt, artifact and revision identities agree across decision, run record and evidence (identity-agreement test); a synthetic bundle id is rejected.
- **Evidence:** V-PROD.
- **Sources:** roadmap EC-05; trace R06; `tests/qualification/prod_q/test_prod_q_ec05_strict_identity_agreement.py`.

#### ECS-S1-07 Durable authority and same-instance ownership
- **Legacy refs:** EC-05, R07, T-IGX-097-B.
- **Goal:** the host's own authorization boundary and durable stores are the same instances used for execution.
- **Scope:** same-instance authorized agent and operation port; durable invocation authority; execution, receipt, bundle and continuation ownership; cleanup. Gap class: G-INT.
- **Requirements:** R07 binding text; no in-memory authority or store in STRICT.
- **Contracts:** C-PROD; I-4.
- **Depends:** soft: ECS-S1-05.
- **Results:** same-instance wiring; ownership and cleanup tests.
- **Acceptance:** an identity test proves the authorization boundary and stores used by execution are the instances composed by the host; ownership of execution, receipt, bundle and continuation is recorded and released on cleanup; an in-memory substitute in STRICT is rejected (negative test).
- **Evidence:** V-PROD.
- **Sources:** roadmap EC-05; trace R07.

#### ECS-S1-08 Durable tenant-bound run record and replay stores
- **Legacy refs:** EC-06, EC-P-11, NEW-STORE, D10.
- **Goal:** `RunRecordStore` and `ReplayArtifactStore` persist on on-disk SQLite bound to an explicit path and a non-empty tenant.
- **Scope:** both stores; reopen; error behaviour; STATE-X classification of the durable module. Gap class: G-IMP.
- **Requirements:** no default or in-memory store in STRICT; read after reopen returns written records; foreign tenant, unknown run, unreadable row and use after close each raise; the durable module is classified in STATE-X and the closed-world gate passes.
- **Contracts:** C-PROD; I-4, I-5.
- **Depends:** none.
- **Results:** durable stores; tests; STATE-X catalogue entry.
- **Acceptance:** each listed negative raises a typed error; reopen round-trip passes; empty tenant and missing path fail at construction; the STATE-X catalogue lists the module and the closed-world gate exits 0.
- **Evidence:** V-PROD; V-GATE.
- **Sources:** roadmap EC-06.

#### ECS-S1-09 Post-run governance binding on the host-built loop
- **Legacy refs:** EC-06, EC-P-05, EC-P-06, NEW-P3, T-IGX-102-A.
- **Goal:** the host-built (Nexus) loop saves the run record and then evaluates post-run governance before any terminal success.
- **Scope:** ordering save → evaluate → terminal state; failure semantics; single governance authority; default behaviour without binding. Gap class: G-INT.
- **Requirements:** failed save, failed evaluation or BLOCK fails the run with a terminal failure; two governance authorities are rejected at composition; without binding the default behaviour is unchanged; no terminal success before the post-run verdict.
- **Contracts:** C-PROD; I-3, I-4.
- **Depends:** soft: ECS-S1-05, ECS-S1-08.
- **Results:** binding in the host-built loop; tests.
- **Acceptance:** tests prove save-before-evaluate ordering; each of failed save, failed evaluation and BLOCK ends in terminal failure; ALLOW completes; dual authority is rejected; the unbound default is unchanged (regression).
- **Evidence:** V-PROD; `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py`.
- **Sources:** roadmap EC-06.

#### ECS-S1-10 Post-run governance on the UAEP path
- **Legacy refs:** EC-06, EC-20 (EC-owned case `test_gov_x2_r3_03_uaep_propagates_request_tenant`).
- **Goal:** post-run governance is armed on the UAEP execution path with the same contract as the host-built loop.
- **Scope:** UAEP path; request-tenant propagation. Gap class: G-INT.
- **Requirements:** the ECS-S1-09 contract holds on UAEP; the request tenant reaches post-run governance.
- **Contracts:** C-PROD; I-5.
- **Depends:** soft: ECS-S1-09.
- **Results:** UAEP binding; tests.
- **Acceptance:** UAEP runs show save-before-evaluate ordering; BLOCK fails the run; the request tenant is the tenant evaluated (named test passes).
- **Evidence:** V-PROD; `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`.
- **Sources:** roadmap EC-06, EC-20.

#### ECS-S1-11 Governance input limits fail closed
- **Legacy refs:** EC-06 limits table; decision D-1.
- **Goal:** every governance rule whose input the strict composition cannot supply is rejected at composition or yields BLOCK.
- **Scope:** persisted traces without replay steps; absence of default thresholds; absence of artifact metadata. Gap class: G-IMP.
- **Requirements:** a rule needing replay steps is rejected at composition or BLOCKs; thresholds are configurable, a configured breach blocks, absence is visible in evidence; a rule needing artifact metadata is rejected or BLOCKs; threshold values are not chosen by this task (D-1).
- **Contracts:** C-PROD; I-4; I-8.
- **Depends:** soft: ECS-S1-09.
- **Results:** composition checks; negative tests.
- **Acceptance:** one negative test per limit passes (rejection or BLOCK); a configured threshold breach BLOCKs; evidence of a run without configured thresholds records their absence; no default threshold value exists in code; pre-execution authorization, admission and budget controls stay in force and R07 artifact, receipt and bundle ownership is unaffected (regression).
- **Evidence:** V-PROD.
- **Sources:** roadmap EC-06 limits table, §11 (1).

#### ECS-S1-12 GCA host governance composition
- **Legacy refs:** EC-07, NEW-P3, NEW-STORE, EC-P-05, EC-P-11.
- **Goal:** the GCA host composes post-run governance from its own authorities with explicit durable paths.
- **Scope:** policy bundle; replay over the same trace database the loop writes; metrics; history; actions; tenant binding. Gap class: G-INT.
- **Requirements:** missing path or tenant fails closed; a foreign tenant fails at run-record write before metrics; initial actions are logging, alerting, blocking in that order; history window 20; no default thresholds; block only on an actual BLOCK; any change of initial actions is D-1.
- **Contracts:** C-PROD; I-3, I-4, I-5.
- **Depends:** soft: ECS-S1-06, ECS-S1-07, ECS-S1-09, ECS-S1-11.
- **Results:** host composition; tests ALLOW completes and BLOCK fails.
- **Acceptance:** the host's governance inputs are the same instances the loop writes (identity test); missing path and missing tenant each fail closed; foreign tenant fails at run-record write and no metric is written; action order and window 20 asserted; ALLOW completes and BLOCK fails.
- **Evidence:** V-PROD.
- **Sources:** roadmap EC-07.

#### ECS-S1-13 Authenticated strict GCA execution
- **Legacy refs:** EC-07, R08, R05 (strict runtime composition result), EC-P-03..EC-P-06.
- **Goal:** the central product result: a real authenticated `external_contractor.adapt` run completes in STRICT through the GCA host.
- **Scope:** health, agent listing, authenticated run, STRICT witness, injection regression, strict launcher regression. Gap class: G-INT.
- **Requirements:** R08 binding text: health 200, agent listing, completed `external_contractor.adapt`, smoke 3/3, explicit STRICT posture witness; the run passes admission (ECS-S1-03), the lease lifecycle (ECS-S1-04), post-run governance (ECS-S1-10, ECS-S1-12) and authorization; a host start or listing alone never satisfies this task.
- **Contracts:** C-PROD; Q4; I-4, I-5. The GCA strict serving command (A4-040) is owned by ARCH-FREEZE (X-5); this task qualifies the composition path and records which serving entry point it used.
- **Depends:** soft: ECS-S1-03, ECS-S1-04, ECS-S1-10, ECS-S1-12.
- **Results:** GCA host smoke record; this revision is the product-final revision unless a later correction supersedes it.
- **Acceptance:** health returns 200 and the agent listing contains the GCA agent; smoke 3/3 green on one revision, each with a completed authenticated `external_contractor.adapt` run, a STRICT posture witness, the real bundle id and tenant in its run record and a post-run verdict; an unauthenticated request and a wrong-tenant request are refused; injection and strict launcher regressions pass.
- **Evidence:** V-RUN with real process exit codes; V-PROD.
- **Sources:** roadmap EC-07, R05–R08 rows; trace R08.

#### ECS-S1-14 Adjacent authority controls preserved
- **Legacy refs:** R09, EC-01 (plugin ABI, D4).
- **Goal:** the S1 changes leave adjacent authority controls intact.
- **Scope:** affected D4, AC3, revision-mismatch and tier-boundary tests. Gap class: G-EVD.
- **Requirements:** R09 binding text; no assertion weakened.
- **Contracts:** C-RUN; I-2.
- **Depends:** soft: ECS-S1-13.
- **Results:** regression record on the product-final revision; assertion diff review.
- **Acceptance:** all named regressions pass on the product-final revision; the diff from the baseline revision of each of these tests removes or relaxes no assertion (reviewed list).
- **Evidence:** V-RUN; V-DOC for the assertion review.
- **Sources:** roadmap R09 row; trace R09.

#### ECS-S1-15 Runtime-context governance regressions
- **Legacy refs:** EC-20, EC-P-20, NEW-TRIAGE.
- **Goal:** the four named regressions pass with a real process exit code.
- **Scope:** `tests/unit/runtime/governance/test_runtime_context_governance.py::test_runtime_context_requires_governance_in_production_mode`; `tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py::test_gov_x2_r3_03_uaep_propagates_request_tenant` (EC-owned); `tests/unit/agents/test_reference_harness_strict.py::test_strict_harness_builds_production_context_with_governance` and `::test_strict_harness_without_trace_db_raises_on_context_build` (ARCH-FREEZE-owned delivery; EC verifies). Gap class: G-EVD / G-DEF where red.
- **Requirements:** runtime-context and post-run tenant contracts unregressed; a failure in an ARCH-FREEZE-owned case is routed to ARCH-FREEZE as an exact blocker, not fixed in parallel.
- **Contracts:** C-RUN; C-PROD for EC-owned corrections; I-3.
- **Depends:** soft: ECS-S1-10.
- **Results:** run record of the four tests.
- **Acceptance:** each test exits 0 as a real process on an identified revision, or (ARCH-FREEZE cases only) an exact blocker names the owning ARCH-FREEZE task.
- **Evidence:** V-RUN.
- **Sources:** roadmap EC-20.

#### ECS-S1-16 Product ownership and integrity binding (R19)
- **Legacy refs:** EC-19, R19, EC-P-18, EC-P-26, T-IGX-098-A (package 0).
- **Goal:** each S1 area has one accountable owner and the R19 integrity elements hold.
- **Scope:** owners for observability, compatibility/replay, W4, evidence debt, strict GCA; OTLP, P2C and strict GCA lifecycle results; R19 element table (write-set accounted, required gates, identifiable revision, traceability, integration branch, revision binding, ancestry, resolvable history, no gate bypass, independent qualification evidence). Gap class: G-IQ.
- **Requirements:** R19 binding elements; roadmap §8 integrity rules.
- **Contracts:** C-DOC; C-AUD for the independent element.
- **Depends:** soft: ECS-S1-01, ECS-S1-02, ECS-S1-03, ECS-S1-04, ECS-S1-13.
- **Results:** owner table; R19 element record with independent evidence.
- **Acceptance:** each of the five areas names exactly one accountable owner; OTLP, P2C and strict GCA lifecycle results hold on the product-final revision; every binding R19 element has evidence, including an independent qualification statement.
- **Evidence:** V-DOC; V-AUD.
- **Sources:** roadmap EC-19; trace R19 element table.

---

### Stage S2 – Compatibility and production delta

**Closure evidence:** R10, R11, R12 accepted on the product-final revision; after a later product correction only the delta members, paths and gates it affects are measured again (Q6).

#### ECS-S2-01 Exact compat-membership delta
- **Legacy refs:** EC-08, R10, EC-P-10, T-IGX-098-B (package C).
- **Goal:** the COMPAT-X membership delta is exact and explained.
- **Scope:** three new heuristic hits and one removed candidate; COMPAT-X gates; `COMPAT_EXACT_DELTA.json`. Gap class: G-EVD.
- **Requirements:** R10 binding text; classifier unchanged; negative controls for an extra path, a hidden removal and a balanced substitution.
- **Contracts:** C-GATE; I-3.
- **Depends:** soft: ECS-S1-13.
- **Results:** exact delta record; negative-control results.
- **Acceptance:** recorded delta equals exactly the reviewed member list: the original three added and one removed members plus the attributed later changes (T-IGX-236-A two added, one removed; AFS-W3-22 KR-15 five added; AFS-W3G-09 two added; AFS-W3-22-P19 twelve members approved by the Operator 2026-12-14, PR 1980; AFS-W3-22-P27 one added, `intergrax/runtime/execution/budget/call_bound.py`, approved 2026-12-14; AFS-W7-05-COMPAT-REPIN two added, `intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py` and `intergrax/tools/core/run_tenant_handler.py`, OD-AF-49; AFS-W7-05-P126 one added, `intergrax/integrations/contracts/document_parser.py`, OD-AF-64 point 10 and OD-AF-67; the tenant checks of PR 2357 and PR 2361 six added: `intergrax/tools/providers/rag/run_tenant.py`, OPD-139 and OD-AF-90, `intergrax/tools/providers/database/handlers.py`, `intergrax/tools/providers/document/handlers.py`, `intergrax/tools/providers/graph/handlers.py` and `intergrax/tools/providers/records/handlers.py`, OD-AF-90, and `intergrax/applications/_shared/host_tenant_refusal.py`, OD-AF-93), thirty-four added and two removed in total (Operator decisions 2026-12-11, 2026-12-14, 2026-12-22, 2026-12-25, 2026-12-26 and 2026-12-27); classifier logic is unchanged from the baseline: four classifier sources are byte-identical and `_compat_x_closed_world.py` differs only by the AFS-W3G-09 change (`b7b6dce70`), which adds the relocated modules to the discovery roots, removes one unused local and reformats three expressions; each negative control fails the gate; COMPAT-X gates exit 0.
- **Evidence:** V-GATE; `tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py`.
- **Sources:** roadmap EC-08; trace R10.

#### ECS-S2-02 Inventory drift reconciliation
- **Legacy refs:** EC-08, R12.
- **Goal:** inventory drift is reconciled by its owner without weakening the classifier or repinning DUP-X.
- **Scope:** stale row `intergrax/runtime/__init__.py`; blob identity; `test_compat_x_pdc_x_p7_repin_delta.py`. Gap class: G-EVD.
- **Requirements:** R12 binding text: exactly the stale row removed, blobs shown identical, other records and assertions unchanged; DUP-X pin kept.
- **Contracts:** C-DOC; C-GATE.
- **Depends:** soft: ECS-S1-13.
- **Results:** reconciled inventory; blob identity record.
- **Acceptance:** the inventory diff removes exactly the one stale row; blob digests are identical; the repin-delta test passes; the DUP-X pin is unchanged.
- **Evidence:** V-GATE; V-DOC.
- **Sources:** roadmap EC-08; trace R12.

#### ECS-S2-03 Per-path production delta and replay gates
- **Legacy refs:** EC-08, R11, EC-P-10, NEW-REPLAY.
- **Goal:** every production path in the replay delta is settled on owner provenance and valid witnesses.
- **Scope:** 26 paths of `REPLAY_UNSCOPED_PATHS.jsonl` and `REPLAY_SUMMARY.json` (`eqo_closure/runs/ec_acceleration_03_4dc76c0e/`), including VBN; historical invalidation gates `test_replay_x_closure_counters_computed` and `test_replay_x_b6_r2_reconciliation_zero` (`tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py`); mechanical gates; five LKW residuals (`ec03_residual_scoped_paths()` in `tests/qualification/roadmap_replay_x/_ec03_prod_delta.py`). Gap class: G-DEF (gates red at baseline) / G-EVD.
- **Requirements:** R11 binding text; counters recomputed; no path with failing or missing witnesses; negative controls stale, cross-path and unauthorized; DUP-X acceptance pin kept. The unscoped-delta gates may count from a recorded re-pin base instead; the window between the last replayed head and that base is then inventoried path by path with origin commits, records no replay PASS, and is requalified by ECS-S5-36 and the change-impact classes.
- **Contracts:** C-GATE; C-PROD for corrections; I-3.
- **Depends:** soft: ECS-S1-13, ECS-S2-01.
- **Results:** per-path delta table with owner and witness; gate results; LKW justification.
- **Acceptance:** 26/26 paths have owner provenance and passing witnesses; both historical invalidation gates and all mechanical gates exit 0; each negative control fails; each of the five LKW residuals carries a justification accepted by its owner.
- **Evidence:** V-GATE; V-RUN.
- **Sources:** roadmap EC-08; trace R11.

---

### Stage S3 – Findings and evidence debt

**Closure evidence:** the 174 findings routed to EQO-W4-02..EQO-W4-05 each carry a disposition or an exact blocker naming a reserved decision (the remaining 12 of the 186 R13 findings are owned by ECS-S5-03 and ECS-S5-34..ECS-S5-41); EC-10..EC-13 residue verified; 1073 debt rows dispositioned under the evidence-debt rules; no new exception or BLOCKS change without D-2.

#### ECS-S3-01 STATE-X support module residue
- **Legacy refs:** EC-10, EQOA-A3-018, EQO-W4-02 (split row).
- **Goal:** the STATE-X support modules delivered by ARCH-FREEZE exist, the catalogue agrees with the accepted verdict and the restore claim has real test evidence.
- **Scope:** STATE-X catalogue, verdict, restore tests, including the durable store module from ECS-S1-08. Gap class: G-EVD.
- **Requirements:** residue found is corrected in the owner's catalogue or tests (I-3), on held paths as I-6 allows.
- **Contracts:** C-DOC; C-GATE.
- **Depends:** soft: ECS-S1-08.
- **Results:** catalogue/verdict comparison; restore test evidence; A3-018 disposition.
- **Acceptance:** catalogue and accepted verdict agree row by row; the restore claim is backed by a passing test that performs a real restore; A3-018 carries a disposition.
- **Evidence:** V-GATE; V-DSP.
- **Sources:** roadmap EC-10.

#### ECS-S3-02 Vendor SDK boundary residue
- **Legacy refs:** EC-11, EQOA-A4-018, EQO-W4-02 (split row).
- **Goal:** no vendor SDK is imported outside the sanctioned providers, and image captioning goes through the adapter contract.
- **Scope:** `ollama`, `anthropic`, `google.genai`, `mistralai`, `cohere`; the existing ban gate; the smart image loader captioning path. Gap class: G-DEF (gate coverage and a provider special case at baseline).
- **Requirements:** the existing gate covers all five SDKs (extended, not duplicated); captioning uses the adapter contract with no provider special case; a negative control seeds a forbidden import.
- **Contracts:** C-GATE; C-PROD; I-3, I-6.
- **Depends:** none.
- **Results:** gate covering five SDKs; captioning via adapter; A4-018 disposition.
- **Acceptance:** gate exits 0 on the product and non-zero on a seeded import of each of the five SDKs outside sanctioned providers; no provider-specific branch remains in the image loader captioning path (test); A4-018 carries a disposition.
- **Evidence:** V-GATE; V-PROD.
- **Sources:** roadmap EC-11.

#### ECS-S3-03 FRZ coverage map family-level mapping
- **Legacy refs:** EC-12, EQOA-A6-005, EQOA-A6-004 (coverage-map extension), EQO-W4-02 (split row); decision D-5.
- **Goal:** every certifying check maps to an FRZ family without default mapping, with regenerated pinned digests and no fabricated FRZ promotion.
- **Scope:** coverage map; the 85 checks of the requirement plus any further checks in the current manifest; digests; certifying mode. Gap class: G-DEF / G-DEC (pin re-promotion is reserved).
- **Requirements:** each check maps at family level; certifying mode has no default mapping; pinned digests regenerated; re-promotion of the IIAC pin is recorded by the deciding authority (D-5); no FRZ status changes by mapping.
- **Contracts:** C-GATE; C-DEC.
- **Depends:** none.
- **Results:** coverage map; regenerated digests; decision request or record for the pin.
- **Acceptance:** 0 unmapped checks (every manifest check, ≥ 85); a seeded unmapped check fails certifying mode; recorded digests equal the regenerated ones; the pin decision is recorded or held as an exact blocker naming D-5; no FRZ row promoted by this task.
- **Evidence:** V-GATE; V-DEC.
- **Sources:** roadmap EC-12; C06.

#### ECS-S3-04 Audit report header truth
- **Legacy refs:** EC-13, EQOA-A6-008, EQO-W4-02 (split row).
- **Goal:** the audit report header states the actual promoted state.
- **Scope:** audit report header generation. Gap class: G-EVD.
- **Requirements:** FULL and FREEZE are never shown unless actually promoted.
- **Contracts:** C-PROD; C-GATE.
- **Depends:** none.
- **Results:** header behaviour with negative tests; A6-008 disposition.
- **Acceptance:** negative tests show FULL and FREEZE absent from the header for an unpromoted state; a promoted state is shown truthfully; A6-008 carries a disposition.
- **Evidence:** V-PROD.
- **Sources:** roadmap EC-13.

#### ECS-S3-05 Owner documentation corrections (DOC_FIX_BY_OWNER)
- **Legacy refs:** EC-09, R13, EQO-W4-02, EC-P-14, T-IGX-098-D (package D).
- **Goal:** every DOC_FIX_BY_OWNER finding is corrected in its owner's document or bound to an exact blocker.
- **Scope:** the 91 findings routed `EQO-W4-02 / EC-09` (Appendix A.5); the four split rows are owned by ECS-S3-01..ECS-S3-04. Gap class: G-EVD / G-DEC (owner authorization).
- **Requirements:** each correction satisfies the finding's `acceptance_preserved`; earlier dispositions are kept; no new exception or BLOCKS change without D-2.
- **Contracts:** C-DOC; C-DSP.
- **Depends:** none.
- **Results:** owner corrections; per-finding disposition.
- **Acceptance:** 91/91 findings carry a disposition with evidence or an exact blocker; every delivered correction is in the owner's canonical document; recomputed counts reconcile with W4 accounting.
- **Evidence:** V-DOC; V-DSP.
- **Sources:** roadmap EC-09; trace R13; W4 accounting.

#### ECS-S3-06 Owner decisions (OWNER_DECISION)
- **Legacy refs:** EC-09, R13, EQO-W4-03; decision D-2.
- **Goal:** every OWNER_DECISION finding is settled by a recorded decision of its owner.
- **Scope:** the 69 findings routed `EQO-W4-03 / EC-09` (Appendix A.5). Gap class: G-DEC.
- **Requirements:** each finding has a decision package (options, recommendation, consequence); the decision is recorded by the owner or the Operator where reserved; the decision's consequence is executed or routed to an ECS task.
- **Contracts:** C-DEC; C-DSP; I-8.
- **Depends:** none.
- **Results:** decision packages; decision records; resulting dispositions.
- **Acceptance:** 69/69 findings carry a recorded settling decision and resulting disposition, or an exact blocker naming the pending decision; no decision is recorded by a party other than its authority.
- **Evidence:** V-DEC; V-DSP.
- **Sources:** roadmap EC-09, §11 (2).

#### ECS-S3-07 Formal requalifications (REQUALIFY)
- **Legacy refs:** EC-09, R13, EQO-W4-04.
- **Goal:** every REQUALIFY finding is requalified on the current revision by its owning gate.
- **Scope:** the 5 findings routed `EQO-W4-04 / EC-09` (Appendix A.5). Gap class: G-IQ.
- **Requirements:** the owner's formal gate is run; failure turns the finding into a defect handled under the defect closure chain.
- **Contracts:** C-RUN; C-AUD.
- **Depends:** soft: ECS-S0-01.
- **Results:** requalification runs; dispositions.
- **Acceptance:** 5/5 findings have a requalification run with exit code and an independent verdict, or a defect record with closure chain, or an exact blocker.
- **Evidence:** V-RUN; V-AUD.
- **Sources:** roadmap EC-09.

#### ECS-S3-08 Justified no-action findings (NONE)
- **Legacy refs:** EC-09, R13, EQO-W4-05.
- **Goal:** every NONE finding has a justified no-action disposition.
- **Scope:** the 5 findings routed `EQO-W4-05 / EC-09` (Appendix A.5). Gap class: G-EVD.
- **Requirements:** each justification is evidenced (why the finding's condition does not hold or needs no change).
- **Contracts:** C-DSP.
- **Depends:** none.
- **Results:** justified no-action records.
- **Acceptance:** 5/5 findings carry an evidenced justification reviewed independently.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** roadmap EC-09.

#### ECS-S3-09 W4 accounting closure
- **Legacy refs:** EC-09, R13, EQO-W4-01, EQO-W4-CLS, EQO-CL-01 (W4 part).
- **Goal:** the 186 W4 findings are accounted completely with preserved impacts.
- **Scope:** all 186 R13 findings (240 minus 51 Campaign B, 2 Campaign C and EQOA-A2-025, which ECS-S5-41 owns): 174 routed to EQO-W4-02..EQO-W4-05 and dispositioned by ECS-S3-01..ECS-S3-08; 12 routed to EQO-W2-02 and EQO-X-02..EQO-X-08, dispositioned by their S5 tasks and listed here with owning task; 34 earlier dispositions; 77 obligation patches; 57 delivered corrections; BLOCKS impacts; independent verdicts. Gap class: G-IQ.
- **Requirements:** R13 binding text; BLOCKS impacts and independent verdicts retained; corrections possible among the 57 delivered, exact blockers otherwise.
- **Contracts:** C-DSP; C-AUD.
- **Depends:** soft: ECS-S3-01, ECS-S3-02, ECS-S3-03, ECS-S3-04, ECS-S3-05, ECS-S3-06, ECS-S3-07, ECS-S3-08.
- **Results:** W4 accounting record with independent verification.
- **Acceptance:** 174/174 W4-routed findings dispositioned and the 12 others listed with their owning S5 task, so 186/186 are accounted exactly once (none missing, none double; their S5 dispositions are verified in ECS-S5-44); 34 earlier dispositions unchanged; no BLOCKS impact removed without D-2; every disposition independently verified; exact blockers listed separately with owners.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** roadmap EC-09; trace R13; C01, C18.

#### ECS-S3-10 Evidence-debt register reconciliation
- **Legacy refs:** EC-14, R14, EQO-E-01, EC-P-15, T-IGX-098-E (package E).
- **Goal:** one evidence-debt register with 1073 unique rows whose before values are verified.
- **Scope:** `enterprise_debt_register/register.jsonl` (1069 + 4 rows). Gap class: G-EVD.
- **Requirements:** unique `reg_id`; before values verified against sources; one register only.
- **Contracts:** C-DOC.
- **Depends:** none.
- **Results:** reconciliation record.
- **Acceptance:** 1073 unique `reg_id`; 0 duplicate; 0 orphan; before values verified for 1073/1073.
- **Evidence:** V-DOC; V-RUN for the reconciliation script.
- **Sources:** roadmap EC-14; trace R14; C05.

#### ECS-S3-11 Mechanical classification and severity rating
- **Legacy refs:** EC-14, EQO-E-02.
- **Goal:** each debt row has a deterministic mechanical classification and a rated severity.
- **Scope:** all 1073 rows. Gap class: G-EVD.
- **Requirements:** after values deterministic; mechanical derivation never closes a row; a missing path is UNKNOWN.
- **Contracts:** C-DOC.
- **Depends:** soft: ECS-S3-10.
- **Results:** classification and severity per row; delta before/after.
- **Acceptance:** re-running the derivation reproduces identical after values; no row closed by mechanical derivation; each row has severity and track.
- **Evidence:** V-RUN; V-DOC.
- **Sources:** roadmap EC-14; closure criteria evidence-debt rules.

#### ECS-S3-12 Evidence-debt owner confirmation
- **Legacy refs:** EC-14, EQO-E-03, OD-EQO-09; decision D-2.
- **Goal:** each debt row has a confirmed owner.
- **Scope:** the five owner-gap lists and all rows. Gap class: G-DEC.
- **Requirements:** owner confirmation is recorded by its authority; rows without confirmed owner stay INGESTED with reason.
- **Contracts:** C-DEC.
- **Depends:** soft: ECS-S3-11.
- **Results:** owner confirmations; INGESTED reasons.
- **Acceptance:** every row has a confirmed owner or is INGESTED with a recorded reason and an exact blocker naming the pending confirmation.
- **Evidence:** V-DEC.
- **Sources:** roadmap EC-14, §11 (2).

#### ECS-S3-13 Evidence-debt independent audit references
- **Legacy refs:** EC-14, EQO-E-04.
- **Goal:** each row that needs an independent audit has one recorded.
- **Scope:** the 174 rows carrying `independent_audit_ref` (at the spec baseline all bound to an ARCH-FREEZE freeze audit, `BOUND:ARCH-FREEZE:...`, `re_audit_on_freeze_sha=true`) and every row whose decided audit need is yes. Gap class: G-IQ.
- **Requirements:** each reference resolves to an audit bound to an exact revision.
- **Contracts:** C-AUD.
- **Depends:** soft: ECS-S3-11.
- **Results:** resolved audit references.
- **Acceptance:** every reference resolves to an audit bound to an exact revision, or (freeze-bound references) is recorded as an exact blocker on the named ARCH-FREEZE audit and settled in ECS-S7-07; every row with audit need = yes has a resolving reference or an exact blocker; EC PRODUCT COMPLETE never waits on a freeze audit.
- **Evidence:** V-AUD.
- **Sources:** roadmap EC-14.

#### ECS-S3-14 Evidence-debt impact and exceptions
- **Legacy refs:** EC-14, EQO-E-05, OD-EQO-10; decision D-2.
- **Goal:** each row has a known impact; exceptions exist only by reserved decision.
- **Scope:** impact, exception, lifecycle and meta-link holds of all rows. Gap class: G-DEC.
- **Requirements:** an unknown impact never becomes an accepted exception; a new accepted exception or BLOCKS change only by D-2.
- **Contracts:** C-DEC; C-DOC.
- **Depends:** soft: ECS-S3-12.
- **Results:** impact per row; exception decisions.
- **Acceptance:** 0 rows with an accepted exception and unknown impact; every exception has a decision record.
- **Evidence:** V-DEC; V-DOC.
- **Sources:** roadmap EC-14, §11 (2).

#### ECS-S3-15 Evidence-debt disposition closure
- **Legacy refs:** EC-14, R14, EQO-E-CLS.
- **Goal:** every one of the 1073 rows is dispositioned under the evidence-debt rules with an independently reviewable delta.
- **Scope:** all rows; before/after delta; TRIAGED criteria (confirmed owner, rated severity, known impact, classified track, non-template closure conditions, decided audit need). Gap class: G-IQ.
- **Requirements:** R14 binding text; historical counts preserved.
- **Contracts:** C-DSP; C-AUD.
- **Depends:** soft: ECS-S3-12, ECS-S3-13, ECS-S3-14.
- **Results:** dispositioned register; exact before/after delta; independent review.
- **Acceptance:** 1073/1073 rows dispositioned (TRIAGED only when all six criteria hold, else INGESTED with reason); delta reproducible and independently reviewed; historical counts unchanged.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** roadmap EC-14; C05, C18.

---

### Stage S4 – Independent residual tracks

**Closure evidence:** ECS-S4-01 and ECS-S4-02 accepted.

#### ECS-S4-01 SCHED-01 current-revision recertification
- **Legacy refs:** EC-21, EC-P-19, SCHED-01 (platform roadmap SCOPED EVIDENCE at 433ff5fb9), SCHED-Q1..SCHED-Q15.
- **Goal:** one-shot durable resume via `HostTaskExecutionPort` is recertified on the current revision.
- **Scope:** SCHED-Q1..Q15 per `HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md`. Gap class: G-IQ.
- **Requirements:** duplicate resume, lost fencing, restart and idempotency negatives; independent acceptance; changes to held paths as I-6 allows.
- **Contracts:** C-RUN; C-AUD; C-PROD for corrections.
- **Depends:** none.
- **Results:** SCHED-Q1..Q15 results; independent acceptance.
- **Acceptance:** 15/15 SCHED-Q items pass on one identified revision including all four negatives; independent acceptance recorded on the same revision.
- **Evidence:** V-RUN; V-AUD.
- **Sources:** roadmap EC-21; platform roadmap SCHED-01 row.

#### ECS-S4-02 TRACE-X residual disposition
- **Legacy refs:** EC-22, EC-P-21 (TRACE-X part), EQOA-A1-010, `TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1`, `TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1`.
- **Goal:** both TRACE-X residual rows are independently dispositioned.
- **Scope:** the two rows (platform roadmap OPEN RESIDUAL READY FOR AUDIT). Gap class: G-IQ.
- **Requirements:** no new trace mechanism (I-3).
- **Contracts:** C-AUD; C-DSP.
- **Depends:** none.
- **Results:** independent disposition of both rows.
- **Acceptance:** 2/2 rows carry an independent disposition bound to an exact revision; no trace mechanism added.
- **Evidence:** V-AUD.
- **Sources:** roadmap EC-22; C22.

---

### Stage S5 – Qualification campaigns

**Closure evidence:** Campaign B closed (ECS-S5-27); Campaign C closed (ECS-S5-32); cross-cutting pre-freeze part settled (ECS-S5-42); final reuse classification (ECS-S5-43); completeness matrix accepted (ECS-S5-44).

Stage-wide contracts: probes and oracles are fixed and SHA256-hashed before any run (preregistration); historical FAIL and BLOCKED preserved (Q1); corrections follow the defect closure chain (reproduction, severity, reachability, owner, fix, targeted regression, independent verification, requalification of the delta, evidence; no iteration limit, each iteration limited to the affected obligations); a correction on a held path follows I-6.

#### ECS-S5-01 Evidence reuse classification (initial)
- **Legacy refs:** EC-15, R15, EQO-RV-01, EC-P-17, NEW-DEF.
- **Goal:** every reused evidence item is classified REUSED, INVALIDATED, REEXECUTED or REVALIDATION_REQUIRED against the baseline revision.
- **Scope:** all evidence items cited by EC rows and receipts. Gap class: G-EVD.
- **Requirements:** R15 binding text; REUSED only if oracle, code, dependencies, configuration, environment, inputs, provenance and policy are equal; doubt revalidates.
- **Contracts:** C-DOC; Q6.
- **Depends:** soft: ECS-S0-01.
- **Results:** classification table with equality evidence.
- **Acceptance:** 0 unclassified items; every REUSED item shows equality on all eight dimensions; every doubtful item is REVALIDATION_REQUIRED.
- **Evidence:** V-DOC; V-RUN for equality computation.
- **Sources:** roadmap EC-15; C20.

#### ECS-S5-02 .. ECS-S5-14 W2 residual product-change verification
- **Legacy refs:** EC-17, R17, EQO-W2-01..EQO-W2-13 (per-instance table).
- **Goal:** each W2 item is met by evidence that its product change is present and tested on an identifiable revision.
- **Scope:** one W2 item per instance. Gap class: G-EVD; W2-13 G-DEC (A4-040).
- **Requirements:** a W2 item is met by ARCH-FREEZE evidence where ARCH-FREEZE delivered the change; findings routed to an instance are dispositioned; missing change becomes a defect or an exact blocker.
- **Contracts:** C-RUN; C-DSP; Q4.
- **Depends:** soft: ECS-S5-01.
- **Results:** per-item evidence record and disposition.
- **Acceptance:** for each instance the product change is located on an identified revision, a test exercising it passes, and its routed findings carry a disposition, or an exact blocker names the missing input.
- **Evidence:** V-RUN; V-DSP.
- **Sources:** roadmap EC-17; trace WBS W2.

| ID | W2 item | Product change / content | Routed findings | Instance prerequisites |
|---|---|---|---|---|
| ECS-S5-02 | EQO-W2-01 | T-IGX-043-A | – | none |
| ECS-S5-03 | EQO-W2-02 | T-IGX-043-G | EQOA-A4-003, EQOA-A4-004 (gate run in ECS-S5-33) | none |
| ECS-S5-04 | EQO-W2-03 | T-IGX-043-H | – | none |
| ECS-S5-05 | EQO-W2-04 | T-IGX-043-D | – | none |
| ECS-S5-06 | EQO-W2-05 | T-IGX-043-I | – | none |
| ECS-S5-07 | EQO-W2-06 | T-IGX-051-D | – | none |
| ECS-S5-08 | EQO-W2-07 | T-IGX-043-B / T-IGX-043-E | – | none |
| ECS-S5-09 | EQO-W2-08 | T-IGX-044-F | – | none |
| ECS-S5-10 | EQO-W2-09 | T-IGX-051-E | – | none |
| ECS-S5-11 | EQO-W2-10 | T-IGX-051-I | – | none |
| ECS-S5-12 | EQO-W2-11 | T-IGX-051-B | – | none |
| ECS-S5-13 | EQO-W2-12 | record-2 residua | – | none |
| ECS-S5-14 | EQO-W2-13 | F-3 / G-9 / Part G (OD-EQO-04); a missing A4-040 result is recorded as an exact external blocker and does not gate S5 or S6 | – | none (external input, never scheduled here: the A4-040 result; X-5, D-3) |

#### ECS-S5-15 .. ECS-S5-26 Campaign B work areas WB01–WB12
- **Legacy refs:** EC-17, R17, EQO-W3-WBnn-{DES, EXE, EVD, DIS, AUD, COR, DRV, CLS} (96 items), EQO-CL-01 (Campaign B part), EQO-RV-01 (DRV part).
- **Goal:** each work area is executed end to end: preregistered probe, execution, evidence manifest, disposition, independent audit on the same revision, correction, revalidation if a change affects the evidence, closure.
- **Scope:** one work area per instance with its findings (closure criteria WB map). Gap class per instance in the table.
- **Requirements:** DES: probe and oracle SHA256 fixed before EXE; EXE: probe run on an identified revision; EVD: manifest with commands, exit codes, digests; DIS: each finding dispositioned; AUD: independent verdict on the same revision; COR: correction for every confirmed defect or N/A with evidence; DRV: revalidation when a change affects the area's evidence (Q6); CLS: area closed. WB08 has no findings and closes on its reachability verdict (memory/context).
- **Contracts:** C-RUN; C-AUD; C-DSP; C-PROD for corrections; Q2, Q3.
- **Depends:** soft: ECS-S5-01.
- **Results:** per-area dossier (preregistration hash, run, manifest, dispositions, audit, corrections, closure).
- **Acceptance:** for each instance all eight stages have a record; the preregistration hash predates the run; every routed finding has a disposition or an exact blocker; the independent verdict is bound to the run revision; negative tests exist for each corrected defect.
- **Evidence:** V-RUN; V-AUD; V-DSP.
- **Sources:** roadmap EC-17; closure criteria WB map; C02, C03.

| ID | Area | Findings (EQOA-) | Baseline gap class | Instance prerequisites |
|---|---|---|---|---|
| ECS-S5-15 | WB01 | A1-021, A4-015, A4-044, A5-003, A7-030 | G-IQ | none |
| ECS-S5-16 | WB02 | A4-006, A4-027, A7-009, A7-028, A7-031, A8-006 | G-IQ | none |
| ECS-S5-17 | WB03 | A4-026, A4-031, A4-037, A3-027 | G-DEC (OD-031) | none |
| ECS-S5-18 | WB04 | A2-047, A7-013, A5-015 | G-IQ | none |
| ECS-S5-19 | WB05 | A2-009, A4-007, A4-020, A3-011, A7-021 | G-IQ | soft: ECS-S0-03 |
| ECS-S5-20 | WB06 | A4-025, A4-042, A5-002 | G-IQ | none |
| ECS-S5-21 | WB07 | A2-043, A2-049, A4-034, A4-045 | G-DEF (duplicate retry budgets and vocabularies: one owner) | none |
| ECS-S5-22 | WB08 | none (reachability verdict memory/context) | G-IQ | none |
| ECS-S5-23 | WB09 | A2-027, A4-040 | G-DEC (A4-040, X-5; a missing result is an exact external blocker, settled in ECS-S7-07, and does not gate S5 or S6) | none (external input, never scheduled here: the A4-040 result; D-3) |
| ECS-S5-24 | WB10 | A2-019, A2-030, A5-012 | G-DEF (replay gates) | soft: ECS-S2-03 |
| ECS-S5-25 | WB11 | A6-007, A7-037, A1-008, A1-012, A1-015, A2-023, A2-024, A2-051, A7-003, A7-007 | G-IQ | none |
| ECS-S5-26 | WB12 | A3-019, A4-039, A4-047, A5-010, A8-020, A2-031 | G-DEF / G-DEC (two receipt models; scenario contract and receipt identity decisions) | none |

#### ECS-S5-27 Campaign B closure
- **Legacy refs:** EC-17, R17, EQO-CL-01, EC-P-17; decision D-2.
- **Goal:** Campaign B is closed: 13 W2 items, 12 work areas and 51 findings each evidenced and dispositioned or exactly blocked.
- **Scope:** results of ECS-S5-02..ECS-S5-26. Gap class: G-IQ.
- **Requirements:** R17 binding text; independence; negative tests; historical FAIL/BLOCKED preserved; accepted limitations only by D-2.
- **Contracts:** C-DSP; C-AUD.
- **Depends:** soft: ECS-S5-02..ECS-S5-26.
- **Results:** Campaign B dossier.
- **Acceptance:** 13/13 W2, 12/12 WB, 51/51 findings accounted once each; every disposition independently verified; every exact blocker names owner and unblocking input; dossier reproducible.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** roadmap EC-17; C02, C03, C20.

#### ECS-S5-28 Campaign C finding A3-004 (HIST-85)
- **Legacy refs:** EC-16, EQO-C-01, EQOA-A3-004.
- **Goal:** A3-004 is dispositioned.
- **Scope:** HIST-85 history row. Gap class: G-EVD.
- **Requirements:** disposition per finding rules.
- **Contracts:** C-DSP.
- **Depends:** soft: ECS-S0-01.
- **Results:** A3-004 disposition.
- **Acceptance:** A3-004 carries an evidenced disposition verified independently.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** roadmap EC-16; C04.

#### ECS-S5-29 Campaign C finding A6-004 (manifest)
- **Legacy refs:** EC-16, EQO-C-02, EQOA-A6-004.
- **Goal:** A6-004 is dispositioned, consuming the coverage-map extension.
- **Scope:** manifest finding A6-004. Gap class: G-EVD.
- **Requirements:** disposition rests on the coverage map of ECS-S3-03.
- **Contracts:** C-DSP.
- **Depends:** soft: ECS-S3-03.
- **Results:** A6-004 disposition.
- **Acceptance:** A6-004 carries an evidenced disposition verified independently.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** roadmap EC-16, EC-12; C04.

#### ECS-S5-30 Campaign C drift classification of 18 surfaces
- **Legacy refs:** EC-16, R16, EQO-C-03.
- **Goal:** every one of the 18 surfaces is classified by its real change impact.
- **Scope:** TOOL-LIFE-X, SKILL-X, DIST-SCALE-X, TENANT-X, CONFIG-X, GOV-X, CTRL-X, TRACE-X, STATE-X, DUP-X, COMPAT-X, EBH-5/6/7, ROADMAP-REPLAY-X, ENT-AUDIT-X, IIAC, MCP-SERVER-X, PDC-X, CODEOWNERS delta; classes NO_PRODUCT_DELTA, TARGETED_REPLAY, FULL_REQUAL_REQUIRED. Gap class: G-IQ.
- **Requirements:** R16 binding text; no UNKNOWN; classification computed against the product revision after Campaign B corrections.
- **Contracts:** C-DOC; C-RUN.
- **Depends:** soft: ECS-S1-13, ECS-S2-03, ECS-S5-27.
- **Results:** 18-surface classification.
- **Acceptance:** 18/18 surfaces classified with change-impact evidence; 0 UNKNOWN.
- **Evidence:** V-RUN; V-DOC.
- **Sources:** roadmap EC-16; closure criteria Campaign C.

#### ECS-S5-31 Campaign C targeted replays and requalification binding
- **Legacy refs:** EC-16, R16, EQO-C-04.
- **Goal:** targeted replays run; full requalifications bound to their owner or an exact blocker.
- **Scope:** surfaces classified TARGETED_REPLAY or FULL_REQUAL_REQUIRED. Gap class: G-IQ.
- **Requirements:** PT-Q gates stay with their ARCH-FREEZE owner; EC binds, never reruns them.
- **Contracts:** C-RUN.
- **Depends:** soft: ECS-S5-30.
- **Results:** replay results; requalification bindings.
- **Acceptance:** every TARGETED_REPLAY surface has a replay with exit code on an identified revision; every FULL_REQUAL_REQUIRED surface names its owner task or an exact blocker.
- **Evidence:** V-RUN.
- **Sources:** roadmap EC-16; C04, C09.

#### ECS-S5-32 Campaign C closure
- **Legacy refs:** EC-16, R16, EQO-C-CLS.
- **Goal:** Campaign C is closed before the freeze.
- **Scope:** results of ECS-S5-28..ECS-S5-31. Gap class: G-IQ.
- **Requirements:** both findings disposed; 18 surfaces classified; targeted replays run; full requalifications bound.
- **Contracts:** C-DSP; C-AUD.
- **Depends:** soft: ECS-S5-28, ECS-S5-29, ECS-S5-31.
- **Results:** Campaign C dossier.
- **Acceptance:** 2/2 findings dispositioned; 18/18 surfaces classified, 0 UNKNOWN; replays and bindings complete; dossier independently verified and reproducible.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** roadmap EC-16; C04, C20.

#### ECS-S5-33 A4-003 / A4-004 gate run
- **Legacy refs:** EC-25, EQO-X-01, EQOA-A4-003, EQOA-A4-004.
- **Goal:** the gate named by A4-003 and A4-004 runs with recorded result (PT-Q02 input).
- **Scope:** the gate on the current revision. Gap class: G-EVD.
- **Requirements:** real exit code; failure handled by the defect closure chain.
- **Contracts:** C-RUN.
- **Depends:** soft: ECS-S0-01.
- **Results:** gate run (evidence for the A4-003 and A4-004 dispositions, which ECS-S5-03 records).
- **Acceptance:** gate run recorded with exit code on an identified revision and linked from ECS-S5-03; a failing gate opens a defect under the defect closure chain.
- **Evidence:** V-RUN.
- **Sources:** roadmap EC-25, §10 (PT-Q02 input).

#### ECS-S5-34 L499 evidence currency (A2-001, A2-002)
- **Legacy refs:** EC-25, EQO-X-02, EQOA-A2-001, EQOA-A2-002.
- **Goal:** independent exact-revision evidence exists for TOOL-LIFE-X, SKILL-X and DIST-SCALE-X.
- **Scope:** the three predecessor programs. Gap class: G-IQ / G-DEC.
- **Requirements:** evidence bound to an exact revision and independent; the owner decision of both findings recorded.
- **Contracts:** C-AUD; C-DEC.
- **Depends:** soft: ECS-S0-01.
- **Results:** exact-revision evidence; decisions.
- **Acceptance:** each program has independent evidence bound to an exact revision that is an ancestor of the joint qualification revision (ECS-S6-01); A2-001 and A2-002 carry dispositions.
- **Evidence:** V-AUD; V-DEC.
- **Sources:** roadmap EC-25; closure criteria.

#### ECS-S5-35 IIAC in force (A0-007)
- **Legacy refs:** EC-25, EQO-X-03, EQOA-A0-007; decision D-5.
- **Goal:** A0-007 is dispositioned against the recorded IIAC state.
- **Scope:** IIAC entry-into-force record (owned by IIAC owner and ARCH-FREEZE AFS-W4-02). Gap class: G-DEC.
- **Requirements:** EC never records IIAC entry into force; it consumes the record.
- **Contracts:** C-DSP; I-8.
- **Depends:** soft: ECS-S0-01.
- **Results:** A0-007 disposition or exact blocker naming D-5.
- **Acceptance:** A0-007 carries a disposition citing the IIAC IN_FORCE record, or an exact blocker naming the pending record.
- **Evidence:** V-DSP.
- **Sources:** roadmap EC-25, §11 (5); C19.

#### ECS-S5-36 ROADMAP-REPLAY-X counter (A5-007)
- **Legacy refs:** EC-25, EQO-X-04, EQOA-A5-007.
- **Goal:** the ROADMAP-REPLAY-X counter is requalified.
- **Scope:** counter and its mechanical gates. Gap class: G-IQ.
- **Requirements:** counter recomputed, not edited.
- **Contracts:** C-RUN.
- **Depends:** soft: ECS-S2-03.
- **Results:** counter requalification; A5-007 disposition.
- **Acceptance:** counter recomputed by the gate on an identified revision with exit 0 and independent verdict; A5-007 dispositioned.
- **Evidence:** V-RUN; V-AUD.
- **Sources:** roadmap EC-25.

#### ECS-S5-37 TENANT-X requalification (A3-012)
- **Legacy refs:** EC-25, EQO-X-05, EQOA-A3-012.
- **Goal:** TENANT-X is requalified on the product-final revision.
- **Scope:** TENANT-X delta gates. Gap class: G-IQ.
- **Requirements:** tenant isolation holds after S1 changes (C17).
- **Contracts:** C-RUN; C-AUD.
- **Depends:** soft: ECS-S1-13.
- **Results:** requalification; A3-012 disposition.
- **Acceptance:** TENANT-X gates exit 0 on the product-final revision with an independent verdict; A3-012 dispositioned.
- **Evidence:** V-RUN; V-AUD.
- **Sources:** roadmap EC-25; C08, C17.

#### ECS-S5-38 Known-red classification
- **Legacy refs:** EC-25, EQO-X-06, KR-01..KR-28.
- **Goal:** every known-red row has a root-cause class on a named revision.
- **Scope:** KR-01..KR-28. Gap class: G-EVD.
- **Requirements:** known-red is not a waiver (C14); classes agree with ARCH-FREEZE's register.
- **Contracts:** C-DOC; C-RUN.
- **Depends:** soft: ECS-S0-02.
- **Results:** classification table.
- **Acceptance:** 28/28 rows classified on a named revision; 0 unclassified; each EC-owned red has a fixing task or disposition.
- **Evidence:** V-RUN; V-DOC.
- **Sources:** roadmap EC-25; C14.

#### ECS-S5-39 EDER-N-0001 / EDER-N-0002
- **Legacy refs:** EC-25, EQO-X-07.
- **Goal:** both new debt rows are dispositioned.
- **Scope:** EDER-N-0001, EDER-N-0002. Gap class: G-EVD.
- **Requirements:** evidence-debt rules.
- **Contracts:** C-DSP.
- **Depends:** soft: ECS-S3-10.
- **Results:** dispositions.
- **Acceptance:** both rows dispositioned under the evidence-debt rules with evidence.
- **Evidence:** V-DSP.
- **Sources:** roadmap EC-25.

#### ECS-S5-40 BLOCKS impact verification
- **Legacy refs:** EC-25, EQO-X-08, EQOA-A1-017, EQOA-A2-017, EQOA-A3-021, EQOA-A7-005, EQOA-A7-029; decision D-2.
- **Goal:** the five findings keep their BLOCKS impact until verified.
- **Scope:** five findings. Gap class: G-IQ / G-DEC.
- **Requirements:** BLOCKS impact removed only after verified fix or D-2; never deferred past the freeze (C24).
- **Contracts:** C-AUD; C-DEC.
- **Depends:** soft: ECS-S0-01.
- **Results:** verification and dispositions.
- **Acceptance:** each of the five carries a verified disposition, or keeps BLOCKS with an exact blocker; no BLOCKS removed without verification or decision.
- **Evidence:** V-AUD; V-DEC.
- **Sources:** roadmap EC-25; C07, C24.

#### ECS-S5-41 A2-025 merge identity
- **Legacy refs:** EC-25, EQOA-A2-025.
- **Goal:** A2-025 (recorded merged without merge identity) is verified.
- **Scope:** the historical ARCH-FREEZE merge. Gap class: G-IQ.
- **Requirements:** exact-revision re-audit or explicit independence statement.
- **Contracts:** C-AUD.
- **Depends:** none.
- **Results:** verification record.
- **Acceptance:** the change is located at an exact revision with an independent re-audit, or an explicit independence statement is recorded; A2-025 dispositioned.
- **Evidence:** V-AUD.
- **Sources:** roadmap EC-25; trace finding row.

#### ECS-S5-42 Cross-cutting closure (pre-freeze part)
- **Legacy refs:** EC-25, EQO-X-01..EQO-X-08 (closure).
- **Goal:** all cross-cutting findings are fixed or dispositioned; no EC-owned open BLOCKER.
- **Scope:** results of ECS-S5-33..ECS-S5-41 plus open BLOCKS impacts from Campaigns B and C. The post-freeze-candidate part is ECS-S7-07. Gap class: G-IQ.
- **Requirements:** C07 (no unresolved BLOCKER), C14, C16 on the product-final revision.
- **Contracts:** C-DSP; C-AUD.
- **Depends:** soft: ECS-S5-27, ECS-S5-32, ECS-S5-33, ECS-S5-34, ECS-S5-35, ECS-S5-36, ECS-S5-37, ECS-S5-38, ECS-S5-39, ECS-S5-40, ECS-S5-41.
- **Results:** cross-cutting record.
- **Acceptance:** every cross-cutting finding dispositioned or exact-blocked on an external owner; 0 EC-owned unresolved BLOCKER; independent verification recorded.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** roadmap EC-25; C07, C14, C16.

#### ECS-S5-43 Evidence reuse classification (final)
- **Legacy refs:** EC-15 (final classification), EQO-RV-01.
- **Goal:** every evidence item used for EC PRODUCT COMPLETE is classified against the joint qualification candidate.
- **Scope:** evidence of S1–S5. Gap class: G-EVD.
- **Requirements:** ECS-S5-01 rules; every INVALIDATED item is rerun or blocked.
- **Contracts:** C-DOC; Q6.
- **Depends:** soft: ECS-S1-14, ECS-S1-15, ECS-S1-16, ECS-S2-02, ECS-S2-03, ECS-S3-09, ECS-S3-15, ECS-S5-01, ECS-S5-27, ECS-S5-32, ECS-S5-42.
- **Results:** final classification table.
- **Acceptance:** 0 unclassified; 0 INVALIDATED without a rerun or exact blocker; equality evidence for every REUSED item.
- **Evidence:** V-DOC.
- **Sources:** roadmap EC-15; C20.

#### ECS-S5-44 Completeness and disposition matrix
- **Legacy refs:** EC-18, R18, EQO-CL-01 (accounting), EC-P-22.
- **Goal:** every source item, dependency and criterion is dispositioned once with evidence.
- **Scope:** 151 work items, their dependencies, 240 findings, 1073 debt rows, C01–C25 matrix, changes since the previous checkpoint. Gap class: G-IQ.
- **Requirements:** R18 binding text; no status exceeds its evidence; C10–C13, C22, C23.
- **Contracts:** C-DSP; C-AUD.
- **Depends:** soft: ECS-S3-09, ECS-S3-15, ECS-S4-01, ECS-S4-02, ECS-S5-27, ECS-S5-32, ECS-S5-42, ECS-S5-43.
- **Results:** completeness matrix with evidence links.
- **Acceptance:** 151/151 items, 240/240 findings, 1073/1073 rows present exactly once; every dependency satisfied or blocked; C01–C25 each with current status and evidence revision; 0 status above evidence; checker exits 0 and fails on a seeded missing or double item.
- **Evidence:** V-DSP; V-GATE; V-AUD.
- **Sources:** roadmap EC-18; C10–C13, C22, C23.

---

### Stage S6 – Joint qualification (EC PRODUCT COMPLETE)

**Closure evidence:** every task of S0–S5 and ECS-S6-01 accepted, and P1–P4 (Part IV) hold; then the milestone **EC PRODUCT COMPLETE** is recorded.

#### ECS-S6-01 Joint R01–R19 qualification on one revision (R20)
- **Legacy refs:** EC-23, R20, EC-P-21 (external gates), EC-P-23, NEW-CLOSE, AUD-EC04-07.
- **Goal:** all R01–R19 hold together on one revision with real gate results, independently confirmed.
- **Scope:** one consolidated record of 20 results; residuals; measurement sources; external gate states (ARCH-FREEZE, EVOL-X, TRACE-X owner). Gap class: G-IQ.
- **Requirements:** R20 binding text; unavailable measurements marked unavailable; the one full requalification of the campaign, on the qualification candidate (1.8a point 5); unaffected evidence is cited from the portfolio.
- **Contracts:** C-RUN; C-AUD; Q5, Q6.
- **Depends:** soft: ECS-S1-14, ECS-S1-15, ECS-S1-16, ECS-S2-01, ECS-S2-02, ECS-S2-03, ECS-S4-01, ECS-S4-02, ECS-S5-42, ECS-S5-44.
- **Results:** joint qualification record; EC PRODUCT COMPLETE record.
- **Acceptance:** 20/20 results on one revision of `development`, each with command, real exit code and evidence; the authenticated strict run (ECS-S1-13) is among them; residuals listed with owners; independent confirmation on the same revision.
- **Evidence:** V-RUN; V-AUD.
- **Sources:** roadmap EC-23; trace R20; C20, C21.

---

### Stage S7 – Closure (EC CLOSED)

**External inputs:** the recorded ARCH-FREEZE FCS and M3. ECS-S7-01 names both in its Acceptance, and every other S7 task works on the freeze candidate that it records. Runners, binding tables and record drafts are prepared without them. **Closure evidence:** C01–C25 met under the closure rule; closure record published on `development`: **EC CLOSED**.

#### ECS-S7-01 Freeze-candidate ancestry check
- **Legacy refs:** EC-26, EQO-W7-01.
- **Goal:** EC evidence revisions are ancestors of the freeze candidate.
- **Scope:** FCS and M3 records; the published revision with the EC changes; every EC evidence revision. Gap class: G-EVD.
- **Requirements:** EC never moves a rung (I-6, D-5); the freeze candidate meets the definition of section 1.7 and is recorded only once M3 is recorded and the EC changes are published.
- **Contracts:** C-RUN.
- **Depends:** arch-freeze/AFS-W4-04 (the ARCH-FREEZE FCS record; a task of the goal `arch-freeze`, never scheduled here), ECS-S6-01 (the published joint revision; the M3 record is stated in the Acceptance).
- **Results:** freeze-candidate record (SHA); ancestry record.
- **Acceptance:** the freeze candidate is recorded with its SHA and meets section 1.7, with the recorded FCS and M3 as ancestors; every EC evidence revision is an ancestor of FCS, or the evidence is listed for rerun in ECS-S7-02.
- **Evidence:** V-RUN.
- **Sources:** roadmap EC-26; trace W7-01.

#### ECS-S7-02 Development delta change impact and targeted replay
- **Legacy refs:** EC-26, EQO-W7-02, C-05 part.
- **Goal:** every product change between the joint qualification revision and the freeze candidate has a change-impact record and targeted replay.
- **Scope:** `git diff` on product paths joint-qualification revision → freeze candidate, and FCS → freeze candidate for the evidence listed by ECS-S7-01. Gap class: G-IQ.
- **Requirements:** C10.
- **Contracts:** C-RUN.
- **Depends:** ECS-S7-01 (the recorded freeze candidate).
- **Results:** change-impact table; replays.
- **Acceptance:** every changed product path has an impact class and, where affected, a replay with exit code on the candidate.
- **Evidence:** V-RUN.
- **Sources:** roadmap EC-26; C10.

#### ECS-S7-03 Evidence reconciliation and invalidation
- **Legacy refs:** EC-26, EQO-W7-03.
- **Goal:** evidence touched by the delta is marked INVALIDATED and reclassified.
- **Scope:** all EC evidence. Gap class: G-EVD.
- **Requirements:** ECS-S5-01 rules on the candidate.
- **Contracts:** C-DOC; Q6.
- **Depends:** ECS-S7-02 (its replays are the evidence reconciled here).
- **Results:** reconciled evidence table.
- **Acceptance:** 0 unclassified invalidation; every INVALIDATED item rerun or exact-blocked.
- **Evidence:** V-DOC.
- **Sources:** roadmap EC-26; C11.

#### ECS-S7-04 Binding of full requalifications to ARCH-FREEZE
- **Legacy refs:** EC-26, EQO-W7-04, EQO-C-05.
- **Goal:** EC requalification needs are bound to ARCH-FREEZE PT-Q results, reused not rerun.
- **Scope:** PT-Q05..PT-Q13 nodes; Campaign C FULL_REQUAL_REQUIRED surfaces. Gap class: G-IQ.
- **Requirements:** C09; EC never reruns a PT-Q gate; a surface that an EC change after M3 affects also cites its phase B or ECS-S7-02 evidence, because the PT-Q result does not cover that change.
- **Contracts:** C-DOC.
- **Depends:** arch-freeze/AFS-W6-11 (the ARCH-FREEZE M3 record; the PT-Q05 to PT-Q13 results are acceptance evidence, never a prerequisite: the Acceptance takes a cited result bound to M3 or an exact blocker on ARCH-FREEZE); soft: ECS-S7-01, ECS-S5-31.
- **Results:** binding table.
- **Acceptance:** every FULL_REQUAL_REQUIRED surface cites a PT-Q result bound to M3, or an exact blocker on ARCH-FREEZE.
- **Evidence:** V-DOC.
- **Sources:** roadmap EC-26, §10; C09.

#### ECS-S7-05 Campaign D final enterprise challenge
- **Legacy refs:** EC-26, EQO-W8-01, EQO_D_FINAL_ENTERPRISE_CHALLENGE_PLAN.md.
- **Goal:** the freeze candidate is challenged adversarially and independently.
- **Scope:** freeze candidate after M3. Gap class: G-IQ.
- **Requirements:** probes preregistered and hashed; the challenge may invalidate the candidate; it is not a predecessor of the freeze candidate.
- **Contracts:** C-RUN; C-AUD; Q2.
- **Depends:** arch-freeze/AFS-W6-11 (the ARCH-FREEZE M3 record; a task of the goal `arch-freeze`, never scheduled here), ECS-S7-01 (the recorded freeze candidate); soft: ECS-S6-01.
- **Results:** Campaign D dossier with findings.
- **Acceptance:** every preregistered probe ran on the candidate with recorded exit code; every finding has severity and owner; the challenger is independent of the producers; the challenge confirms on the candidate that all finding and debt dispositions exist, no BLOCKER is open, no freeze impact is unknown, every scope exclusion has authority, and every evidence revision is an ancestor of the candidate or explicitly invalidated (C12, C13, C24).
- **Evidence:** V-RUN; V-AUD.
- **Sources:** roadmap EC-26; closure criteria final challenge.

#### ECS-S7-06 Campaign D correction loop
- **Legacy refs:** EC-26, EQO-W8-02, EQO-W8-CLS.
- **Goal:** every Campaign D defect runs the defect closure chain to the end.
- **Scope:** Campaign D findings. Gap class: G-DEF.
- **Requirements:** defect closure chain, no iteration limit; a product fix after G2 follows I-6 (invalidation, or the post-freeze policy after ARCH-FREEZE closure).
- **Contracts:** C-PROD; C-AUD; C-DSP.
- **Depends:** ECS-S7-05.
- **Results:** closed defects; Campaign D closure.
- **Acceptance:** every Campaign D finding dispositioned; every defect has reproduction, fix, targeted regression, independent verification and requalified delta; Campaign D dossier reproducible.
- **Evidence:** V-PROD; V-AUD; V-DSP.
- **Sources:** roadmap EC-26; C07, C20.

#### ECS-S7-07 Residual blocker settlement and cross-cutting criteria on the freeze candidate
- **Legacy refs:** EC-25 (post-freeze-candidate part), EC-26; decisions D-2, D-3.
- **Goal:** every exact blocker recorded by S3 and S5 becomes a disposition, and the cross-cutting criteria hold on the freeze candidate.
- **Scope:** every exact blocker of ECS-S3-01..ECS-S3-15 and ECS-S5-02..ECS-S5-42 whose external input (FCS, M3, PT-Q result, A4-040 result, IIAC record, Operator decision) is now recorded; freeze-SHA re-audits of the debt rows whose `independent_audit_ref` is bound to an ARCH-FREEZE freeze audit (C05); the independent audit under IIAC in force covering the delivered code (C19); C07, C08, C14, C15, C16, C17, C24 on the candidate; FRZ mandatory evidence (C06). Gap class: G-IQ / G-DEC.
- **Requirements:** an exact blocker is not a disposition for C01–C05; each settled blocker runs the disposition rules of its source task; no unresolved BLOCKER; no BLOCKS deferred past the freeze; external results consumed, not produced.
- **Contracts:** C-AUD; C-DSP.
- **Depends:** ECS-S7-01 (the recorded freeze candidate); soft: ECS-S7-04, ECS-S7-06 (the IIAC IN_FORCE record, AFS-W4-02, precedes M3 and so ECS-S7-04; the A4-040 result is decision D-3 and the FRZ mandatory evidence is C06, both stated in the Acceptance, never a prerequisite).
- **Results:** candidate-level cross-cutting record.
- **Acceptance:** 0 exact blockers remain from S3 and S5 (each settled into a disposition with evidence); every freeze-bound debt audit reference resolves to an audit on the freeze candidate; the C19 audit is bound to the candidate and to the IIAC IN_FORCE record; each listed criterion has an evidence revision equal to or ancestor-qualified for the candidate; A4-040 has a recorded fix or Operator-accepted exception; 0 unresolved BLOCKER.
- **Evidence:** V-AUD.
- **Sources:** roadmap EC-25, EC-26, §10; C06, C07, C14, C16, C19, C24.

#### ECS-S7-08 C01–C25 closure matrix
- **Legacy refs:** EC-26, EQO-W9-01.
- **Goal:** C01–C25 are each recorded MET with evidence revision.
- **Scope:** all 25 criteria. Gap class: G-IQ.
- **Requirements:** closure rule: none NOT_MET, BLOCKED or NOT_VERIFIED; partial never meets.
- **Contracts:** C-DSP; C-AUD.
- **Depends:** ECS-S6-01, ECS-S7-03, ECS-S7-04, ECS-S7-06, ECS-S7-07.
- **Results:** closure matrix.
- **Acceptance:** 25/25 criteria MET, each with evidence revision and satisfying task; independent verification of the matrix.
- **Evidence:** V-DSP; V-AUD.
- **Sources:** closure criteria; Part IV.

#### ECS-S7-09 Closure record publication
- **Legacy refs:** EC-26, EQO-W9-02.
- **Goal:** the EC closure record exists on `development`.
- **Scope:** closure record; dossiers of Campaigns A–D; state ledger update. Gap class: G-EVD.
- **Requirements:** C21, C25; record names closure revision and FCS ancestry.
- **Contracts:** C-DOC.
- **Depends:** ECS-S7-08 (the FCS record, AFS-W4-04, precedes M3 and so ECS-S7-04; the FCS ancestry of the published revision is stated in the Acceptance).
- **Results:** closure record; **EC CLOSED**.
- **Acceptance:** closure record published on `development` at a revision whose ancestry includes FCS; it links every dossier and the C01–C25 matrix; the state ledger shows EC-26 CLOSED with that revision.
- **Evidence:** V-DOC.
- **Sources:** roadmap EC-26, §12; C21, C25.

---

## Part III – Dependencies and closure flow

A task reference in a **Depends** field is a scheduling edge only when it stands before `soft:` (1.11). The graph is acyclic and every reference names an active task of this document or a named ARCH-FREEZE record.

```text
A  implementation of S1..S5 (one EC integration branch, parallel)
        |
B  qualification candidate -> one evidence portfolio (S0..S5) -> ECS-S6-01 run
        |
        |  [ARCH-FREEZE CLOSED, with FCS and M3 recorded]
        |
C  publication to development -> EC PRODUCT COMPLETE
        |
        +------> ECS-S7-01 .. ECS-S7-07 on the freeze candidate (1.7)
        |
D  ECS-S7-08 -> ECS-S7-09 -> EC CLOSED
```

**Scheduling edges.**

| Kind | Edges |
|---|---|
| Recorded external input | ARCH-FREEZE FCS → ECS-S7-01; ARCH-FREEZE M3 → ECS-S7-04, ECS-S7-05 |
| Published joint revision, input of the freeze candidate | ECS-S6-01 → ECS-S7-01 (M3 is recorded by then, because the publication that ECS-S6-01 needs follows ARCH-FREEZE closure) |
| Recorded freeze candidate and its replays | ECS-S7-01 → ECS-S7-02, ECS-S7-05, ECS-S7-07; ECS-S7-02 → ECS-S7-03 |
| Campaign D findings are the input of their correction | ECS-S7-05 → ECS-S7-06 |
| Terminal closure | ECS-S6-01, ECS-S7-03, ECS-S7-04, ECS-S7-06, ECS-S7-07 → ECS-S7-08 → ECS-S7-09 |

**Code inputs inside the GCA composition** (after `soft:`): ECS-S1-02 → ECS-S1-03; ECS-S1-01 → ECS-S1-05; ECS-S1-05 → ECS-S1-06, ECS-S1-07, ECS-S1-09; ECS-S1-08 → ECS-S1-09; ECS-S1-09 → ECS-S1-10, ECS-S1-11; ECS-S1-06, ECS-S1-07, ECS-S1-09, ECS-S1-11 → ECS-S1-12; ECS-S1-03, ECS-S1-04, ECS-S1-10, ECS-S1-12 → ECS-S1-13; ECS-S1-10 → ECS-S1-15. The successor needs the delivered code, not its acceptance: the code is available as soon as it is on the integration branch, and the part of the successor that consumes it is written after that. These relations are real and keep the order of integration, but they do not stand before `soft:`, because the engine would then hold the successor until the predecessor is accepted, which for unpublished work is after publication (1.8b C). The predecessor must still be accepted before the successor is accepted.

**Evidence inputs.** All other relations of roadmap §7 are kept after `soft:`, as evidence inputs: EC-07 → EC-08; EC-01..04, EC-07 → EC-19; EC-10..13 → EC-09; EC-24 → EC-17, EC-16; EC-01..14, 19, 20 → EC-15 (final); EC-15 → EC-17 → EC-16; EC-16, 17, 24 → EC-25; EC-15, 16, 17, 25 → EC-18; EC-01..22, 24, 25 → EC-23 → EC-26. As section 1.11 says, a task is accepted only when all its code and evidence inputs are accepted; the engine schedules by the edges before `soft:` alone, so whoever accepts the task checks both. EC-02 → EC-07 is kept through ECS-S1-03. The edge EC-05 → EC-06 is not applied to the durable stores (ECS-S1-08), which do not consume the composition; EC-04, EC-14, EC-21 and EC-22 depend only on code drift, as in the roadmap.

**Effect of a later change.** No event reopens a stage or a campaign as a whole.

| Event | Effect |
|---|---|
| Product change after an evidence revision | change-impact rule (1.8a point 3): only the affected evidence is rerun, including the affected part of S2 |
| Independent audit FAIL | the failed items return to their producing task; other verdicts stand |
| Campaign D finding | correction in ECS-S7-06; ECS-S7-01..ECS-S7-04 are renewed only for what the correction affects |
| Product change on a held path after G2 | the path of I-6: an invalidation decided by the ARCH-FREEZE authority, or its post-freeze policy after closure (1.8b C); EC invalidates no rung itself |
| External input recorded for an exact blocker | the blocker is settled in its source task, or in ECS-S7-07 when it is bound to the freeze candidate |

**One-time adoption by a campaign in progress.** The existing execution record is synchronized once with this specification; no new record is opened. Accepted work and its evidence stay as recorded. The outcome is checked for removed, ambiguous, unreadable and reopened entries, and obsolete waits are released by supported operations, never by editing the record. Work that is unmerged, unrun or unaudited is never recorded as accepted because of the adoption. Execution then continues in the phase the campaign has actually reached.

---

## Part IV – Final acceptance criteria

### 4.1 EC PRODUCT COMPLETE iff all true

| ID | Condition | Satisfied by |
|---|---|---|
| P1 | R01–R19 each accepted separately with evidence; R20 joint record accepted on one revision. | S1, S2, ECS-S3-09, ECS-S3-15, ECS-S5-01, ECS-S5-27, ECS-S5-32, ECS-S5-44, ECS-S6-01 |
| P2 | The authenticated strict run (1.8) is green 3/3 with STRICT witness on the joint qualification revision. | ECS-S1-13, ECS-S6-01 |
| P3 | 151 work items, 240 findings, 1073 debt rows each dispositioned once or bound to an exact external blocker; no EC-owned mandatory blocker; no unclassified invalidation. | ECS-S5-43, ECS-S5-44 |
| P4 | Results on `development`, bound to their revisions (C11, C21). | ECS-S6-01 |

### 4.2 EC CLOSED iff all true (closure rule: none NOT_MET, BLOCKED or NOT_VERIFIED; evidence revision recorded; partial never meets)

| ID | Condition | Satisfied by |
|---|---|---|
| C01 | 240 Campaign A findings dispositioned | ECS-S3-09, ECS-S5-27, ECS-S5-32, ECS-S5-42, ECS-S5-44, ECS-S7-07 |
| C02 | 51 Campaign B IDs | ECS-S5-15..ECS-S5-26, ECS-S5-27, ECS-S7-07 |
| C03 | WB01–WB12 executed | ECS-S5-15..ECS-S5-26, ECS-S5-27 |
| C04 | Campaign C: both findings and replay | ECS-S5-28..ECS-S5-32, ECS-S7-07 |
| C05 | 1073 EDER rows | ECS-S3-10..ECS-S3-15, ECS-S7-07 |
| C06 | FRZ mandatory evidence; no open architecture criterion (external) | ECS-S3-03, ECS-S7-07 |
| C07 | No unresolved BLOCKER | ECS-S5-40, ECS-S5-42, ECS-S7-06, ECS-S7-07 |
| C08 | No critical-invariant violation on qualified revision | ECS-S5-37, ECS-S6-01, ECS-S7-07 |
| C09 | Requalifications done | ECS-S5-31, ECS-S7-04 |
| C10 | Change impact baseline → qualified | ECS-S5-44, ECS-S7-02 |
| C11 | Evidence bound to revision | ECS-S5-44, ECS-S7-03 |
| C12 | No unauthorized scope exclusion | ECS-S1-16, ECS-S5-44 |
| C13 | No implicit deviation | ECS-S5-44 |
| C14 | No unexplained failing test | ECS-S0-02, ECS-S5-38, ECS-S5-42, ECS-S7-07 |
| C15 | No unauthorized fallback in PRODUCT/STRICT | ECS-S1-04, ECS-S1-05, ECS-S1-12, ECS-S7-07 |
| C16 | No foreign execution authority | ECS-S1-07, ECS-S5-42, ECS-S7-07 |
| C17 | Tenant isolation | ECS-S1-08, ECS-S1-12, ECS-S5-37, ECS-S7-07 |
| C18 | Every residual has an owner | ECS-S3-09, ECS-S3-15 |
| C19 | Independent audit under IIAC in force (external IIAC state) | ECS-S5-35, ECS-S7-07 |
| C20 | Reproducible dossiers A, B, C, D | ECS-S5-27, ECS-S5-32, ECS-S5-43, ECS-S6-01, ECS-S7-06 |
| C21 | Published on integration branch | ECS-S6-01, ECS-S7-09 |
| C22 | Consistency with canonical architecture documents | ECS-S4-02, ECS-S5-44 |
| C23 | One implementation owner across EQO and ARCH-FREEZE | ECS-S1-16, ECS-S5-44 |
| C24 | No unknown freeze impact; BLOCKS not deferred past freeze | ECS-S5-40, ECS-S7-07 |
| C25 | EQO closure record exists | ECS-S7-09 |

---

## Part V – Conformance to the template

This document follows Part V of the ARCH-FREEZE Delivery Specification: Part I sections 1.1–1.11; Part II stages with closure evidence and the SDD block of section 1.11; two parametric tasks for structurally identical instances with per-instance tables; Part III dependencies, closure flow and change effects; Part IV final criteria mapped to tasks; Appendix A requirement → task mapping covering 100% of the sources; Appendix B legacy-ID mapping; state-freedom and independence from execution tooling.

---
## Appendix A – Requirement → task mapping (100%)

### A.1 EC04 requirements R01–R20

| Req | Content (summary of the binding text in the requirement trace) | Task(s) |
|---|---|---|
| R01 | Single projection owner; four mechanisms absent; Nexus gate 8/8; plugin ABI, D4; no smoke with `production_mode=False` | ECS-S1-01 |
| R02 | Locked OTel SDK contract behind `OtlpTransportPort`; real HTTP/gRPC collectors; no false pass or silent loss | ECS-S1-02 |
| R03 | P2C admission 7/7; OTLP delivery never blocks admission | ECS-S1-03 |
| R04 | Launcher lease lifecycle 4/4; production refusal of missing endpoint | ECS-S1-04 |
| R05 | Strict runtime composition, `production_mode=True`, exact admission, no LAB fallback | ECS-S1-05, ECS-S1-13 |
| R06 | Policy bundle and identity provenance | ECS-S1-06 |
| R07 | Same-instance durable authority and ownership; no in-memory | ECS-S1-07 |
| R08 | Health 200, listing, completed `external_contractor.adapt`, smoke 3/3, STRICT witness | ECS-S1-13 |
| R09 | D4, AC3, revision-mismatch, tier-boundary tests; no assertion weakened | ECS-S1-14 |
| R10 | Exact compat-membership delta with negatives | ECS-S2-01 |
| R11 | 26 production paths; replay gates; LKW residuals; DUP-X pin | ECS-S2-03 |
| R12 | Inventory drift: one stale row, blobs identical | ECS-S2-02 |
| R13 | 186 findings: 34 kept, 77 obligation patches, corrections among 57 delivered, exact blockers | ECS-S3-01..ECS-S3-09, ECS-S5-03, ECS-S5-34..ECS-S5-41, ECS-S5-44 |
| R14 | 1073 debt rows, verified before, deterministic after, reviewable delta | ECS-S3-10..ECS-S3-15, ECS-S5-39 |
| R15 | Evidence reuse classes REUSED / INVALIDATED / REEXECUTED / REVALIDATION_REQUIRED | ECS-S5-01, ECS-S5-43, ECS-S7-03 |
| R16 | Campaign C: 18 surfaces, targeted replays, PT-Q with owner | ECS-S5-28..ECS-S5-32, ECS-S7-04 |
| R17 | Campaign B: 13 W2, 12 WB, 51 findings, hashed probes | ECS-S5-02..ECS-S5-27 |
| R18 | 151 items, dependencies, C01–C25 matrix, changes since checkpoint | ECS-S5-44, ECS-S7-08 |
| R19 | Integrity elements and owner binding | ECS-S1-16 |
| R20 | Consolidated joint qualification of R01–R19 | ECS-S6-01 |

### A.2 Roadmap rows EC-01..EC-26

| Row | Task(s) | Row | Task(s) |
|---|---|---|---|
| EC-01 | ECS-S1-01 | EC-14 | ECS-S3-10..ECS-S3-15 |
| EC-02 | ECS-S1-02 | EC-15 | ECS-S5-01, ECS-S5-43 |
| EC-03 | ECS-S1-03 | EC-16 | ECS-S5-28..ECS-S5-32 |
| EC-04 | ECS-S1-04 | EC-17 | ECS-S5-02..ECS-S5-27 |
| EC-05 | ECS-S1-05, ECS-S1-06, ECS-S1-07 | EC-18 | ECS-S5-44 |
| EC-06 | ECS-S1-08..ECS-S1-11 | EC-19 | ECS-S1-16 |
| EC-07 | ECS-S1-12, ECS-S1-13 | EC-20 | ECS-S1-15 (EC-owned case also ECS-S1-10) |
| EC-08 | ECS-S2-01..ECS-S2-03 | EC-21 | ECS-S4-01 |
| EC-09 | ECS-S3-05..ECS-S3-09 | EC-22 | ECS-S4-02 |
| EC-10 | ECS-S3-01 | EC-23 | ECS-S6-01 |
| EC-11 | ECS-S3-02 | EC-24 | ECS-S0-01..ECS-S0-03 |
| EC-12 | ECS-S3-03, ECS-S5-29 | EC-25 | ECS-S5-33..ECS-S5-42, ECS-S7-07 |
| EC-13 | ECS-S3-04 | EC-26 | ECS-S7-01..ECS-S7-09 |

Product-complete rows EC-01..EC-25 map only to stages S0–S6; EC-26 maps only to S7 (EC-25 has a post-freeze-candidate part, ECS-S7-07, which belongs to closure).

### A.3 Closure criteria C01–C25 and roadmap section 12

C01–C25: Part IV, table 4.2 (every criterion has at least one satisfying task). Roadmap section 12 closure conditions: R01–R20 → ECS-S6-01; Campaign dossiers → ECS-S5-27, ECS-S5-32, ECS-S7-06; FCS ancestry → ECS-S7-01, ECS-S7-09; "EC product complete, closure blocked" state → ECS-S6-01 record when S7 inputs are missing.

### A.4 Source work items (151) → task

Every `TASK_ID` of `EQO_MASTER_COMPLETION_WBS.json` appears exactly once. Historical DAG edges are requirement input only; the binding order is the **Depends** fields (Part III). The WB stage items (DES, EXE, EVD, DIS, AUD, COR, DRV, CLS) of each work area are the eight stage records of its ECS-S5-15..ECS-S5-26 instance.

| Task | Work items | Count |
|---|---|---|
| ECS-S0-01 | EQO-W0-01, EQO-W0-02, EQO-W0-05 | 3 |
| ECS-S0-02 | EQO-W0-03 | 1 |
| ECS-S0-03 | EQO-W0-04 | 1 |
| ECS-S3-05 (split rows ECS-S3-01..ECS-S3-04) | EQO-W4-02 | 1 |
| ECS-S3-06 | EQO-W4-03 | 1 |
| ECS-S3-07 | EQO-W4-04 | 1 |
| ECS-S3-08 | EQO-W4-05 | 1 |
| ECS-S3-09 | EQO-W4-01, EQO-W4-CLS | 2 |
| ECS-S3-09, ECS-S5-27, ECS-S5-44 | EQO-CL-01 | 1 |
| ECS-S3-10 | EQO-E-01 | 1 |
| ECS-S3-11 | EQO-E-02 | 1 |
| ECS-S3-12 | EQO-E-03 | 1 |
| ECS-S3-13 | EQO-E-04 | 1 |
| ECS-S3-14 | EQO-E-05 | 1 |
| ECS-S3-15 | EQO-E-CLS | 1 |
| ECS-S5-01, ECS-S5-43 | EQO-RV-01 | 1 |
| ECS-S5-02 | EQO-W2-01 | 1 |
| ECS-S5-03 | EQO-W2-02 | 1 |
| ECS-S5-04 | EQO-W2-03 | 1 |
| ECS-S5-05 | EQO-W2-04 | 1 |
| ECS-S5-06 | EQO-W2-05 | 1 |
| ECS-S5-07 | EQO-W2-06 | 1 |
| ECS-S5-08 | EQO-W2-07 | 1 |
| ECS-S5-09 | EQO-W2-08 | 1 |
| ECS-S5-10 | EQO-W2-09 | 1 |
| ECS-S5-11 | EQO-W2-10 | 1 |
| ECS-S5-12 | EQO-W2-11 | 1 |
| ECS-S5-13 | EQO-W2-12 | 1 |
| ECS-S5-14 | EQO-W2-13 | 1 |
| ECS-S5-15 | EQO-W3-WB01-DES, EQO-W3-WB01-EXE, EQO-W3-WB01-EVD, EQO-W3-WB01-DIS, EQO-W3-WB01-AUD, EQO-W3-WB01-COR, EQO-W3-WB01-DRV, EQO-W3-WB01-CLS | 8 |
| ECS-S5-16 | EQO-W3-WB02-DES, EQO-W3-WB02-EXE, EQO-W3-WB02-EVD, EQO-W3-WB02-DIS, EQO-W3-WB02-AUD, EQO-W3-WB02-COR, EQO-W3-WB02-DRV, EQO-W3-WB02-CLS | 8 |
| ECS-S5-17 | EQO-W3-WB03-DES, EQO-W3-WB03-EXE, EQO-W3-WB03-EVD, EQO-W3-WB03-DIS, EQO-W3-WB03-AUD, EQO-W3-WB03-COR, EQO-W3-WB03-DRV, EQO-W3-WB03-CLS | 8 |
| ECS-S5-18 | EQO-W3-WB04-DES, EQO-W3-WB04-EXE, EQO-W3-WB04-EVD, EQO-W3-WB04-DIS, EQO-W3-WB04-AUD, EQO-W3-WB04-COR, EQO-W3-WB04-DRV, EQO-W3-WB04-CLS | 8 |
| ECS-S5-19 | EQO-W3-WB05-DES, EQO-W3-WB05-EXE, EQO-W3-WB05-EVD, EQO-W3-WB05-DIS, EQO-W3-WB05-AUD, EQO-W3-WB05-COR, EQO-W3-WB05-DRV, EQO-W3-WB05-CLS | 8 |
| ECS-S5-20 | EQO-W3-WB06-DES, EQO-W3-WB06-EXE, EQO-W3-WB06-EVD, EQO-W3-WB06-DIS, EQO-W3-WB06-AUD, EQO-W3-WB06-COR, EQO-W3-WB06-DRV, EQO-W3-WB06-CLS | 8 |
| ECS-S5-21 | EQO-W3-WB07-DES, EQO-W3-WB07-EXE, EQO-W3-WB07-EVD, EQO-W3-WB07-DIS, EQO-W3-WB07-AUD, EQO-W3-WB07-COR, EQO-W3-WB07-DRV, EQO-W3-WB07-CLS | 8 |
| ECS-S5-22 | EQO-W3-WB08-DES, EQO-W3-WB08-EXE, EQO-W3-WB08-EVD, EQO-W3-WB08-DIS, EQO-W3-WB08-AUD, EQO-W3-WB08-COR, EQO-W3-WB08-DRV, EQO-W3-WB08-CLS | 8 |
| ECS-S5-23 | EQO-W3-WB09-DES, EQO-W3-WB09-EXE, EQO-W3-WB09-EVD, EQO-W3-WB09-DIS, EQO-W3-WB09-AUD, EQO-W3-WB09-COR, EQO-W3-WB09-DRV, EQO-W3-WB09-CLS | 8 |
| ECS-S5-24 | EQO-W3-WB10-DES, EQO-W3-WB10-EXE, EQO-W3-WB10-EVD, EQO-W3-WB10-DIS, EQO-W3-WB10-AUD, EQO-W3-WB10-COR, EQO-W3-WB10-DRV, EQO-W3-WB10-CLS | 8 |
| ECS-S5-25 | EQO-W3-WB11-DES, EQO-W3-WB11-EXE, EQO-W3-WB11-EVD, EQO-W3-WB11-DIS, EQO-W3-WB11-AUD, EQO-W3-WB11-COR, EQO-W3-WB11-DRV, EQO-W3-WB11-CLS | 8 |
| ECS-S5-26 | EQO-W3-WB12-DES, EQO-W3-WB12-EXE, EQO-W3-WB12-EVD, EQO-W3-WB12-DIS, EQO-W3-WB12-AUD, EQO-W3-WB12-COR, EQO-W3-WB12-DRV, EQO-W3-WB12-CLS | 8 |
| ECS-S5-28 | EQO-C-01 | 1 |
| ECS-S5-29 | EQO-C-02 | 1 |
| ECS-S5-30 | EQO-C-03 | 1 |
| ECS-S5-31 | EQO-C-04 | 1 |
| ECS-S5-32 | EQO-C-CLS | 1 |
| ECS-S5-33 | EQO-X-01 | 1 |
| ECS-S5-34 | EQO-X-02 | 1 |
| ECS-S5-35 | EQO-X-03 | 1 |
| ECS-S5-36 | EQO-X-04 | 1 |
| ECS-S5-37 | EQO-X-05 | 1 |
| ECS-S5-38 | EQO-X-06 | 1 |
| ECS-S5-39 | EQO-X-07 | 1 |
| ECS-S5-40 | EQO-X-08 | 1 |
| ECS-S7-01 | EQO-W7-01 | 1 |
| ECS-S7-02 | EQO-W7-02 | 1 |
| ECS-S7-03 | EQO-W7-03 | 1 |
| ECS-S7-04 | EQO-C-05, EQO-W7-04 | 2 |
| ECS-S7-05 | EQO-W8-01 | 1 |
| ECS-S7-06 | EQO-W8-02, EQO-W8-CLS | 2 |
| ECS-S7-08 | EQO-W9-01 | 1 |
| ECS-S7-09 | EQO-W9-02 | 1 |

Total: 151 work items; work items without task: 0.
### A.5 Campaign A findings (240) → task

Every finding of `EQO_A_REM_MASTER_FINDING_MATRIX.jsonl` appears exactly once (route as in the requirement trace). ECS-S3-09 (W4 accounting), ECS-S5-27 (Campaign B), ECS-S5-32 (Campaign C), ECS-S5-42 (cross-cutting) and ECS-S5-44 (completeness) additionally account for every row of their scope; ECS-S5-33 runs the gate named by EQOA-A4-003 and EQOA-A4-004.

| Task | Route | Count | Findings |
|---|---|---|---|
| ECS-S3-01 | EQO-W4-02 / EC-09/EC-10 | 1 | EQOA-A3-018 |
| ECS-S3-02 | EQO-W4-02 / EC-09/EC-11 | 1 | EQOA-A4-018 |
| ECS-S3-03 | EQO-W4-02 / EC-09/EC-12 | 1 | EQOA-A6-005 |
| ECS-S3-04 | EQO-W4-02 / EC-09/EC-13 | 1 | EQOA-A6-008 |
| ECS-S3-05 | EQO-W4-02 / EC-09 | 91 | EQOA-A1-001, EQOA-A1-002, EQOA-A1-003, EQOA-A1-004, EQOA-A1-005, EQOA-A1-006, EQOA-A1-009, EQOA-A1-010, EQOA-A1-013, EQOA-A1-014, EQOA-A1-019, EQOA-A1-020, EQOA-A1-022, EQOA-A1-023, EQOA-A1-024, EQOA-A2-006, EQOA-A2-007, EQOA-A2-010, EQOA-A2-011, EQOA-A2-012, EQOA-A2-014, EQOA-A2-015, EQOA-A2-016, EQOA-A2-018, EQOA-A2-021, EQOA-A2-026, EQOA-A2-028, EQOA-A2-029, EQOA-A2-032, EQOA-A2-033, EQOA-A2-036, EQOA-A2-039, EQOA-A2-044, EQOA-A2-045, EQOA-A2-046, EQOA-A3-001, EQOA-A3-002, EQOA-A3-003, EQOA-A3-005, EQOA-A3-006, EQOA-A3-009, EQOA-A3-015, EQOA-A3-017, EQOA-A3-020, EQOA-A3-023, EQOA-A3-024, EQOA-A3-028, EQOA-A3-029, EQOA-A4-005, EQOA-A4-010, EQOA-A4-014, EQOA-A4-021, EQOA-A4-022, EQOA-A4-023, EQOA-A4-028, EQOA-A4-029, EQOA-A4-033, EQOA-A4-038, EQOA-A4-041, EQOA-A5-004, EQOA-A5-005, EQOA-A5-008, EQOA-A5-014, EQOA-A6-003, EQOA-A7-001, EQOA-A7-002, EQOA-A7-004, EQOA-A7-006, EQOA-A7-011, EQOA-A7-012, EQOA-A7-016, EQOA-A7-020, EQOA-A7-022, EQOA-A7-024, EQOA-A7-026, EQOA-A7-032, EQOA-A7-033, EQOA-A7-034, EQOA-A7-035, EQOA-A8-001, EQOA-A8-005, EQOA-A8-007, EQOA-A8-008, EQOA-A8-009, EQOA-A8-010, EQOA-A8-011, EQOA-A8-015, EQOA-A8-016, EQOA-A8-018, EQOA-A8-019, EQOA-A8-023 |
| ECS-S3-06 | EQO-W4-03 / EC-09 | 69 | EQOA-A0-001, EQOA-A0-002, EQOA-A0-003, EQOA-A0-004, EQOA-A0-005, EQOA-A0-006, EQOA-A1-011, EQOA-A1-018, EQOA-A2-004, EQOA-A2-008, EQOA-A2-020, EQOA-A2-022, EQOA-A2-034, EQOA-A2-037, EQOA-A2-038, EQOA-A2-040, EQOA-A2-041, EQOA-A2-042, EQOA-A2-048, EQOA-A2-050, EQOA-A3-007, EQOA-A3-008, EQOA-A3-010, EQOA-A3-014, EQOA-A3-016, EQOA-A3-022, EQOA-A3-025, EQOA-A3-026, EQOA-A4-002, EQOA-A4-009, EQOA-A4-011, EQOA-A4-012, EQOA-A4-013, EQOA-A4-016, EQOA-A4-017, EQOA-A4-019, EQOA-A4-024, EQOA-A4-030, EQOA-A4-032, EQOA-A4-035, EQOA-A4-036, EQOA-A4-043, EQOA-A4-046, EQOA-A5-001, EQOA-A5-006, EQOA-A5-009, EQOA-A6-001, EQOA-A6-002, EQOA-A6-006, EQOA-A7-008, EQOA-A7-010, EQOA-A7-014, EQOA-A7-015, EQOA-A7-017, EQOA-A7-018, EQOA-A7-019, EQOA-A7-023, EQOA-A7-025, EQOA-A7-027, EQOA-A7-036, EQOA-A8-002, EQOA-A8-003, EQOA-A8-004, EQOA-A8-012, EQOA-A8-013, EQOA-A8-014, EQOA-A8-017, EQOA-A8-021, EQOA-A8-022 |
| ECS-S3-07 | EQO-W4-04 / EC-09 | 5 | EQOA-A0-008, EQOA-A2-035, EQOA-A3-013, EQOA-A3-030, EQOA-A5-011 |
| ECS-S3-08 | EQO-W4-05 / EC-09 | 5 | EQOA-A1-007, EQOA-A1-016, EQOA-A2-013, EQOA-A4-008, EQOA-A5-013 |
| ECS-S5-03 | EQO-W2-02 / EC-17 | 2 | EQOA-A4-003, EQOA-A4-004 |
| ECS-S5-15 | WB01 / EC-17 | 5 | EQOA-A1-021, EQOA-A4-015, EQOA-A4-044, EQOA-A5-003, EQOA-A7-030 |
| ECS-S5-16 | WB02 / EC-17 | 6 | EQOA-A4-006, EQOA-A4-027, EQOA-A7-009, EQOA-A7-028, EQOA-A7-031, EQOA-A8-006 |
| ECS-S5-17 | WB03 / EC-17 | 4 | EQOA-A3-027, EQOA-A4-026, EQOA-A4-031, EQOA-A4-037 |
| ECS-S5-18 | WB04 / EC-17 | 3 | EQOA-A2-047, EQOA-A5-015, EQOA-A7-013 |
| ECS-S5-19 | WB05 / EC-17 | 5 | EQOA-A2-009, EQOA-A3-011, EQOA-A4-007, EQOA-A4-020, EQOA-A7-021 |
| ECS-S5-20 | WB06 / EC-17 | 3 | EQOA-A4-025, EQOA-A4-042, EQOA-A5-002 |
| ECS-S5-21 | WB07 / EC-17 | 4 | EQOA-A2-043, EQOA-A2-049, EQOA-A4-034, EQOA-A4-045 |
| ECS-S5-23 | WB09 / EC-17 | 2 | EQOA-A2-027, EQOA-A4-040 |
| ECS-S5-24 | WB10 / EC-17 | 3 | EQOA-A2-019, EQOA-A2-030, EQOA-A5-012 |
| ECS-S5-25 | WB11 / EC-17 | 10 | EQOA-A1-008, EQOA-A1-012, EQOA-A1-015, EQOA-A2-023, EQOA-A2-024, EQOA-A2-051, EQOA-A6-007, EQOA-A7-003, EQOA-A7-007, EQOA-A7-037 |
| ECS-S5-26 | WB12 / EC-17 | 6 | EQOA-A2-031, EQOA-A3-019, EQOA-A4-039, EQOA-A4-047, EQOA-A5-010, EQOA-A8-020 |
| ECS-S5-28 | Campaign C / EC-16 | 1 | EQOA-A3-004 |
| ECS-S5-29 | Campaign C / EC-16; coverage-map extension in EC-12 | 1 | EQOA-A6-004 |
| ECS-S5-34 | EQO-X-02 / EC-25 | 2 | EQOA-A2-001, EQOA-A2-002 |
| ECS-S5-35 | EQO-X-03 / EC-25 | 1 | EQOA-A0-007 |
| ECS-S5-36 | EQO-X-04 / EC-25 | 1 | EQOA-A5-007 |
| ECS-S5-37 | EQO-X-05 / EC-25 | 1 | EQOA-A3-012 |
| ECS-S5-40 | EQO-X-08 / EC-25 | 5 | EQOA-A1-017, EQOA-A2-017, EQOA-A3-021, EQOA-A7-005, EQOA-A7-029 |
| ECS-S5-41 | EC-25 (merge identity) | 1 | EQOA-A2-025 |

Total: 240 findings; findings without task: 0.
### A.6 Evidence-debt register (1073 rows) → task

| Scope | Task |
|---|---|
| Uniqueness and before values of all 1073 rows | ECS-S3-10 |
| Mechanical classification and severity of all rows | ECS-S3-11 |
| Owner confirmation (five owner-gap lists) | ECS-S3-12 |
| 174 `independent_audit_ref` rows and every row with audit need | ECS-S3-13; freeze-SHA re-audit ECS-S7-07 |
| Impact, exceptions, lifecycle, meta-link holds | ECS-S3-14 |
| Disposition of every row, before/after delta | ECS-S3-15 |
| EDER-N-0001, EDER-N-0002 | ECS-S5-39 |
| Row presence once in the completeness matrix; C05 | ECS-S5-44, ECS-S7-08 |

Total: 1073 rows, each covered by ECS-S3-10..ECS-S3-15; rows without task: 0.

### A.7 Operator-reserved decisions and other binding decisions

| Decision | Task(s) |
|---|---|
| D-1 thresholds, initial actions | ECS-S1-11, ECS-S1-12 |
| D-2 debt owners, exceptions, BLOCKS, accepted limitations | ECS-S3-06, ECS-S3-12, ECS-S3-14, ECS-S5-27, ECS-S5-40, ECS-S7-07 |
| D-3 A4-040 | ECS-S5-14, ECS-S5-23, ECS-S7-07 |
| D-4 scope, criteria, requirement, vendor, cost, production configuration, live provider | escalation from any task; never taken by a task |
| D-5 freeze rungs, repository settings, IIAC entry into force, Path B | ECS-S3-03, ECS-S5-35, ECS-S7-01, ECS-S7-04 |
| OD-EQO-04 (W2-13) | ECS-S5-14 |
| OD-EQO-09 (debt owners) | ECS-S3-12 |
| OD-EQO-10 (debt impact and exceptions) | ECS-S3-14 |
| OD-031 (WB03) | ECS-S5-17 |
| OD-EC-P2-SCOPE (strict product scope, decided) | ECS-S1-05..ECS-S1-13 |
| OD-EC-R04-LIFECYCLE-REPAIR-01 | ECS-S1-04 |

### A.8 Roadmap binding rules (sections 7, 8, 10)

| Rule | Where enforced |
|---|---|
| §7 dependency order | Part III (scheduling edges and evidence inputs listed; non-real edges named) |
| §8 evidence rules (revision binding, real exit code, preserved history, reuse classes, no gate bypass) | Q1–Q6, 1.8a; ECS-S5-01, ECS-S5-43, ECS-S7-03 |
| §10 held paths frozen from G2 | I-6; S1 and S3 product tasks; ECS-S7-06 |
| §10 PT-Q02 inputs (EC-09, EC-14, EC-16, A4-003/A4-004) | ECS-S3-09, ECS-S3-15, ECS-S5-32, ECS-S5-33 |
| §10 PT-Q05..Q13, FCS, M3 reused | ECS-S7-01, ECS-S7-04, ECS-S7-05 |
| §10 EC-10..EC-13 and two EC-20 cases delivered by ARCH-FREEZE, EC verifies residue | ECS-S3-01..ECS-S3-04, ECS-S1-15 |
| §10 A4-040 and GCA strict serving command ARCH-FREEZE-owned, recorded result before EC-26 | X-5; ECS-S1-13, ECS-S5-23, ECS-S7-07 |
| §10 FRZ evidence (C06), IIAC (C19) consumed | ECS-S3-03, ECS-S5-35, ECS-S7-07 |
| §12 closure conditions | A.3 |

---

## Appendix B – Legacy ID → task mapping

| Legacy ID | Content | Task(s) |
|---|---|---|
| EC-P-00, EC-P-00b, EC-P-01 | Snapshot, census | ECS-S0-01 |
| EC-P-02, EC-P-08 | R04 lifecycle | ECS-S1-04 |
| EC-P-03, EC-P-04, EC-P-12 | Strict composition | ECS-S1-05, ECS-S1-13 |
| EC-P-05, EC-P-06 | Post-run governance, GCA host composition | ECS-S1-09, ECS-S1-12 |
| EC-P-07, EC-P-09 | R01 projection, nexus import | ECS-S1-01, ECS-S1-16 |
| EC-P-10 | Compat and replay delta | ECS-S2-01, ECS-S2-03 |
| EC-P-11 | Durable stores | ECS-S1-08, ECS-S1-12 |
| EC-P-13 | Pre-LLM provenance stamp | ECS-S1-06 |
| EC-P-14 | W4 findings | ECS-S3-01..ECS-S3-09 |
| EC-P-15 | Evidence debt | ECS-S3-10..ECS-S3-15 |
| EC-P-16 | OTLP, P2C | ECS-S1-02, ECS-S1-03 |
| EC-P-17 | Definitions R15–R18, R20 | ECS-S5-01, ECS-S5-27, ECS-S5-32, ECS-S5-44, ECS-S6-01 |
| EC-P-18, EC-P-26 | R19 | ECS-S1-16 |
| EC-P-19 | SCHED-01 | ECS-S4-01 |
| EC-P-20 | Pre-existing failure triage | ECS-S1-15 |
| EC-P-21 | External gates (EVOL-X A-11, TRACE-X) | ECS-S4-02, ECS-S6-01 |
| EC-P-22 | Completeness | ECS-S0-01, ECS-S5-44 |
| EC-P-23 | Closure evidence pack | ECS-S6-01 |
| NEW-P3 | Production GovernanceService composition | ECS-S1-09, ECS-S1-12 |
| NEW-PRELLM | Pre-LLM default-allow provenance | ECS-S1-06 |
| NEW-NEXUS | Nexus import fix in memory provider admission | ECS-S1-01 |
| NEW-STORE | Durable stores for GCA replay and metrics | ECS-S1-08, ECS-S1-12 |
| NEW-DEF | Definitions R15–R18, R20 | ECS-S5-01, ECS-S5-44 |
| NEW-TRIAGE | Four pre-existing failures | ECS-S1-15 |
| NEW-CLOSE | Closure evidence pack | ECS-S6-01 |
| NEW-REPLAY | REPLAY-X fixes | ECS-S2-03 |
| T-IGX-097-B | R05–R09 package B | ECS-S1-05..ECS-S1-14 |
| T-IGX-098-A | R01, R19 package 0 | ECS-S1-01, ECS-S1-16 |
| T-IGX-098-B | R10–R12 | ECS-S2-01..ECS-S2-03 |
| T-IGX-098-C | R02–R04 | ECS-S1-02..ECS-S1-04 |
| T-IGX-098-D | R13 | ECS-S3-01..ECS-S3-09 |
| T-IGX-098-E | R14 | ECS-S3-10..ECS-S3-15 |
| T-IGX-101-A | EVOL-X A-11 external gate | ECS-S6-01 (consumed external state) |
| T-IGX-102-A, T-IGX-104-A | Post-run governance; R04 repair (EC-0009) | ECS-S1-09; ECS-S1-04 |
| T-IGX-105-A .. T-IGX-111-A | NEW-PRELLM, NEW-NEXUS, NEW-STORE, NEW-DEF, NEW-TRIAGE, NEW-CLOSE, NEW-REPLAY | as the NEW-* rows |
| AUD-EC04-07 | Joint qualification audit | ECS-S6-01 |
| SCHED-Q1..SCHED-Q15 | SCHED-01 recertification | ECS-S4-01 |
| TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1, TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1 | TRACE-X residual rows | ECS-S4-02 |
| KR-01..KR-28 | Known-red rows | ECS-S0-02, ECS-S5-38 |
| EDER-N-0001, EDER-N-0002 | New debt rows | ECS-S5-39 |
| EQO WBS (151), EQOA findings (240) | – | Appendix A.4, A.5 |
