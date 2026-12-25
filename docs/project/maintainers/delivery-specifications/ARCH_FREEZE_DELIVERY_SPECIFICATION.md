# ARCH-FREEZE Delivery Specification

**Document class:** executive delivery specification (Specification-Driven Development).
**Parent document:** [`ARCH_FREEZE_ROADMAP.md`](../qualification/ARCH_FREEZE_ROADMAP.md) – defines the goal and the scope of the undertaking.
**Canonical role:** this document is the **only** canonical source of detailed task definitions for ARCH-FREEZE. Any other task list, WBS, DAG or plan is historical or derived; where it disagrees with this document, this document wins.
**Spec baseline:** `development` at `0d6fad1e8` (2026-12-10). **Revision:** 2026-12-10 compatibility correction against the Execution Environment (decisions AF-SPEC-C1..C7) in the decision register; point corrections 2026-12-11 (Operator decision of that date): gap ownership in AFS-W2-04, and AFS-W2-10 / AFS-W4E-04 aligned with AF-SPEC-C3; point corrections 2026-12-11 (Operator decision package of that date, items D1, D2, D3 and D6): AFS-W2-04 goal and results, AFS-W2-06 historical delegation residue and review ownership, AFS-W2-08 PT-V03 sets and PT-V06 withdrawal; closure contract correction 2026-12-23 (section 1.8a, OD-AF-51, GitHub issue 2300); G2 candidate checkpoint stages 2026-12-23 (section 1.8, OD-AF-53); execution phases 2026-12-25 (section 1.8b, OD-AF-59); pin evidence before final qualification 2026-12-25 (section 1.8, OD-AF-70). The document is state-free: it defines *what* must be true, not *what is currently true*. Current status lives in the registers named in section 1.4.

---

## Part I – Frame

### 1.1 Purpose and use

A reader who receives only this document (plus read access to the repository) must be able to:

1. identify the complete list of tasks that bring ARCH-FREEZE to `CLOSED`;
2. execute each task from its definition alone, without reconstructing scope from historical plans;
3. verify each task, each stage and the whole undertaking against unambiguous criteria.

The document is independent of any tool, model, agent runtime or orchestration mechanism. It defines outcomes, contracts, dependencies and evidence; it does not define who executes a task or how work is coordinated.

### 1.2 Overarching goal

> **ARCH-FREEZE = CLOSED.** The Intergrax product architecture is frozen at a single, independently certified commit; every one of the 225 FRZ requirements in 26 families is either PASS at the certification commit with an independent audit row, or is a recorded, evidenced exclusion listed in section 1.5; the freeze is protected by live, verified post-freeze policy; and all final acceptance conditions **N1–N13** (section 4) hold at `FORMAL_CLOSURE_PUBLICATION`.

### 1.3 Scope

In scope (all of it is mandatory for `CLOSED`):

| Scope area | Content | Stage(s) |
|---|---|---|
| S-A Residual baseline work | W0–W2 residual nodes: node disposition, docs batches, debt register, closed-world, red classes, IIAC verifiers, diagnostic runs, tenant campaign, human-only settings, enforcement probes | W2 |
| S-B Product remediation | All remaining W3 product remediation (RW train, OP-B rows, quality-gate closures, known-red fixes, absorbed scope incl. Enterprise Campaign product work landing before G2) | W3 |
| S-C Pre-G2 repository deliverables | 9 guard/gate/engine task IDs: 8 active deliverables that must exist before the product freeze, 1 WITHDRAWN (AFS-W3G-03) | W3G |
| S-D Product freeze | G2 readiness and G2, independent pre-freeze audit, RB-2, R, FCS | G2, W4 |
| S-E Enforcement activation | Publication enforcement of the required checks and the enforcement-activation audit | W4E |
| S-F Pre-pin qualification preparation | Documentation completion, policy activation, manifests, ECAP revision, VBN dossier, pre-freeze ENT baseline, pre-pin decisions | W5 |
| S-G Certification run | Consolidated verification at one pinned SHA, M3 pin, independent B6 | W6 |
| S-H Independent re-acceptance and promotion | LOCK, independent audits, requalification, family promotions, coordination counters, ENTRY | W7 |
| S-I Admission and closure | Post-freeze verification, post-freeze baseline, independent confirmation, FRZ-FRZ dossier, formal admission decisions, closure publication, handoff, terminal consistency | W8 |

### 1.4 Registers (state lives here, not in this document)

| Register | Path | Role |
|---|---|---|
| Requirement checklist (authority) | `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` | FRZ row status and deciding authority |
| Requirement trace | [`ARCH_FREEZE_REQUIREMENT_TRACE.md`](../qualification/ARCH_FREEZE_REQUIREMENT_TRACE.md) | 225 rows / 26 families, semantic owner |
| SHA ladder | [`ARCH_FREEZE_SHA_LADDER.md`](../qualification/ARCH_FREEZE_SHA_LADDER.md) | ladder records (N1, N2) |
| Known-red register | `arch_freeze_program/known_red_register.v1.json` | KR-01..KR-28 and their classes |
| Remediation plan data | `RW_PLAN` / `rw_plan.v1.json` | row-level remediation binding |
| Decision register | [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](../qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md), `WP12_OPEN_QUESTIONS`, `OPERATOR_DECISIONS_2026-12-04` | decided / open decisions |
| Node ledger | `NODE_LEDGER` + archive `COVERAGE_MATRIX` | 218 historical node IDs, 0 unmapped |
| Engineering debt register | EDER | debt rows (N7) |
| Held-path freeze | `held_path_freeze.v1.json` | held paths frozen at G2 |

### 1.5 Exclusions (recorded, evidenced, never PASS-claimed)

| ID | Exclusion | Treatment | Source decision |
|---|---|---|---|
| X-1 | Path B live parts: FRZ-PRD-01, FRZ-PRD-02, FRZ-PRD-03 (live profile), FRZ-PRD-08 (live environment), FRZ-SEC-04 (live IdP); extended by OD-AF-27 to the live sub-row (B) of FRZ-REG-08, FRZ-SEC-01, FRZ-SEC-09, FRZ-REL-03, FRZ-REL-05, FRZ-REL-08, FRZ-REL-09, FRZ-REL-10, FRZ-REL-11, FRZ-PRD-04, FRZ-PRD-11, FRZ-PRD-12 (their architecture sub-row (A) is not excluded and must PASS) | Stay OPEN under PROD-Q; architecture-scoped part closed by AFS-W5-04 | DP-34, DP-35, OD-AF-18, OD-AF-27 |
| X-2 | FRZ-SEC-05/06 NOT_CLAIMED part (E2B / Modal / Daytona live isolation) | Frozen-scope exclusion; admission and isolation gates must still PASS | OD-AF-18 |
| X-3 | FRZ-PLG-02 | N/A WITH EVIDENCE under SCOPE-03 | SCOPE-03 |
| X-4 | VOID nodes: PT-Q10, PT-WE, T-AF2-MAIN-SYNC / T-IGX-050-K | Not executed; listed only for traceability | MEP-AF2 |
| X-5 | Optional node PT-S07 | Executed only if chosen; never blocks CLOSED | MEP-AF2 |
| X-6 | Real production integrations, new vendors, Docker, production configuration, deployment | Out of scope for ARCH-FREEZE | Operator freeze C10/C15 |

### 1.6 Invariants and binding contracts (apply to every task)

| ID | Invariant |
|---|---|
| Q1 | History is preserved; no rewriting of published history; evidence is append-only. |
| Q2 | Independence: every audit, acceptance and certification is performed by a party independent of the producer of the audited change; the certifier is distinct from the activation delegate; the four independent audit results PT-Q02 (AFS-W4-01), ECAP-2C (AFS-W7-03), PT-VBN (AFS-W7-04) and W8-INDEP-CONFIRM (AFS-W8-03) are distinct from each other. |
| Q3 | Red-first: every product remediation is preceded by a failing (red) test or gate proving the defect, then turned green by the fix. The test is written with the change; its red run (at the commit before the fix) and its green run are executed in phase 2 (section 1.8b), and no result is claimed before them. |
| Q4 | Reproducibility: every PASS is reproducible at its pinned SHA from a clean checkout. |
| Q5 | One consolidated verification: FRZ PASS is granted only at M3 with an independent audit row; PARTIAL, SCOPED or COMPENSATING is never final. |
| Q6 | Invalidating outcomes (MEP-AF2 section O causes 1–15) return the undertaking to the stage named by the cause; no PASS survives an invalidating outcome. |
| I-1 | Held-path freeze from G2: `intergrax/`, `agents/`, `applications/`, `pyproject.toml`, `uv.lock`, `scripts/`, `.github/` and the IIAC paths do not change after G2. A product change after G2 returns to W3/W4. |
| I-2 | A test or gate change after M3 returns to W6/W7. After M3 only the EBH-7 allowlist may change; `executable_identity_violations(M3, HEAD)` is empty. The scope of the repeated work is set by section 1.8a rule 2. |
| I-3 | `git diff G2 R` contains documentation only. Held paths at FCS equal G2; product tree at M3 equals G2. |
| I-4 | Every ladder SHA is an ancestor of `development`. |
| I-5 | Baseline JSON changes only through OD-AF-17 option A (allowlist). |
| I-6 | Tier boundaries: `intergrax/` imports nothing from `agents/` or `applications/`; `agents/` imports nothing from `applications/`. |
| I-7 | No secrets in source, arguments or logs; no new vendor, Docker or production configuration. |
| I-8 | Known-red at M3 is limited to classes ENV and OUT; every red is classified; unclassified = 0. |
| I-9 | Reserved decisions (ladder rungs FCS, M3, FRZ-FRZ, CLOSED; FRZ promotion; layer-A policy; protected paths; qualification statuses; requirement changes) are recorded by the deciding authority, never inferred. For the FCS and M3 pins the deciding authority may be the delegate of section 1.8a rule 3. |

### 1.7 SHA ladder

`G2 -> R -> FCS -> M3 -> ENTRY -> CLOSED`

| Rung | Definition | Decided by |
|---|---|---|
| AUDIT_BASELINE_2 | Baseline commit of the second independent audit | recorded |
| G2 | `development` commit after the last product change (including Enterprise Campaign product work) | deterministic, confirmed by PT-Q02 (E-14) |
| R | RB-2 phase-2 documentation commit; `git diff G2 R` docs only | routine |
| FCS | Product-freeze confirmation; held paths = G2 | deciding authority (or the delegate, section 1.8a) |
| M3 | EBH-7 pin = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA; product tree = G2 | deciding authority (OD-AF-14; or the delegate, section 1.8a) |
| ENTRY | L499 entry after W7 | recorded |
| AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION | Publication rungs of the certification | recorded |
| FORMAL_CLOSURE_PUBLICATION | Commit publishing the closure | deciding authority |
| CLOSED | Terminal state | deciding authority |

### 1.8 Definitions

- **PASS** – row or gate accepted at its pinned SHA with recorded evidence and, for FRZ rows, an independent audit row at M3.
- **OPEN / BLOCKED** – not yet accepted / cannot proceed; both must be 0 for architecture-scoped FRZ rows at ENTRY (except the W8 set FRZ-FRZ-01, 02, 09, 10, 13 which close in W8).
- **IMPLEMENTED — PENDING VERIFICATION** – the change of a task, repair or row exists on a branch and its required tests are written, and no required run, audit or verdict has been produced for it at the SHA the task requires. It is not PASS: it counts as neither complete nor accepted, satisfies no Acceptance criterion and changes no FRZ row status (section 1.8b).
- **N/A WITH EVIDENCE** – non-applicability recorded with evidence and decision source.
- **Independent** – performed by a party that did not produce the audited artifact (Q2).
- **Evidence bundle** – the verifiable output of a task: pinned SHA, command(s), exit codes, produced artifacts, reviewer verdict where required.
- **Legacy refs** – IDs used by historical plans (T-IGX-*, PT-*, T-AF2-*, T-B*, KR-*, OD-*); they identify the same work and exist for traceability only.
- **WITHDRAWN** – a task ID kept for traceability whose work is not part of ARCH-FREEZE (decision named in its block). It is neither complete nor pending, is never a dependency, and maps no FRZ row on its own.
- **Required checks** – the `required_checks` of the merge policy (`governance/merge_policy/protected_paths.yaml`).
- **Programmatic enforcement** – the publication guard (`igx_gov merge`) refuses a merge unless every required check is green on the pull-request head; it binds every publication made through the guard, not a push or merge made outside it.
- **GitHub enforcement** – a GitHub branch ruleset that requires every required check for every actor, with no bypass actor, observable through the repository settings API.
- **LIVE (enforcement)** – GitHub enforcement on `main` (decision AF-SPEC-C3): the ruleset 'Protect main', with no bypass actor, requires every required check including `boundary-gates`; the activation is observed through the repository settings API, a negative trial is blocked and a positive trial is accepted. Nothing is called LIVE before that activation and both trials. `development` has no GitHub-required checks; programmatic enforcement there is never called LIVE and is never claimed equivalent to it.
- **Checkpoint verification** – the governance test set and the full quality gate, green in a run whose tested tree equals the tree of the checkpoint SHA. Checkpoints: AFS-W2-08 (diagnostic SHA), AFS-G2-01 (G2 candidate), AFS-W4-04 (FCS), AFS-W6-01, AFS-W6-07, AFS-W6-11 (M3) and AFS-W7-02 (FREEZE run at M3). Other tasks verify the behaviour they change (V-PROD, V-GATE); test selection, resource limits and result reuse belong to the Execution Environment, not to this document.
- **Checkpoint verification contract** – executed by an agent with no Operator-mode environment variable, through the regression-gate workflow (`.github/workflows/unit-tests.yml`) only, on one checkpoint SHA `S` that is a commit of `development` (or the exact head of a branch pushed at `S`): (1) governance test set: the `Regression gate / governance-fast` job of the `push` run on `development` whose `headSha` is `S` concludes `success` and uploaded the artifact `governance-fast-<S>-<run>-<attempt>` (JUnit); (2) full quality gate: `uv run python -m scripts.governance.igx_gov ci-run --profile full --sha S --ref <development, or the branch whose remote head is S>` dispatches (or reuses) the run named `ci full @ S`, which concludes `success`; the goal wait is `ci:full@S`. Tested tree: both runs report `headSha` = `S`, so the tested tree is `git rev-parse S^{tree}`. Evidence artifact: a checkpoint verification run record naming `S`, its tree id, both run ids and URLs, both conclusions and the JUnit digest; it is never a local claim. If no `push` run of `governance-fast` exists for `S` (the workflow path filter skips a docs-only commit), `S` is not a valid checkpoint and a commit that has the run is chosen; no run at another SHA stands in for it. The heavy qualification directories of PT-V03 are not part of checkpoint verification and keep their own runs.

**G2 candidate checkpoint in two stages (AFS-G2-01, OD-AF-53)** – a G2 candidate `S` is the head of a package branch: it can have no `push` run on `development` (the merge creates another commit) and it cannot be merged before the pin (the held-path guard refuses it). For AFS-G2-01 only, the contract above is therefore executed in two stages. *Candidate stage, before the pin* (amended by OD-AF-70, next paragraph: before final qualification this stage does not require item (2) at `S`, neither here nor in the skipped-job sentence, and the pin record names no `ci full` run): while `S` is the exact remote head of the package branch and the pull-request base is an ancestor of `S` (so the tested merge tree is `git rev-parse S^{tree}`), item (2) holds at `S` and the `Regression gate / governance-fast` job of the `pull_request` run whose `headSha` is `S` concludes `success`. A skipped job is not a success. If the job is skipped because the pull request changes none of the paths that select it (`scripts/governance/`, `scripts/hooks/`, `tests/unit/governance/`), the candidate stage rests on item (2) at `S` alone; the pin record names the `pull_request` run, states the skip and its cause, and claims no result for item (1). These are candidate results (section 1.8a rule 5). They meet the checkpoint part of the AFS-G2-01 acceptance for the pin (section 1.8a rule 3); the pin record names both runs and states that item (1) is owed. *Development stage, after the merge:* item (1) holds at the `development` merge commit `M` that brings `S` into `development` (if the path filter skipped `M`, at the first later `development` commit that has the run), with no held-path difference between `S` and that commit; the run id and URL, the conclusion and the JUnit digest are added to the checkpoint verification run record once the run concludes. The AFS-G2-01 checkpoint verification is reported PASS only after the development stage (amended by OD-AF-70: and, where the candidate stage had no full run, only after the full run of final qualification). A red development stage is a BLOCKER due before FCS (section 1.8a rules 4 and 6). The pin, its review and its publication do not wait for the development stage. Every other checkpoint (AFS-W2-08, AFS-W4-04, AFS-W6-01, AFS-W6-07, AFS-W6-11, AFS-W7-02) keeps the contract above unchanged: both runs on one `development` SHA.

**Pin evidence before final qualification (OD-AF-70)** – amends the candidate stage above, the G2 row of section 1.8a rule 3 and, for a G2 pin, the acceptance of AFS-G2-01. *Final qualification* means here the concluding run-and-certification step of the roadmap, not the whole of phase 2 of section 1.8b: it starts when no implementation and no review repair of a roadmap task remains, or earlier on the Operator's request. Until it starts, the candidate stage of a G2 pin rests on: (a) the pull request's own checks at the candidate head, namely the required checks `Regression gate / ci-smoke` and `boundary-gates / boundary-gates` plus every other check the pull request runs, all green except the checks expected red at the candidate, which are exactly `held-path-freeze` and, only when the held change alters manifest content, `arch-freeze-manifest-drift` (amended by OD-AF-73: each final manifest must pin the ladder's G2, which only the pin change moves); the pin change turns them green, and the pin record records an `arch-freeze-manifest-drift` red with its cause; (b) the held-path and manifest drift checks (section 1.8a rule 3), under which manifest drift is judged: both must exit 0 at the head of the pin change; (c) the independent review. One condition of the AFS-G2-01 **Requirements** can be shown only by a heavy run and is deferred: "CI head run green except the exact expected-red set (ACT-N11 red until RB-2)", together with its expected-red probe, the equality of that set to the union of the node sets of the register rows of class EXPECTED-RED-UNTIL and the failure on any other red node; item (2) of the checkpoint verification contract (`ci full @ S`) is deferred with it. Every other condition of those Requirements is shown at the pin by the pull request's checks, static checks, existing run records or review and must be true: the SCOPE predecessors (AFS-W2-12; PT-V04, PT-B01 and PT-B02 by their AFS-W2-08 run records, no new run being made for a pin), the pre-G2 phase check 12/12, every W3 task landed, every W3G deliverable merged, closed-world `strict-certify` exit 0, PT-G01 gates green, the S1.6 dispositions recorded and the absorbed scope landed or dispositioned. The pin record records the deferred condition and the full run as "NOT VERIFIED — deferred to final qualification (OD-AF-70)". Such a pin is a provisional implementation-phase pin, made while implementation or review repair of roadmap tasks continues (it does not lift section 1.8b phase 1 item 3): AFS-G2-01 is not accepted and no PASS is claimed until the single full run at final qualification shows the deferred condition at the then-current G2. A heavy run (`ci full`, PT-*, L3) is started only on the Operator's request or at final qualification. At final qualification exactly one full run is executed, at the then-current G2, or at the FCS or M3 candidate where this specification requires that SHA, and every criterion that names a full run is judged on it; a red result there returns the work to repair under the existing rules. No criterion, no N1–N13 condition, no decision reserved by section 1.8a rule 3 and no guard changes; the checkpoint verification contract, its tested-tree rule included, stays as written.

### 1.8a Closure contract (OD-AF-51)

These rules add to sections 1.6–1.8 and lower no criterion: every FRZ requirement, N1–N13, the independent audit and the FRZ evidence at the final M3 (Q5) stay as written.

**1. Pre-freeze stabilization.** Before the final G2 the readiness record of AFS-G2-01 carries one closed list of all known blockers of mandatory criteria, with the change-impact analysis of each, the EDER and known-red state, the environment evidence and the missing audits. Every listed blocker that can be repaired or produced before G2 is repaired and verified on the integrated candidate (one tree holding all the repairs); an item that only a later rung can produce is named with that rung. Audits and evidence may be prepared in parallel; preparation is not the formal verdict, which is given on the SHA the task requires. After the list is closed only a BLOCKER (rule 4) is added. A failed or unfinished execution stage is never a PASS. The list does not widen the scope of tests or architecture. Order (section 1.8b): the repairs are made in phase 1; their verification on the integrated candidate and the preparation of audits and evidence start in phase 2.

**2. Selective requalification (Q4, Q5, Q6, I-1, I-2).** Evidence produced at an earlier SHA is not valid for a new SHA without a shown link. For every changed file the record names the affected requirements, dependencies, tests, environment, manifests and gates, and the affected work is repeated. For an unaffected item the historical evidence is kept, and a party that did not produce it confirms that it carries over, from the identity of its inputs and artifacts and the impact analysis. A missing or uncertain mapping means re-verification (fail closed). Repetition is limited to the affected work and to the checkpoints that section 1.8 and the task blocks require at the new SHA. A real held-path change keeps the lawful re-pin and the RB-2, R, FCS and M3 dependencies. A test or gate change returns to W6/W7 with the exact requalification scope named. No allowlist or protected-path exception is widened for convenience. Order (section 1.8b): the mapping of each changed file is recorded with the change in phase 1; the repetition of the affected work and the confirmation of carried-over evidence are phase 2 work.

**3. Autonomy and ratification.** Once OD-AF-51 is in force, the delegate it names may pin G2, FCS and M3 and may take routine methodological decisions (choices that this specification and recorded decisions already determine: task order and parallel execution, the choice of a valid checkpoint SHA, the requalification scope under rule 2, the classification of a finding as BLOCKER or FOLLOW-UP under rule 4). The delegate is the campaign orchestrator session or a session it commissions for this purpose; it did not implement the work being pinned and is neither its auditor nor its certifier (Q2). Silence, or a general order to work autonomously, is not a ratification. The delegate signs no Operator decision and records each of its pins as "pinned by the delegate under OD-AF-51", never as ratified by the Operator. A pin needs all of the following at the pinned SHA, and is void if a held path changes before it takes effect:

| Pin | Conditions |
|---|---|
| G2 | Rule 1 list closed with no open blocker due before G2; AFS-G2-01 acceptance true (its checkpoint part: the candidate stage of section 1.8), except that a pin before final qualification requires instead the non-deferred AFS-G2-01 conditions true and the deferred one recorded as NOT VERIFIED (section 1.8, OD-AF-70); a held change since the previous G2 repairs a BLOCKER; the pin change sets `g2_sha` with one appended history entry in `held_path_freeze.v1.json` (naming the delegate's pin record), sets the same SHA in the G2 row of the SHA ladder and regenerates the final manifests (`check_arch_freeze_manifest_drift.py generate`) with their `FINAL_INDEX.json` pins |
| FCS | AFS-W4-04 requirements, including the section 1.8 checkpoint at the FCS SHA |
| M3 | AFS-W6-11 acceptance, including the independent B6 PASS, and the section 1.8 checkpoint at the M3 SHA |

For every pin also: `verify_held_path_freeze.py` and `check_arch_freeze_manifest_drift.py check` exit 0 at the head of the pin change; the required checks of its pull request are green and the publication guard refuses nothing; the pinned SHA is an ancestor of `development` once the change is merged (I-4); the record holds the SHA, commands, exit codes, run ids, and the delegate, implementer and auditor or certifier identities.

Reserved to the Operator and not delegated: criteria and requirement changes; waivers and tolerance of a red test (including a known-red change to OUT and any expected-red entry); acceptance of a RESIDUAL, accepted limitation or deferral; held-path exception records and held changes that repair no BLOCKER; OD-AF-12 (RB-2 activation); ENTRY; FRZ-FRZ, DS-ADM and OD-ARCH-FREEZE-01; OD-AF-15, OD-AF-16b and the EDER-D-0170/0172/0173 decisions (AFS-W8-05); CLOSED; every other Operator-reserved decision of the decision register (section M-002) and of the repository rules, including GitHub settings and Operator-tier paths. OD-AF-51 does not change who records an FRZ promotion or a qualification status (I-9).

**4. Classification of findings.** Every new finding names the mandatory condition, the violation and the evidence. **BLOCKER**: a mandatory criterion is not met; it is repaired. **RESIDUAL**: only an admissible, documented limitation consistent with the scope and accepted by the proper decision; it is not FIXED. **FOLLOW-UP**: an improvement outside the criteria; backlog, not work of this campaign. A security defect or a required test is never downgraded for speed. The rule of `ARCH_FREEZE_DEFERRED_FINDINGS.md` stands: RESIDUAL and FOLLOW-UP findings are recorded there, rows that affect N1–N13 are resolved before CLOSED and the rest go to the Operator. This classification does not relax a task acceptance (AFS-W4-01: any finding returns to W3 and a new G2).

**5. Candidate and checkpoint.** Pull-request checks test the candidate. A requirement that `HEAD` equals `origin/development`, and the `push` run of `governance-fast` with its JUnit artifact, are executed on the real `development` SHA. Required checks, prepush, review and publication and branch protection are not bypassed. Where a check cannot hold at the pull-request stage, the record names its proper execution context, keeps the positive and the negative result of that same safeguard, and reports no PASS before the positive run. Full CI and certification runs stay mandatory where section 1.8 and the task criterion define them (amended by OD-AF-70 as to their time: section 1.8, pin evidence before final qualification).

**6. Breaking loops.** Every red result records a cause key: test or gate, SHA, failure signature, environment. The same attempt is not re-run blindly. When the same cause repeats, only that path is held and its source is investigated. Preconditions (temporary directory, dependencies, worktree, versions, variables) are verified before a heavy run. Heavy CI is not repeated for a text-only correction of a pull request unless a mandatory contract or check requires it. Parallel work is never unlocked by skipping a dependency.

### 1.8b Execution phases (OD-AF-59)

Operator decision of 2026-12-25 (decision register, OD-AF-59). It changes the order in which the work of this specification is implemented and verified, and nothing else: every FRZ requirement, N1–N13, Q1–Q6, I-1..I-9, the independent audits, the checkpoint verifications, the decisions reserved to the Operator (section 1.8a rule 3) and the final quality and security criteria stay as written. Where section 1.6, 1.8, 1.8a, 1.9, 1.10 or 1.11 or a task block of Part II places a run, an audit, a verdict or a pin earlier, this section governs the order.

**Phase 1 – IMPLEMENTATION ONLY.**

1. Every remaining product, architecture and technical requirement and every known mandatory defect (a BLOCKER of section 1.8a rule 4 that a change can repair) is implemented.
2. The tests each change requires (Q3, C-PROD, V-PROD, V-GATE) are written and committed with the change. They are not run.
3. Not started in phase 1: a test run; a CI run or dispatch; an audit or a preparation read of a candidate; a certification or an RB-2 round; a pin of G2, FCS or M3.
4. Evidence that exists is kept, append-only (Q1), with the SHA it was produced at. Whether it holds for a later SHA is decided in phase 2 (section 1.8a rule 2).
5. An implemented and unverified task, repair or row is recorded as IMPLEMENTED — PENDING VERIFICATION (section 1.8), never as PASS, complete or accepted.
6. Dependencies are of two kinds (section 1.11). An implementation dependency orders the changes. A qualification dependency (a run, an audit, a verdict, a pin, a checkpoint) blocks only the acceptance of the dependent task; it never blocks the preparation of the next implementation.
7. Where a publication mechanism (the push hook and prepush, required checks, review and publication, branch protection) requires a run, the change stays on its working branch, as local commits where the push itself requires the run. No safeguard, the commit hook included, is bypassed, weakened or reshaped to publish earlier.
8. Phase 1 ends when the readiness record of AFS-G2-01 (section 1.8a rule 1) lists every implemented item with its branch, head SHA and state, and every open item that only a decision reserved to the Operator can close. When no implementation remains the record says so; no task is created to fill the phase.

**Phase 2 – FINAL QUALIFICATION.**

1. Phase 2 starts only after the record that ends phase 1. It holds all testing, qualification, audits, certification, the pins of the SHA ladder (section 1.7), ENTRY and CLOSED, under sections 1.6–1.8a and Part II as written (amended by OD-AF-70: the evidence of a G2 pin made before final qualification and the single full run are set by section 1.8).
2. Its candidate is one integrated tree that holds every change of phase 1. Each task is verified by its own Acceptance and Evidence, and each auditor gives one verdict, at the SHA the task requires.
3. A defect found in phase 2 is handled under section 1.8a rules 2, 4 and 6: the affected path is repaired and the affected work is verified again.

### 1.9 Contract classes (referenced from task blocks)

| Class | Binding contract |
|---|---|
| C-PROD | Product change: red-first (Q3); tier boundaries (I-6); no new vendor (I-7); unit/integration tests for the changed behaviour; gate checks green; lands before G2; FRZ row status changes only by evidence, never by text. Order of the runs: section 1.8b. |
| C-GATE | Gate or guard: executable, deterministic, fail-closed; has a negative test proving it blocks the violation it guards; wired into CI; produces machine-readable output. |
| C-DOC | Documentation: architecture/plan doc pairs kept consistent; no product-behaviour claims without evidence; after G2 only docs paths change. |
| C-AUD | Independent audit: Q2 independence; verdict per row or section; bound to an exact SHA; findings carry severity; verdict recorded in the audit register. |
| C-DEC | Decision record: recorded by the deciding authority in the decision register with options, chosen option, consequence and binding SHA where applicable. |
| C-RUN | Qualification run: executed at the stated pinned SHA from a clean checkout; full command lines, exit codes and artifact digests recorded; known-red classified (I-8). |

### 1.10 Verification classes

| Class | Required verification and evidence |
|---|---|
| V-PROD | Red test before fix, green after; affected test packages pass; quality gates (lint, typing, import boundaries) pass; FRZ rows touched updated with evidence links. The runs are phase 2 work (section 1.8b); until they exist the task is IMPLEMENTED — PENDING VERIFICATION. |
| V-GATE | Positive run (exit 0 on clean tree) and negative run (non-zero on seeded violation); CI job present; output artifact stored. |
| V-DOC | Link check and doc-pair consistency check pass; register entries updated. |
| V-AUD | Signed audit report with SHA, scope, per-item verdict, independence statement. |
| V-DEC | Decision-register row present with the fields of C-DEC. |
| V-RUN | Run record (SHA, commands, exit codes, digests) stored under the run's evidence path; reproducible. |

### 1.11 Task template (SDD block)

Every task in Part II uses these fields:

| Field | Meaning |
|---|---|
| **ID / Name** | `AFS-<stage>-<nn>` and name; `Legacy refs` lists historical IDs |
| **Goal** | outcome the task produces |
| **Scope** | what is included; anything not listed is out of the task |
| **Requirements** | functional or qualification requirements to satisfy |
| **Contracts** | contract classes (1.9) and invariants (1.6) plus task-specific constraints |
| **Depends** | tasks that must be complete before this one starts (hard dependencies only). A dependency on another task's change is an implementation dependency; a dependency on its run, audit, verdict, pin or checkpoint is a qualification dependency, which blocks this task's acceptance and not the preparation of its implementation (section 1.8b) |
| **Results** | artifacts and state changes produced |
| **Acceptance** | verifiable criteria; all must hold |
| **Evidence** | verification class (1.10) plus task-specific evidence |
| **Sources** | FRZ rows, decisions and source documents |

Stage blocks additionally define **entry** and **exit** criteria. A stage is complete only when every task in it is complete and the exit criteria hold.

---
## Part II – Stages and tasks

### 2.0 Stage overview and critical path

| Stage | Name | Entry | Exit (summary) |
|---|---|---|---|
| W2 | Residual baseline work (W0–W2 residuals) | spec baseline | all W2 tasks accepted; docs residuals closed before LOCK; EDER ready for M3 |
| W3 | Product remediation | spec baseline (parallel with W2) | every product remediation landed with red-first evidence; pre-G2 OP-B rows 12/12 |
| W3G | Pre-G2 repository deliverables | spec baseline | all 8 active deliverables merged, gated and negatively tested; held-path guard active |
| G2 | Product freeze | W2 (G2-relevant tasks), W3, W3G | G2 recorded at one candidate SHA meeting all readiness conditions |
| W4 | Freeze confirmation | G2 | PT-Q02 PASS; RB-2 done; R and FCS recorded |
| W4E | Enforcement activation | W4 (PT-Q03, FCS) | publication enforcement of the required checks proven; PT-AUD-ENFA PASS |
| W5 | Pre-pin preparation | FCS | docs, policy, manifests, ECAP, VBN, ENT pre-freeze baseline, pre-pin decisions done; `git diff G2..pre-pin` empty on product/scripts/.github |
| W6 | Certification run and M3 | W4E, W5 | M3 recorded; independent B6 PASS; known-red only ENV/OUT |
| W7 | Independent re-acceptance and promotion | M3 | FRZ OPEN = 0 except W8 set; ENTRY recorded |
| W8 | Admission and closure | ENTRY | N1–N13 hold; ARCH-FREEZE CLOSED |

Critical path:
`AFS-W3-01 -> W3 -> AFS-G2-02 -> AFS-W4-01 -> AFS-W4-02 -> AFS-W4-03 -> AFS-W4-04 -> AFS-W4E-01 -> AFS-W4E-03 -> AFS-W4E-04 -> W6 -> AFS-W6-11 (M3) -> AFS-W7-02 -> AFS-W7-03 -> AFS-W7-21 -> AFS-W7-22 -> W8 -> AFS-W8-06 -> AFS-W8-08`.

Task accounting: 111 task IDs; 109 active tasks; 2 WITHDRAWN (AFS-W3G-03, AFS-W4E-02, decision AF-SPEC-C1). Per stage (active / IDs): W2 12/12, W3 24/24, W3G 8/9, G2 2/2, W4 4/4, W4E 3/4, W5 12/12, W6 13/13, W7 23/23, W8 8/8.

Parallelism: only the **Depends** fields and the stage entry criteria order tasks. Tasks without a dependency path between them may run in parallel; in particular W2, W3 and W3G run in parallel; W3 tasks after AFS-W3-02; W5 in parallel with W4E after FCS (except AFS-W5-11 after AFS-W4E-03); AFS-W7-05..AFS-W7-20 in parallel after AFS-W7-04. Section 1.8b orders the two phases: in phase 1 only implementation dependencies order the work; a task counts as complete only by its acceptance in phase 2.

---

### Stage W2 – Residual baseline work

**Entry:** spec baseline. **Exit:** all W2 tasks accepted; AFS-W2-02 and AFS-W2-03 residuals closed before AFS-W7-01 (LOCK); EDER ready before AFS-W6-11 (M3 pin); AFS-W2-10 and AFS-W2-11 complete before AFS-W4E-04.

#### AFS-W2-01 Node ledger disposition and SSOT reconciliation
- **Legacy refs:** SSOT-RECONCILE-B, FRZ-MATRIX, RM499-ENTRY, NODE_LEDGER, COVERAGE_MATRIX.
- **Goal:** every historical node and every FRZ row has exactly one disposition and one owning AFS task.
- **Scope:** 218 historical node IDs; 68 remediation rows of `rw_plan.v1.json`; FRZ acceptance matrix; RM@499 entry record.
- **Requirements:** each node is mapped to an AFS task, VOID (X-4) or OPTIONAL (X-5); 0 unmapped; the FRZ matrix and the trace agree on 225 rows / 26 families; RM@499 entry state is recorded.
- **Contracts:** C-DOC; Q1.
- **Depends:** none.
- **Results:** updated node ledger with AFS column; reconciled FRZ matrix; RM499 entry record.
- **Acceptance:** 218/218 mapped, 0 unmapped; matrix↔trace diff empty on IDs, families and counters; every AFS ID referenced exists in this document.
- **Evidence:** V-DOC; reconciliation script output (counts, diff).
- **Sources:** Appendix A; ARCH_FREEZE_ROADMAP registers.

#### AFS-W2-02 Documentation residual batches
- **Legacy refs:** PT-D01, PT-D03, PT-D04, PT-D05, PT-D06, PT-D07, PT-D08, PT-D12, PT-E00, PT-E01, PT-E03, T-B3-DOC.
- **Goal:** architecture and capability documentation match the product at G2 and the seam canon.
- **Scope:** docs batches D01, D03–D08 (D08 = DB-H product-path docs), D12 (seam canon documents); IIAC documentation E00, E01, E03.
- **Requirements:** each batch closes its listed hunks/statements; no statement contradicts code; FRZ-DOC rows evidence linked; D03 and D04 complete before AFS-W5-03.
- **Contracts:** C-DOC; docs-only changes after G2 (I-3).
- **Depends:** none (D08 before AFS-W4-01).
- **Results:** updated docs; batch closure records.
- **Acceptance:** every batch record shows closed hunks; link and doc-pair checks pass; FRZ-DOC rows reference the batch evidence.
- **Evidence:** V-DOC.
- **Sources:** FRZ-DOC family; MEP-AF2 D (DOC).

#### AFS-W2-03 Engineering debt register (EDER) freeze preparation
- **Legacy refs:** PT-D02, PT-R01, PT-R02, PT-R03, T-B2-DEBT.
- **Goal:** EDER is complete and freezable: PARTIAL = 0, DEFERRED disposed, every N/A evidenced.
- **Scope:** all EDER rows; debt register reconciliation; residual qualification records R01–R03.
- **Requirements:** each row has disposition (FIXED, ACCEPTED-RESIDUAL with qualification, N/A WITH EVIDENCE); DP-37/DP-51 respected; DEBT-02/03/04 implementation tasks referenced (AFS-W3-14, AFS-W3-15).
- **Contracts:** C-DOC; C-DEC for residual acceptance.
- **Depends:** AFS-W3-14, AFS-W3-15 for rows they close.
- **Results:** EDER freeze candidate; residual qualification records.
- **Acceptance:** DEFERRED = 0; N/A rows all evidenced; every row has a disposition; PARTIAL = 0 except rows whose only closing evidence is produced by a named task that depends on AFS-W6-11 (AFS-W6-11, AFS-W6-13, AFS-W7-04, AFS-W7-17), each such row carrying an authored closure condition bound to that task's evidence; ready before AFS-W6-11. Final PARTIAL = 0 for those rows is verified at AFS-W7-10 (N7 unchanged).
- **Evidence:** V-DOC; EDER counters output.
- **Sources:** FRZ-DEBT family; N7.

#### AFS-W2-04 Closed-world, boundary closure and typing measurement
- **Legacy refs:** T-AF2-CLOSED-WORLD, BND-CLOSURE, T-AF2-TYP-MEASURE, T-B2-BND03-RECONCILE.
- **Goal:** no closed-world gap in architecture scope is without an assigned owner task; boundary evidence is reconciled; typing coverage is measured on frozen contract surfaces.
- **Scope:** closed-world gap register; HIST-F-BND-03B reconciliation (DP-21); typing measurement baseline for TYP-02/04/05 ratchet (OD-AF-11).
- **Requirements:** every closed-world gap closed or assigned to the proper task of this specification, regardless of stage; BND-03 evidence reconciled; typing measurement emitted as machine-readable baseline consumed by the ratchet gate.
- **Contracts:** C-GATE for the strict-certify closed-world check; C-DOC.
- **Depends:** none (final strict-certify run in AFS-G2-01).
- **Results:** closed-world register (0 gaps without an assigned owner task); BND-03 reconciliation record; typing baseline JSON.
- **Acceptance:** closed-world `strict-certify` exits 0 at the candidate SHA; typing baseline present and referenced by AFS-W3-16/17.
- **Evidence:** V-GATE; V-DOC.
- **Sources:** FRZ-BND, FRZ-TYP families; DP-21, DP-36, OD-AF-11.

#### AFS-W2-05 Known-red classification and red classes
- **Legacy refs:** T-AF2-RED-CLASSES, KR-01..KR-28.
- **Goal:** every known red is classified and only ENV/OUT classes may survive to M3.
- **Scope:** known-red register KR-01..KR-28; red-class definitions; classification gate; CMP order-dependent reds (G-24).
- **Requirements:** each KR entry has class (FIXED, PROVEN-ENV, NARROWED→FIX task, OUT, or EXPECTED-RED-UNTIL); unclassified = 0; every non-ENV/OUT red has a W3 fixing task (AFS-W3-22), except a row of class EXPECTED-RED-UNTIL. EXPECTED-RED-UNTIL is reserved for a red that is red by definition until a named later task lands: the row names that task (`until_task`, a task outside W3), enumerates its exact failing nodes, and is owned by that task, not by AFS-W3-22. The class tolerates the red only until `until_task`; it never survives that task and never reaches M3.
- **Contracts:** C-GATE (classification gate fails on unclassified red); I-8.
- **Depends:** none.
- **Results:** classified register; red-class gate.
- **Acceptance:** register validates; unclassified = 0; every red without ENV/OUT class maps to AFS-W3-22, except a row of class EXPECTED-RED-UNTIL, which maps to its `until_task` and carries its exact node set (nodes_enumerated = true).
- **Evidence:** V-GATE; register diff.
- **Sources:** FRZ-CMP, FRZ-REG families.

#### AFS-W2-06 IIAC corpus and validator hardening
- **Legacy refs:** PT-E04, PT-E05, VALIDATOR-INDEP-REVIEW, T-B5-EVOL-FRZ, T-B6-FRZ-AUD (pre-lock validator part).
- **Goal:** IIAC artifact verifiers and validators are strict, schema-v2, provenance-checked and independently reviewed.
- **Scope:** IIAC corpus/artifact verifiers (E04); validator hardening: schema v2, strict default, delegate resolver, provenance (E05); independent validator review, PT-E04 included.
- **Requirements:** validators exit 0 on the real corpus and non-zero on seeded violations, with one named exception: `verify_iiac_delegation_refs` over `governance/tickets/T-IGX-*.md` may exit non-zero only for the 28 historical findings, one per ticket, listed by name in [`AFS_W2_06_HISTORICAL_DELEGATION_RESIDUE.md`](../qualification/AFS_W2_06_HISTORICAL_DELEGATION_RESIDUE.md). Those findings are historical residue and are not valid delegation evidence; the verifier keeps reporting them and its real result is recorded; the run has no finding outside the 28; historical tickets are not edited, no validator is weakened, and validation of active artefacts stays fully strict. `_CLOSURE` lint clean; review verdict PASS. The independent validator review belongs to this task; AUD-ENF-2 is not a condition of this task and stays with AFS-W4-01.
- **Contracts:** C-GATE; C-AUD for the review; IIAC paths are protected (changes only by the deciding authority's path).
- **Depends:** none; complete before AFS-W4-01.
- **Results:** hardened validators; review report.
- **Acceptance:** validators exit 0 at candidate SHA, except the delegation verifier, which reports exactly the named historical residue and nothing else; negative tests fail as designed; independent review PASS.
- **Evidence:** V-GATE; V-AUD.
- **Sources:** FRZ-EVOL, FRZ-AUD families; N9.

#### AFS-W2-07 Expected-red trial (PT-E02)
- **Legacy refs:** PT-E02.
- **Goal:** proof that gates report red when they must (no false green).
- **Scope:** controlled trial seeding defects against each required gate.
- **Requirements:** every required gate turns red on its seeded defect; trial is reproducible.
- **Contracts:** C-RUN; C-GATE.
- **Depends:** AFS-W3G-09.
- **Results:** trial record.
- **Acceptance:** 100% of required gates red on seeded defect, green on clean tree.
- **Evidence:** V-RUN.
- **Sources:** FRZ-REG family (false-green guard).

#### AFS-W2-08 Diagnostic runs
- **Legacy refs:** PT-V02, PT-V03, PT-V04, PT-V05, PT-V06, PT-B01, PT-B02.
- **Goal:** diagnostic baseline of the full verification set before G2.
- **Scope:** diagnostic verification runs V02–V05; baseline runs B01/B02. PT-V03 comprises the complete, explicitly named qualification sets `tests/qualification/harness_01` and `tests/qualification/ebh_5`, each run as a whole directory; the unnamed "etc." of the legacy wording adds no run. PT-V06 (ticket-approval validator replay) is withdrawn because PR #1345 retired its subject; it is not run and does not count as PASS evidence. Every other run stays required.
- **Requirements:** each run recorded with SHA and exit codes; every failure classified (AFS-W2-05) or assigned to a W3 task; checkpoint verification (section 1.8, checkpoint verification contract) at the diagnostic SHA.
- **Contracts:** C-RUN.
- **Depends:** none.
- **Results:** run records; checkpoint verification run record.
- **Acceptance:** all runs recorded; 0 unassigned failures; checkpoint verification green at the diagnostic SHA; PT-V04, PT-B01, PT-B02 complete before AFS-G2-01.
- **Evidence:** V-RUN.
- **Sources:** QUALIFICATION_SPEC §5.4.

#### AFS-W2-09 Tenant campaign B (NT-01..NT-16)
- **Legacy refs:** PT-T01.
- **Goal:** tenant isolation behaviour proven by campaign B and a tenant-propagation gate emitter.
- **Scope:** scenarios NT-01..NT-16; tenant-propagation gate emitter.
- **Requirements:** all 16 scenarios PASS on the remediated product; emitter output consumed by AFS-W7-06.
- **Contracts:** C-RUN; C-GATE for the emitter.
- **Depends:** AFS-W3-18, AFS-W3-19.
- **Results:** campaign record; emitter.
- **Acceptance:** NT-01..NT-16 PASS; emitter negative test fails on missing propagation.
- **Evidence:** V-RUN; V-GATE.
- **Sources:** FRZ-TEN family (TEN-02, TEN-07); DP-59.

#### AFS-W2-10 Human-only required settings (S01–S03)
- **Legacy refs:** PT-S01, PT-S02, PT-S03 (optional PT-S07, X-5).
- **Goal:** repository settings required before G2 are in place.
- **Scope:** settings S01–S03 as corrected by AF-SPEC-C3; a settings change is performed by the repository owner. The historical enforcement-trial ruleset and the staged GitHub-required checks on `development` are not performed, and none is added. The settings required before G2 are: ruleset 'Protect development' active with no bypass actor, deletion and non-fast-forward rules and no required status check; ruleset 'Protect main' active with no bypass actor, deletion, non-fast-forward and pull-request rules; 'Protect main' requiring `ci-smoke`, `governance-fast` and `governance-policy-pin`. Adding `boundary-gates` to 'Protect main' belongs to AFS-W4E-03.
- **Requirements:** each setting present and observable through the repository settings API.
- **Contracts:** C-DEC (settings are reserved to the repository owner).
- **Depends:** none; before AFS-G2-01.
- **Results:** settings snapshots.
- **Acceptance:** snapshot shows each setting active.
- **Evidence:** settings snapshot with timestamp.
- **Sources:** FRZ-AUD family; AUD-10; N10; AF-SPEC-C3.

#### AFS-W2-11 Enforcement probes ENF1 and ENF12
- **Legacy refs:** PT-AUD-ENF1, PT-AUD-ENF12.
- **Goal:** enforcement of required checks proven on probe changes.
- **Scope:** probes ENF1 and ENF12.
- **Requirements:** probe changes that violate a required check are blocked; each probe record names the enforcing layer (programmatic or GitHub enforcement, section 1.8).
- **Contracts:** C-RUN; C-AUD.
- **Depends:** AFS-W2-10.
- **Results:** probe records.
- **Acceptance:** both probes PASS (violation blocked); ENF12 PASS before AFS-W4E-01.
- **Evidence:** V-RUN.
- **Sources:** FRZ-AUD family; N10.

#### AFS-W2-12 Scope predecessors and remediation-plan audit
- **Legacy refs:** SCOPE predecessors M1, DS-1..DS-4, DS-EXC, REV-MASTER, T-AF2-RW-PLAN, RW-PLAN-AUDIT.
- **Goal:** the scope basis of G2 is decided and the remediation plan is independently audited.
- **Scope:** scope decisions DS-1..DS-4, DS-EXC; master review; RW plan audit.
- **Requirements:** each decision recorded; RW plan audit verdict PASS with every row mapped.
- **Contracts:** C-DEC; C-AUD.
- **Depends:** none; before AFS-G2-01.
- **Results:** decision rows; audit report.
- **Acceptance:** all listed decisions present; audit PASS.
- **Evidence:** V-DEC; V-AUD.
- **Sources:** QUALIFICATION_SPEC §5.4.

---
### Stage W3 – Product remediation

**Entry:** spec baseline. AFS-W3-01 precedes AFS-W3-02, which precedes every other W3 task.
**Stage-wide contracts:** C-PROD; Q3 red-first: the RED test fails for the real reason at the prefix commit and is GREEN after the change; the task's regression scope stays green; where the criterion is a prohibition a negative test exists. **Stage-wide evidence:** V-PROD.
**Exit:** every W3 task accepted; the 12 OP-B rows settle to RED_AT_PREFIX with complete red-first evidence and the pre-G2 phase check passes 12/12 (AFS-W3-24); no unclassified red; every known red without ENV/OUT class fixed, except the rows of class EXPECTED-RED-UNTIL, whose exact node set is the expected-red set of AFS-G2-01 and is owned by its `until_task`.

Landing order (hard dependencies): 043-B → 043-C → {043-N, 043-F, 051-C}; 043-I → 043-M; 043-C → 043-M; 051-N → 051-F → 051-G → 078-C; 051-A after {043-A, 043-B, 043-C, 043-J, 043-N, 051-C, 051-N, 078-C}; 078-D after 051-A; 078-E after 051-F.

#### AFS-W3-01 Boundary inversion (PT-WA)
- **Legacy refs:** PT-WA, T-IGX-043-G, T-B2-BND03-RECONCILE (product part).
- **Goal:** tier boundaries hold in code: no upward imports, inversion seams in place.
- **Scope:** BND inversion (DP-13), agents placement (DP-14), HIST-F-BND-03B (DP-21), AST boundary gates (DP-22), layer manifest input.
- **Requirements:** FRZ-BND-04 remediation; zero violations reported by the five tier-boundary scripts.
- **Contracts:** stage-wide; I-6.
- **Depends:** none (first W3 task).
- **Results:** boundary-clean product tree; layer manifest data.
- **Acceptance:** boundary scripts exit 0; seeded upward import fails; RED/GREEN evidence for BND-04.
- **Evidence:** stage-wide; boundary script output.
- **Sources:** FRZ-BND-01..06; DP-13, DP-14, DP-21, DP-22.

#### AFS-W3-02 Ownership and composition roots (PT-WB)
- **Legacy refs:** PT-WB, T-IGX-043-H.
- **Goal:** every runtime component has one owner resolved through composition roots.
- **Scope:** ownership manifest data, resolver owner (DP-16), composition roots (DP-18), DUP-X replay inputs.
- **Requirements:** FRZ-BND-05, FRZ-OWN-03, FRZ-OWN-05, FRZ-PRD-05 remediation.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-01.
- **Results:** owner-resolved composition; ownership manifest data.
- **Acceptance:** RED/GREEN per row; ownership check exits 0; duplicate-owner seed fails.
- **Evidence:** stage-wide.
- **Sources:** FRZ-OWN family; DP-16, DP-18.

#### AFS-W3-03 Execution routing and Nexus construction (FC-1)
- **Legacy refs:** PT-FC1, T-IGX-043-A incl. amendment.
- **Goal:** production execution routing and Nexus construction go through the real composition; `installed_digest_resolver` is wired into `PluginProvenanceAdmission`.
- **Scope:** findings A4-044, A4-009, A4-037; amendment for PLG-05 incl. the 6 STRICT-with-discovery tests.
- **Requirements:** FRZ-EXE-02, FRZ-PLG-05 remediation; OP-B row PLG-05.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-02; AFS-W3-13 (051-B part).
- **Results:** composed routing path; provenance admission wiring.
- **Acceptance:** RED fails for the real reason, GREEN on the composition path; 6 STRICT tests green.
- **Evidence:** stage-wide; OP-B row evidence.
- **Sources:** FRZ-EXE-02, FRZ-PLG-05, FRZ-PRD-01 (architecture part).

#### AFS-W3-04 Production wiring: capacity, queue, memory, observability, sandbox (FC-2)
- **Legacy refs:** PT-FC2, T-IGX-043-B.
- **Goal:** production wiring of capacity, queue, memory, observability and sandbox is complete and fail-closed.
- **Scope:** A4-030, A4-032a, A4-032b, A4-035, A4-036; WP2-OBS-01..04; timeouts, stream-open errors, drain, retry cap, saturation.
- **Requirements:** FRZ-PRD-03 (architecture part), FRZ-REL-07, FRZ-REL-09, FRZ-REL-10 remediation.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-02.
- **Results:** wired production profile.
- **Acceptance:** RED/GREEN per finding; saturation and drain negative tests pass.
- **Evidence:** stage-wide.
- **Sources:** FRZ-REL, FRZ-PRD, FRZ-OBS families.

#### AFS-W3-05 Vendor/provider selector fail-closed (FC-3)
- **Legacy refs:** PT-FC3, T-IGX-043-C closure.
- **Goal:** vendor and provider selection fails closed; FC-3 wiring posture and environment wiring landed.
- **Scope:** FC-3 selector; environment wiring; CONFIG-X gate input.
- **Requirements:** FRZ-CFG-02, FRZ-CFG-06, FRZ-SEC-04 (architecture part) remediation.
- **Contracts:** stage-wide; independent review of the wiring.
- **Depends:** AFS-W3-04.
- **Results:** fail-closed selector.
- **Acceptance:** RED/GREEN on wiring tests; unknown vendor slug raises; independent review PASS.
- **Evidence:** stage-wide; review record.
- **Sources:** FRZ-CFG, FRZ-SEC families.

#### AFS-W3-06 CONFIG-X vendor slug default scan
- **Legacy refs:** T-IGX-043-F.
- **Goal:** silent vendor/backend slug defaults are visible for FRZ-CFG-02/06/08.
- **Scope:** CONFIG-X semantic production scan scoped to the eight FC-3 paths, with a recorded finding per hit outside them; LAB exemption syntactic (`lab_opt_in` argument only). Tests only, outside the EBH-7 identity allowlist.
- **Requirements:** FRZ-CFG-08 remediation.
- **Contracts:** C-GATE; gate-meaning change is a reserved decision (C-DEC).
- **Depends:** AFS-W3-05.
- **Results:** extended scan; expected-residual list.
- **Acceptance:** the 12 negative tests in `tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py` red at baseline and green after; whole `config_x` directory green; expected-residual list explicit.
- **Evidence:** V-GATE; decision row.
- **Sources:** FRZ-CFG-02, FRZ-CFG-06, FRZ-CFG-08.

#### AFS-W3-07 Harness/runtime boundary completion and tenant fail-closed (PT-WF)
- **Legacy refs:** PT-WF, T-IGX-043-J.
- **Goal:** harness/runtime boundary part 2 complete; tenant G-09 fails closed; owner repairs landed.
- **Scope:** BND-06, OWN-02, PLG-01, PLG-02 (evidence for X-3), PLG-06, PLG-07, PRD-08 (architecture part), TEN-01.
- **Requirements:** remediation of the listed rows; OP-B row BND-06.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-08 (043-N).
- **Results:** boundary-complete harness; fail-closed tenant path.
- **Acceptance:** RED/GREEN per row; OP-B evidence complete for BND-06.
- **Evidence:** stage-wide.
- **Sources:** FRZ-BND-06, FRZ-OWN-02, FRZ-PLG family, FRZ-TEN-01.

#### AFS-W3-08 Runtime/tool wiring and wave diff (043-N, 043-M)
- **Legacy refs:** T-IGX-043-N, T-IGX-043-M.
- **Goal:** runtime/tool wiring and the wave diff landed.
- **Scope:** 043-N wiring; 043-M wave diff.
- **Requirements:** no open finding in the two tickets' scope.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-05 (043-C); AFS-W3-21 (043-I) for 043-M.
- **Results:** landed wiring.
- **Acceptance:** regression scope green.
- **Evidence:** stage-wide.
- **Sources:** MEP-AF2 section C.

#### AFS-W3-09 Skill-pin and KV durability (FC-4)
- **Legacy refs:** PT-FC4.
- **Goal:** skill pins and KV state survive restart (A4-002).
- **Scope:** skill-pin durability; KV durability.
- **Requirements:** durability of pinned skills and KV entries across process restart.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-02.
- **Results:** durable stores.
- **Acceptance:** restart tests RED before, GREEN after.
- **Evidence:** stage-wide.
- **Sources:** FRZ-STA, FRZ-REC families.

#### AFS-W3-10 Runtime contracts (RW-RUNTIME)
- **Legacy refs:** T-AF2-RW-RUNTIME, T-IGX-051-D, A4-018.
- **Goal:** runtime contracts and projections are explicit and typed.
- **Scope:** contract manifest data, projections (DP-17), typed provider errors.
- **Requirements:** FRZ-CTR-01, FRZ-CTR-02, FRZ-CTR-06 remediation; REL rows owned by the runtime surface.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-02.
- **Results:** typed contracts.
- **Acceptance:** RED/GREEN per row; contract manifest check exits 0.
- **Evidence:** stage-wide.
- **Sources:** FRZ-CTR, FRZ-REL families; DP-17.

#### AFS-W3-11 Recovery (RW-RECOVERY)
- **Legacy refs:** T-AF2-RW-RECOVERY.
- **Goal:** recovery paths are correct and atomic.
- **Scope:** EX-D7-01 / PDC-D7-R014, EX-D4-01, EX-L-03 (CAS), EX-D1-07 (G-08), D7-R015, G-20; queue part with AFS-W3-04.
- **Requirements:** each finding closed with RED/GREEN evidence.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-04.
- **Results:** remediated recovery paths.
- **Acceptance:** RED/GREEN per finding; CAS conflict test green.
- **Evidence:** stage-wide.
- **Sources:** FRZ-REL, FRZ-REC families.

#### AFS-W3-12 Trust isolation (RW-TRUST)
- **Legacy refs:** T-AF2-RW-TRUST, T-IGX-051-C.
- **Goal:** untrusted content cannot reach `role=system`; most-restrictive egress default; orphan `tool_call_id` fails closed in STRICT; planner ledger sizing fidelity.
- **Scope:** trust classes for model messages; residuals EX-D2-01, EX-D2-02, EX-D2-05, EX-D2-07, EX-L-05, PDC-D2-R004.
- **Requirements:** FRZ-SEC trust rows remediation.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-05, AFS-W3-02.
- **Results:** trust-isolated message path.
- **Acceptance:** NT-TRUST tests assert isolation (injection fixtures, STRICT negatives), red at prefix, green after; regression nodes green.
- **Evidence:** stage-wide.
- **Sources:** FRZ-SEC family.

#### AFS-W3-13 Supply chain admission (RW-SUPPLY)
- **Legacy refs:** T-AF2-RW-SUPPLY, T-IGX-051-B, T-IGX-051-N.
- **Goal:** plugins and dependencies are admitted only with provenance and digest.
- **Scope:** 051-B (SEC-06 architecture part); 051-N supply controls; answers Q-AB-02 / GM-AB-1 before Part B; obligations Q-AB-04, Q-AB-06, Q-AB-07.
- **Requirements:** FRZ-SEC-06 (architecture part), FRZ-PLG digest/attestation (DP-37).
- **Contracts:** stage-wide; C-DEC for the Q-AB answers.
- **Depends:** AFS-W3-02.
- **Results:** supply admission controls.
- **Acceptance:** RED/GREEN on supply tests; unadmitted artefact rejected.
- **Evidence:** stage-wide; decision rows.
- **Sources:** FRZ-SEC, FRZ-PLG families; DP-37.

#### AFS-W3-14 Gate composition and debt/registry rows (RW-GATES)
- **Legacy refs:** T-AF2-RW-GATES, T-IGX-051-F.
- **Goal:** gates bound to stage plus scope; one canonical scenario `get_steps(context)` signature; runtime event payload schema reconciled; digest enforcement where advisory; NOT_COMPOSED reachability gates raise when a gated capability is composed without its contract (`deploy_activate_pipeline.py` no longer pass-through).
- **Scope:** EX-D5-03, EX-L-01, EX-L-11, EX-L-13 (schema), EX-D3-04, D1-R015, D5-R002, D6-R015; DEBT-04, REG-09.
- **Requirements:** preserve existing promotion gates, `RuntimeEvent` schema and eval digest contracts; OP-B rows DEBT-04, REG-09.
- **Contracts:** stage-wide; C-GATE.
- **Depends:** AFS-W3-13 (051-N).
- **Results:** composed gate set; AUDIT_EVIDENCE producer.
- **Acceptance:** RED/GREEN per owned finding; composing a gated capability without contract raises; existing PRESENT gates still green.
- **Evidence:** stage-wide; V-GATE.
- **Sources:** FRZ-OBS, FRZ-DEBT-04, FRZ-REG-09.

#### AFS-W3-15 Compatibility-seam inventory gate
- **Legacy refs:** T-IGX-051-H incl. amendment.
- **Goal:** compatibility seams are inventoried and new ones are blocked.
- **Scope:** inventory script and test with seeded red case.
- **Requirements:** FRZ-DEBT-02, FRZ-DEBT-03; OP-B row DEBT-03.
- **Contracts:** stage-wide; C-GATE.
- **Depends:** AFS-W3-02.
- **Results:** seam inventory gate.
- **Acceptance:** seeded red case fails; gate green on clean tree.
- **Evidence:** V-GATE.
- **Sources:** FRZ-DEBT family.

#### AFS-W3-16 String-dispatch reduction (TYP-05)
- **Legacy refs:** T-IGX-051-G incl. amendment.
- **Goal:** TYP-05 string dispatch reduced against a ratchet baseline.
- **Scope:** ratchet baseline = TYP-MEASURE count (AFS-W2-04); reduction target set by the deciding authority (Any/object baseline).
- **Requirements:** FRZ-TYP-05; OP-B row TYP-05.
- **Contracts:** stage-wide; ratchet on frozen contract surfaces (OD-AF-11).
- **Depends:** AFS-W3-14, AFS-W2-04.
- **Results:** reduced dispatch; ratchet test.
- **Acceptance:** ratchet tests green; a new Any/object fails.
- **Evidence:** stage-wide.
- **Sources:** FRZ-TYP-05; OD-AF-11.

#### AFS-W3-17 Typing and replay remediation (RW-TYP)
- **Legacy refs:** T-AF2-RW-TYP, T-IGX-078-C, WL-K1-B-02.
- **Goal:** TYP-01/03 remediated, ratchet baseline refreshed, RPL-04 fixed.
- **Scope:** TYP-01, TYP-03, RPL-04 (DP-36).
- **Requirements:** FRZ-TYP-01, FRZ-TYP-03, FRZ-RPL-04.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-16.
- **Results:** refreshed ratchet baseline.
- **Acceptance:** ratchet green at refreshed baseline; RPL-04 test green.
- **Evidence:** stage-wide.
- **Sources:** FRZ-TYP, FRZ-RPL families; DP-36.

#### AFS-W3-18 Tenant isolation (RW-TENANT)
- **Legacy refs:** T-AF2-RW-TENANT, T-IGX-051-A.
- **Goal:** tenant isolation enforced end-to-end.
- **Scope:** TEN-10 and tenant SEC rows.
- **Requirements:** FRZ-TEN-10; tenant SEC rows.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W3-07, AFS-W3-08, AFS-W3-12, AFS-W3-13, AFS-W3-17.
- **Results:** tenant-isolated runtime.
- **Acceptance:** tenant negative tests red at prefix, green after.
- **Evidence:** stage-wide.
- **Sources:** FRZ-TEN, FRZ-SEC families.

#### AFS-W3-19 Tenant propagation events
- **Legacy refs:** T-IGX-078-D.
- **Goal:** tenant propagation events emitted on every boundary crossing.
- **Scope:** TEN-02, TEN-07.
- **Requirements:** FRZ-TEN-02, FRZ-TEN-07; OP-B rows TEN-02/TEN-07.
- **Contracts:** stage-wide.
- **Depends:** AFS-W3-18.
- **Results:** propagation events.
- **Acceptance:** evidence re-verified on the integrated branch; RED/GREEN per row.
- **Evidence:** stage-wide.
- **Sources:** FRZ-TEN family; DP-59.

#### AFS-W3-20 Regression and FRZ evidence-surface follow-ups
- **Legacy refs:** PT-G02, T-IGX-046-G, T-IGX-078-E, T-IGX-065-A.
- **Goal:** ownership/contract/plugin regression gates (PT-G02) and the FRZ evidence surface are complete.
- **Scope:** 046-G gate set; 078-E tenant/regression follow-up; 065-A evidence surface.
- **Requirements:** gates for FRZ-OWN, FRZ-CTR, FRZ-PLG closure.
- **Contracts:** stage-wide; C-GATE.
- **Depends:** AFS-W3-14 (for 078-E); AFS-W3-02.
- **Results:** gate set; evidence surface.
- **Acceptance:** regression scope green; each gate has a seeded red case.
- **Evidence:** V-GATE.
- **Sources:** FRZ-OWN, FRZ-CTR, FRZ-PLG families.

#### AFS-W3-21 Quality-gate ticket closure
- **Legacy refs:** T-IGX-043-D, T-IGX-043-E, T-IGX-043-I, T-IGX-044-F, T-IGX-046-D, T-IGX-051-I.
- **Goal:** each quality-gate ticket verified against its scope; residuals classified.
- **Scope:** listed tickets; residuals incl. 043-I and the 8 Embedding-config failures classified FIX/ENV in the known-red register.
- **Requirements:** no unclassified red.
- **Contracts:** stage-wide; C-AUD (independent review per item).
- **Depends:** AFS-W2-05.
- **Results:** closure records.
- **Acceptance:** independent review PASS per item; 0 unclassified red.
- **Evidence:** V-AUD.
- **Sources:** FRZ-REG family.

#### AFS-W3-22 Known-red product fixes
- **Legacy refs:** KR-15, KR-16, KR-17, KR-18, KR-19, KR-24 and any KR entry without ENV/OUT class after AFS-W2-05.
- **Goal:** every known red without an owner is fixed or reclassified ENV/OUT before G2.
- **Scope:** product fixes for the listed rows.
- **Requirements:** I-8 at G2 candidate.
- **Contracts:** stage-wide.
- **Depends:** AFS-W2-05.
- **Results:** fixed rows; updated register.
- **Acceptance:** each row FIXED (RED/GREEN) or reclassified with evidence; a row red by definition until a later task (KR-08, ACT-N11, until AFS-W4-02) may instead be classed EXPECTED-RED-UNTIL with that task and its exact node set; no other row may.
- **Evidence:** stage-wide; register diff.
- **Sources:** known-red register; FRZ-CMP, FRZ-REG.

#### AFS-W3-23 Absorbed scope and residual decision
- **Legacy refs:** ownerless PT-* nodes, T-IGX-078-A, EC-V7-A residuals, T-IGX-077-*, Enterprise Campaign product work, OD-AF-10.
- **Goal:** all product work absorbed into the freeze (including Enterprise Campaign product changes) is landed or dispositioned before G2.
- **Scope:** listed items; residual decision after the RW train (OD-AF-10).
- **Requirements:** each item LANDED or dispositioned (VOID/SUPERSEDED/RESIDUAL) with evidence; OD-AF-10 recorded.
- **Contracts:** stage-wide; C-DEC.
- **Depends:** AFS-W3-01..AFS-W3-22.
- **Results:** disposition record; OD-AF-10 row.
- **Acceptance:** 0 items without disposition; decision row present.
- **Evidence:** V-DEC; disposition table.
- **Sources:** MEP-AF2 section C; decision register.

#### AFS-W3-24 OP-B red-first settlement
- **Legacy refs:** OP-B evidence, pre-G2 phase check.
- **Goal:** the 12 OP-B rows carry complete red-first evidence.
- **Scope:** rows PLG-05, DEBT-03, BND-06, TYP-05, DEBT-04, REG-09, TEN-02, TEN-07 and the remaining OP-B rows of `rw_plan.v1.json`.
- **Requirements:** each row RED_AT_PREFIX with complete evidence.
- **Contracts:** Q3.
- **Depends:** AFS-W3-03, AFS-W3-07, AFS-W3-14, AFS-W3-15, AFS-W3-16, AFS-W3-19 and the owners of the remaining OP-B rows.
- **Results:** settled OP-B evidence.
- **Acceptance:** pre-G2 phase check passes 12/12.
- **Evidence:** V-RUN (phase check output).
- **Sources:** DELIVERY_SPEC history §5.1; RW_PLAN.

---
### Stage W3G – Pre-G2 repository deliverables

**Entry:** spec baseline. Every deliverable changes `scripts/`, `.github/`, `tests/` or a product path, therefore it lands before G2; the settings activation of a deliverable (W4E) is not a predecessor of G2.
**Stage-wide contracts:** C-GATE. **Stage-wide evidence:** V-GATE.
**Exit:** all 8 active tasks accepted (AFS-W3G-03 WITHDRAWN); CI green except the expected-red set; held-path guard active.

#### AFS-W3G-01 Held-path guard
- **Legacy refs:** T-IGX-052-I; FRZ-FRZ-10 technical preparation.
- **Goal:** a change under a held path after a recorded G2 is rejected.
- **Scope:** guard script and test over `held_path_freeze.v1.json`.
- **Requirements:** FRZ-FRZ-10 (technical part); I-1.
- **Depends:** none.
- **Results:** held-path guard.
- **Acceptance:** negative test: held-path change after recorded G2 rejected; docs-only change accepted.
- **Sources:** FRZ-FRZ-10; N2.

#### AFS-W3G-02 CI held-path enforcement
- **Legacy refs:** K3 CI held-path guard.
- **Goal:** CI enforces the held-path freeze.
- **Scope:** CI job invoking AFS-W3G-01.
- **Requirements:** I-1.
- **Depends:** AFS-W3G-01.
- **Results:** CI job.
- **Acceptance:** job fails on held-path change after G2; green on docs-only.
- **Sources:** FRZ-FRZ-10.

#### AFS-W3G-03 Ticket-governance workflow (Part A) – WITHDRAWN
- **Status:** WITHDRAWN (decision AF-SPEC-C1, 2026-12-10). Not executed; not a dependency of any task.
- **Legacy refs:** T-IGX-053-H Part A (PT-S05 preparation).
- **Reason:** the task built the `ticket-governance` workflow of the Ticket First execution mechanism, retired from the Execution Environment (per-task tickets and their validators removed). It is a historical execution mechanism, not a product or qualification requirement, and is not restored. FRZ-AUD coverage is unchanged (Appendix A).

#### AFS-W3G-04 Boundary-gates workflow (Part A)
- **Legacy refs:** T-IGX-053-I Part A (PT-S06 preparation).
- **Goal:** a `boundary-gates` workflow runs the five tier-boundary scripts on every pull request.
- **Scope:** workflow; contract test; the known `redis` import violation in `check_integration_vendor_imports.py` fixed or recorded.
- **Requirements:** I-6.
- **Depends:** AFS-W3G-09, AFS-W3G-01.
- **Results:** workflow; contract test.
- **Acceptance:** workflow green on clean tree; seeded violation red.
- **Sources:** FRZ-BND, FRZ-AUD families.

#### AFS-W3G-05 Manifest drift gate
- **Legacy refs:** T-IGX-052-B (input of T-AF2-MANIFESTS).
- **Goal:** manifests under `arch_freeze_program/manifests/` cannot drift from the tree.
- **Scope:** drift gate (not an ENT manifest check).
- **Requirements:** N8 (gate part).
- **Depends:** none.
- **Results:** drift gate.
- **Acceptance:** seeded drift fails; clean tree green.
- **Sources:** FRZ-FRZ, FRZ-BND, FRZ-CTR, FRZ-DOC; N8.

#### AFS-W3G-06 ECAP executable
- **Legacy refs:** T-IGX-052-E (ECAP-EXEC, DP-54).
- **Goal:** a standalone ECAP executable evaluates ECAP section 2.C and returns exit 0 only for PASS (BLOCKER = 0, unclassified = 0, expired debt = 0).
- **Scope:** script and tests; consumes the ECAP section 2.C contract and the draft revision.
- **Requirements:** N6 (executable part); DP-54.
- **Depends:** none (input, not a task: the draft ECAP revision, which AFS-W5-09 later revises).
- **Results:** ECAP executable.
- **Acceptance:** FREEZE-mode run exits 0 on a conforming fixture, non-zero on seeded BLOCKER, unclassified and expired-debt fixtures.
- **Sources:** DP-54; N6.

#### AFS-W3G-07 Identity allowlist for baseline JSON
- **Legacy refs:** OD-AF-17 allowlist edit (`verify_ebh7_p03_immutable_evidence.py`), DP-60.
- **Goal:** the baseline JSON is on the EBH-7 identity allowlist (option A) so post-pin baseline updates do not break identity.
- **Scope:** allowlist edit; independent DP-60 review.
- **Requirements:** I-5; OD-AF-17 decided (option A).
- **Contracts:** stage-wide; C-DEC; C-AUD.
- **Depends:** OD-AF-17 decision (option A) recorded by the deciding authority before G2 as part of this task.
- **Results:** OD-AF-17 decision row; allowlist entry; review record.
- **Acceptance:** post-pin identity check accepts only the allowlisted baseline file; review PASS.
- **Sources:** OD-AF-17; N2.

#### AFS-W3G-08 ENT-AUDIT engine and mapped checks
- **Legacy refs:** PT-C01 (engine part), PT-WD.
- **Goal:** the ENT-AUDIT engine (`intergrax/platform/enterprise_audit/`) maps every FRZ family and treats unmapped paths as FULL.
- **Scope:** engine fixes (unmapped path ⇒ FULL, coverage map, `frz_mapping`; A6-003, A6-005, A6-007, A6-008); new mapped ENT checks for the six previously unmapped FRZ families.
- **Requirements:** product change → also C-PROD.
- **Depends:** none.
- **Results:** engine; checks (runs happen in AFS-W6-08).
- **Acceptance:** each new check has a red seed; unmapped path yields FULL.
- **Sources:** ENT-AUDIT-X; N3; N8.

#### AFS-W3G-09 Non-product gate set (PT-G01)
- **Legacy refs:** T-IGX-046-H, PT-G01, T-B2-BND03-RECONCILE (gate part).
- **Goal:** seam ledger and closed-world gate, EBH-3 scan extension, construction gate, profile parity test, direct-serving gate and AST check exist.
- **Scope:** listed gates.
- **Requirements:** FRZ-BND closure gates.
- **Depends:** none.
- **Results:** gate set.
- **Acceptance:** each gate has a seeded red case and is green at the G2 candidate.
- **Sources:** FRZ-BND family; DP-22.

---

### Stage G2 – Product freeze

**Entry:** W3, W3G complete; W2 tasks AFS-W2-04, -06, -08, -10, -12 complete. **Exit:** G2 recorded.

#### AFS-G2-01 G2 readiness at one candidate SHA
- **Legacy refs:** RW_PLAN section 15, CI-HEAD-RUN, EXPECTED-RED-PROBE, S1.6 dispositions.
- **Goal:** one candidate SHA meets every G2 entry condition.
- **Scope:** candidate SHA on `development`.
- **Requirements:** SCOPE predecessors satisfied (AFS-W2-12, PT-V04, PT-B01/B02 via AFS-W2-08); pre-G2 phase check 12/12 (AFS-W3-24); every W3 task landed; every W3G deliverable merged; closed-world `strict-certify` exit 0; PT-G01 gates green; CI head run green except the exact expected-red set (ACT-N11 red until RB-2), defined by the expected-red probe and equal to the union of the node sets of the register rows of class EXPECTED-RED-UNTIL (any other red node fails this condition); S1.6 dispositions recorded; absorbed scope landed or dispositioned (AFS-W3-23).
- **Contracts:** C-RUN.
- **Depends:** W3, W3G, AFS-W2-04, AFS-W2-06, AFS-W2-08, AFS-W2-10, AFS-W2-12.
- **Results:** readiness record listing each condition with evidence.
- **Acceptance:** every condition true at the same SHA. (OD-AF-70: a provisional G2 pin before final qualification is possible with the CI head run condition NOT VERIFIED; the task is not accepted until that condition is true. Section 1.8.)
- **Evidence:** V-RUN.
- **Sources:** QUALIFICATION_SPEC history §5.4.

#### AFS-G2-02 G2 record
- **Legacy refs:** G2 rung, E-14.
- **Goal:** G2 is recorded in the SHA ladder and in `held_path_freeze.v1.json`.
- **Scope:** ladder row; held-path freeze activation.
- **Requirements:** G2 = the `development` commit after the last product change; deterministic (E-14).
- **Contracts:** I-1, I-4.
- **Depends:** AFS-G2-01.
- **Results:** ladder row G2; active held-path freeze.
- **Acceptance:** G2 ancestor of `development`; guard AFS-W3G-01 rejects a held-path change after G2.
- **Evidence:** ladder diff; guard run.
- **Sources:** N1, N2.

---

### Stage W4 – Freeze confirmation

**Entry:** G2. **Exit:** PT-Q02 PASS, IIAC IN_FORCE bound to G2, R and FCS recorded.

#### AFS-W4-01 Independent pre-freeze audit (PT-Q02)
- **Legacy refs:** PT-Q02.
- **Goal:** independent wave and IIAC delta audit of `a73d15ab3..G2`.
- **Scope:** all product and IIAC changes in the range.
- **Requirements:** confirms G2 determinism (E-14).
- **Contracts:** C-AUD; Q2 (distinct from AFS-W7-03, AFS-W7-04, AFS-W8-03).
- **Depends:** AFS-G2-02; AFS-W2-02 (D08), AFS-W2-06.
- **Results:** audit report.
- **Acceptance:** verdict exactly PASS; any finding returns to W3 and a new G2.
- **Evidence:** V-AUD.
- **Sources:** QUALIFICATION_SPEC history §5.5.

#### AFS-W4-02 RB-2 activation (PT-Q03)
- **Legacy refs:** PT-Q03, RB-2, OD-AF-12, IIAC-GOV-1.
- **Goal:** IIAC IN_FORCE bound to G2.
- **Scope:** IIAC-GOV-1 manifest; separate certifier and activation delegate.
- **Requirements:** OD-AF-12 decided; certifier ≠ activation delegate.
- **Contracts:** C-DEC; C-AUD; Q2.
- **Depends:** AFS-W4-01 PASS.
- **Results:** IIAC-GOV-1 manifest; RB-2 phase records.
- **Acceptance:** IIAC IN_FORCE bound to G2; IIAC-GOV-1 PASS; validators exit 0; every EXPECTED-RED-UNTIL AFS-W4-02 row of the known-red register (KR-08) is FIXED with its nodes green at the post-rebind SHA.
- **Evidence:** V-DEC; validator output.
- **Sources:** N9; OD-AF-12.

#### AFS-W4-03 R record
- **Legacy refs:** R rung, RB-2 phase 2.
- **Goal:** RB-2 phase-2 docs commit recorded as R.
- **Requirements:** I-3.
- **Depends:** AFS-W4-02.
- **Results:** ladder row R.
- **Acceptance:** `git diff G2 R` docs only.
- **Evidence:** diff record.
- **Sources:** N1, N2.

#### AFS-W4-04 FCS product-freeze confirmation
- **Legacy refs:** FCS rung.
- **Goal:** the product freeze is confirmed by the deciding authority.
- **Requirements:** IIAC activation validator reports IN_FORCE (exit 0); checkpoint verification (section 1.8) green at the FCS SHA; held paths equal G2; the known-red register has no row of class EXPECTED-RED-UNTIL that is not FIXED.
- **Contracts:** C-DEC; I-3, I-9.
- **Depends:** AFS-W4-03.
- **Results:** ladder row FCS.
- **Acceptance:** listed requirements hold at FCS.
- **Evidence:** V-DEC; validator and guard output; checkpoint verification run record whose tested tree equals the FCS SHA tree.
- **Sources:** N1, N2; AF-SPEC-C2.

---

### Stage W4E – Enforcement activation

**Entry:** FCS. These tasks change no held path; a repository settings change inside them is reserved to the repository owner. **Exit:** AFS-W4E-04 PASS.

#### AFS-W4E-01 Publication enforcement of the required checks (S04)
- **Legacy refs:** PT-S04 (Stage 3).
- **Goal:** every publication to `development` is refused unless the required checks are green on its head (programmatic enforcement, section 1.8); GitHub enforcement applies to `main` only (decision AF-SPEC-C3).
- **Requirements:** stability before enforcement (replaces the historical "≥ 20 green runs"): each required check is green in a run whose tested tree equals the FCS SHA tree, and every red result of it on `development` between G2 and FCS is classified (I-8), with no unclassified or non-deterministic red; `governance-fast` is not a per-publication required check and runs as checkpoint verification (section 1.8); no GitHub-required check is added on `development` (AF-SPEC-C3).
- **Contracts:** C-RUN; C-DEC for any repository settings change (reserved to the repository owner).
- **Depends:** AFS-W4-02, AFS-W4-04, AFS-W2-10, AFS-W2-11 (ENF12 PASS).
- **Results:** enforcement record naming the required checks and the enforcing layer per branch; stability record.
- **Acceptance:** negative trial: a pull request with a red required check is refused at publication; positive trial: a green docs-only pull request is accepted; stability record complete.
- **Evidence:** V-RUN (trial and stability records); settings snapshot where GitHub enforcement is claimed.
- **Sources:** FRZ-AUD family; N10; AF-SPEC-C2.

#### AFS-W4E-02 `ticket-governance` required (S05) – WITHDRAWN
- **Status:** WITHDRAWN (decision AF-SPEC-C1, 2026-12-10). Not executed; not a dependency of any task.
- **Legacy refs:** PT-S05, T-IGX-053-H Part B.
- **Reason:** the task made the `ticket-governance` check of the retired Ticket First mechanism required; that check no longer exists and is not restored. Its acceptance intent (a docs-only change without a ticket reference is accepted) is verified by AFS-W4E-04 (no gate requires a ticket reference) and AFS-W6-09.

#### AFS-W4E-03 Boundary gates enforced (S06)
- **Legacy refs:** PT-S06, T-IGX-053-I Part B.
- **Goal:** the five tier-boundary scripts (`boundary-gates`) are a required check under the programmatic enforcement of AFS-W4E-01 on `development` and under GitHub enforcement on `main` (AF-SPEC-C3).
- **Requirements:** PT-G01 gates green at FCS; DP-10 fixes landed; `boundary-gates` confirmed to report a result on pull requests targeting `main` before the repository owner adds it to the 'Protect main' ruleset.
- **Contracts:** C-RUN; I-6; C-DEC for any repository settings change.
- **Depends:** AFS-W4E-01, AFS-W3G-04, AFS-W3G-09.
- **Results:** enforcement record; published evidence record.
- **Acceptance:** seeded violation refused by the publication guard on `development` and blocked by GitHub on a pull request to `main` after the ruleset change; evidence record published.
- **Evidence:** trial record.
- **Sources:** FRZ-AUD, FRZ-REG, FRZ-BND families; N10.

#### AFS-W4E-04 Enforcement-activation audit (ENFA)
- **Legacy refs:** PT-AUD-ENFA, T-B6-FRZ-AUD (AUD-10 part).
- **Goal:** independent audit of enforcement stages 3 and 5 (S04, S06; S05 WITHDRAWN) and boundary checks.
- **Scope:** the AFS-W2-10 settings (S01–S03), S04, S06 (S05 WITHDRAWN; S07 only if enabled), ENF12; the absence of any gate that requires a ticket reference.
- **Contracts:** C-AUD.
- **Depends:** AFS-W2-10, AFS-W2-11, AFS-W4E-01, AFS-W4E-03.
- **Results:** audit report stating, per branch and per required check, whether it is under programmatic enforcement, GitHub enforcement or both.
- **Acceptance:** PASS; no gate requires a ticket reference; FRZ-AUD-10 may be called LIVE only after this PASS and only on GitHub enforcement of `main` after activation, a blocked negative trial and an accepted positive trial (section 1.8).
- **Evidence:** V-AUD.
- **Sources:** FRZ-AUD-10; N10; AF-SPEC-C1; AF-SPEC-C3.

---
### Stage W5 – Pre-pin preparation

**Entry:** FCS. Changes are limited to documentation, tests and governance records; no product, `scripts/` or `.github/` change.
**Exit:** all W5 tasks accepted; `git diff G2 <pre-pin tip>` empty on product paths, `scripts/` and `.github/`.

#### AFS-W5-01 Test-only qualification preparation (PT-Q04)
- **Legacy refs:** PT-Q04, T-IGX-053-A.
- **Goal:** replay, tenant and duplication gates are ready for the certification run.
- **Scope:** ROADMAP-REPLAY-X dispositions or re-pin; TENANT-X delta gate and carrier reclassification (DP-59); DUP-X gate; COMPAT/STATE classification.
- **Contracts:** C-GATE; tests only.
- **Depends:** AFS-W4-04.
- **Results:** gates and per-row dispositions.
- **Acceptance:** gates green at FCS; disposition recorded per row.
- **Evidence:** V-GATE.
- **Sources:** FRZ-TEN family; N3.

#### AFS-W5-02 Path-B flag ratification (PT-PB)
- **Legacy refs:** PT-PB, T-IGX-053-C.
- **Goal:** Path-B flags on the 20 architecture rows re-flagged or ratified.
- **Contracts:** C-DEC (gate-meaning change, reserved decision).
- **Depends:** AFS-W4-04.
- **Results:** per-row flag record.
- **Acceptance:** every flag recorded per row; no tenant, fail-closed, contract or execution-protection row on Path B.
- **Evidence:** V-DEC.
- **Sources:** FRZ-PRD family; X-1.

#### AFS-W5-03 Roadmap statements aligned to evidence (PT-D09)
- **Legacy refs:** PT-D09, T-IGX-053-D.
- **Goal:** roadmap statements do not exceed evidence (36 hunks, 27 certification statements).
- **Contracts:** C-DOC; protected file – changed only by the deciding authority's path.
- **Depends:** AFS-W4-04, AFS-W2-02 (D03, D04).
- **Results:** revised statements.
- **Acceptance:** no statement exceeds evidence; reviewed by AFS-W5-05.
- **Evidence:** V-DOC.
- **Sources:** FRZ-DOC family.

#### AFS-W5-04 Checklist A/B split and Path-B exclusion (PT-D10)
- **Legacy refs:** PT-D10, T-IGX-053-E, T-PATHB-EXCL, PT-FRZ-RR.
- **Goal:** the checklist separates the architecture-scoped part (A) from the live Path-B part (B), including SEC-05/06 text (20 hunks).
- **Scope:** FRZ-PRD-01, -02, -03, -08, FRZ-SEC-04, -05, -06 split; PT-FRZ-RR re-read.
- **Requirements:** A/B split matches matrix Appendix B and OD-AF-18; X-1 and X-2 recorded.
- **Contracts:** C-DOC; C-DEC; protected file.
- **Depends:** AFS-W4-04; PT-FRZ-RR re-read (part of this task).
- **Results:** split checklist.
- **Acceptance:** split matches Appendix B and OD-AF-18; reviewed by AFS-W5-05.
- **Evidence:** V-DOC.
- **Sources:** DP-34, DP-35, OD-AF-18; FRZ-PRD, FRZ-SEC.

#### AFS-W5-05 Independent documentation audit (PT-AUD-DOC)
- **Legacy refs:** PT-AUD-DOC, T-IGX-053-F.
- **Goal:** independent review of the statement-changing hunks of AFS-W5-03 and AFS-W5-04 (88 hunks).
- **Contracts:** C-AUD.
- **Depends:** AFS-W5-03, AFS-W5-04.
- **Results:** review report.
- **Acceptance:** verdict recorded; findings fixed before AFS-W5-06.
- **Evidence:** V-AUD.
- **Sources:** FRZ-DOC family.

#### AFS-W5-06 Matrix re-render and attestation (PT-D11)
- **Legacy refs:** PT-D11, T-IGX-053-G.
- **Goal:** F10 matrix re-rendered and attested.
- **Depends:** AFS-W5-05.
- **Results:** generated matrix; attestation.
- **Acceptance:** rendering reproducible byte-for-byte.
- **Evidence:** V-RUN.
- **Sources:** FRZ-DOC, FRZ-FRZ.

#### AFS-W5-07 Post-freeze policy activation (PFP-ACTIVATE)
- **Legacy refs:** T-B7-PFP-ACTIVATE.
- **Goal:** post-freeze governance and the architecture-guard matrix are rebaselined.
- **Scope:** contract versioning, deprecation, migration, requalification triggers, escalation.
- **Requirements:** FRZ-FRZ-10 (policy part).
- **Contracts:** C-DOC; C-DEC.
- **Depends:** AFS-W4-04; before AFS-W7-01.
- **Results:** active post-freeze policy.
- **Acceptance:** N11 inputs complete; guard matrix references AFS-W3G-01/02.
- **Evidence:** V-DOC.
- **Sources:** N11; FRZ-FRZ-10.

#### AFS-W5-08 Final architecture manifests
- **Legacy refs:** T-AF2-MANIFESTS (final, result of 052-B).
- **Goal:** contract, layer, ownership and composition manifests generated from the G2 tree under `arch_freeze_program/manifests/`.
- **Depends:** AFS-W3G-05, AFS-W4-04.
- **Results:** frozen manifests.
- **Acceptance:** drift gate green; N8.
- **Evidence:** V-GATE.
- **Sources:** FRZ-BND, FRZ-CTR, FRZ-DOC, FRZ-FRZ; N8.

#### AFS-W5-09 ECAP revision and FRZ recount
- **Legacy refs:** T-AF2-ECAP-REVISION, T-IGX-052-D.
- **Goal:** ECAP section 16 revised for new contracts and regression classes; FRZ recount.
- **Depends:** AFS-W5-08.
- **Results:** revised ECAP; recount record.
- **Acceptance:** recount = 225/26; ECAP executable (AFS-W3G-06) runs against the revision.
- **Evidence:** V-DOC; recount output.
- **Sources:** N4, N6.

#### AFS-W5-10 VBN dossier final
- **Legacy refs:** T-AF2-VBN-DOSSIER, T-B2-VBN, T-IGX-050-H, T-IGX-052-C.
- **Goal:** VBN sections 2.1–2.6 plus SQLite annex complete at the G2 tree.
- **Depends:** AFS-W4-04.
- **Results:** dossier.
- **Acceptance:** N5 inputs complete; each section cites evidence at the G2 tree.
- **Evidence:** V-DOC.
- **Sources:** FRZ-RPL family; N5.

#### AFS-W5-11 Pre-freeze ENT baseline
- **Legacy refs:** T-AF2-ENT-BASELINE-PREFREEZE, T-IGX-052-A, MEP section I.
- **Goal:** the pre-freeze ENT baseline is recorded.
- **Depends:** AFS-W4E-03, AFS-W2-05, AFS-W3G-08.
- **Results:** baseline record (ladder: pre-freeze ENT baseline).
- **Acceptance:** baseline recorded with SHA and digest.
- **Evidence:** V-RUN.
- **Sources:** N1; FRZ-REG, FRZ-CMP.

#### AFS-W5-12 Pre-pin decision records
- **Legacy refs:** OD-AF-06, OD-AF-16a, OD-AF-18.
- **Goal:** the decisions binding the certification run are recorded and current.
- **Scope:** OD-AF-06 (option A: delegate certifying run); OD-AF-16a (delegated path); OD-AF-18 (NOT_CLAIMED exclusion, gates must PASS).
- **Contracts:** C-DEC.
- **Depends:** none; before AFS-W6-11.
- **Results:** decision rows.
- **Acceptance:** each row present and unchanged since decision, or re-decided with record.
- **Evidence:** V-DEC.
- **Sources:** decision register.

---

### Stage W6 – Certification run and M3

**Entry:** W4E and W5 complete. **Stage-wide contracts:** C-RUN; C-AUD for independent verdicts. **Exit:** M3 recorded and confirmed; verdicts published; known-red at M3 only ENV/OUT (no FIX row); N3 predecessors closed.

#### AFS-W6-01 Campaign B omega certifying evidence (B1W/B2W)
- **Legacy refs:** PT-B1W, PT-B2W, T-IGX-052-F.
- **Goal:** certifying evidence for Campaign B on the frozen tree incl. tracked negative tests.
- **Scope:** B-1 W00..W19; B-2 W20..W35 incl. A6-006 semantic run and family sweeps.
- **Depends:** AFS-W4-04, AFS-W2-08, AFS-W2-09; B2W also AFS-W5-01.
- **Results:** run set.
- **Acceptance:** run set complete and reproducible at the pinned SHA.
- **Evidence:** V-RUN.
- **Sources:** FRZ-REG, FRZ-TEN; N3.

#### AFS-W6-02 Campaign B independent audit (BA)
- **Legacy refs:** PT-BA.
- **Goal:** independent audit of Campaign B: preregistration check, full replay of the 11 cheap B-1 runs, sampled replay of heavy runs, red-first check of NT-01..16.
- **Depends:** AFS-W6-01.
- **Results:** audit report.
- **Acceptance:** verdict recorded; auditor distinct from planner, implementer, executor, signer.
- **Evidence:** V-AUD.
- **Sources:** Q2.

#### AFS-W6-03 TOOL-LIFE-X and DIST-SCALE-X independent audits
- **Legacy refs:** PT-Q08, PT-Q09, T-IGX-052-F.
- **Goal:** TOOL-LIFE-X RA-1 independent re-audit at a pinned SHA (+C-4 addendum, F-03/F-04); DIST-SCALE-X independent audit at the scoped ceiling (no 14400 s soak).
- **Depends:** AFS-W4-04, AFS-W2-12 (DS-4), AFS-W2-08 (PT-V02).
- **Results:** two verdicts.
- **Acceptance:** verdicts CLOSED per N3.
- **Evidence:** V-AUD.
- **Sources:** N3.

#### AFS-W6-04 Replay counters and duplication (Q05)
- **Legacy refs:** PT-Q05, T-IGX-052-G.
- **Goal:** ROADMAP-REPLAY-X counter = 0 and DUP-X verdict.
- **Depends:** AFS-W5-01, AFS-W5-02.
- **Results:** verdicts.
- **Acceptance:** counter 0, independent; DUP-X CLOSED.
- **Evidence:** V-AUD.
- **Sources:** FRZ-OWN family; N3.

#### AFS-W6-05 State and trace requalification (Q06)
- **Legacy refs:** PT-Q06, T-IGX-052-G.
- **Goal:** STATE-X and TRACE-X requalified (EX-L-13 schema, AUDIT_EVIDENCE producer).
- **Depends:** AFS-W5-01.
- **Results:** verdicts.
- **Acceptance:** verdicts published PASS.
- **Evidence:** V-AUD.
- **Sources:** FRZ-EXE, GOV, OBS, TRC, STA, REC, CFG, CTL, HRN families.

#### AFS-W6-06 Tenant, production-architecture and MCP delta (Q07)
- **Legacy refs:** PT-Q07, T-IGX-052-G.
- **Goal:** TENANT-X with TEN-REVAL inputs, PROD-Q architecture scope and MCP-SERVER-X delta qualified.
- **Depends:** AFS-W5-01.
- **Results:** verdicts.
- **Acceptance:** verdicts published PASS.
- **Evidence:** V-AUD.
- **Sources:** FRZ-TEN family; N3.

#### AFS-W6-07 Family verification suites (Q12)
- **Legacy refs:** PT-Q12, T-IGX-052-G, T-IGX-041-P (EX-L-12).
- **Goal:** family verification suites green at FCS: FRZ rows, ENT-AUDIT-X Population E (REG/PRD/TEN), L3 families.
- **Depends:** AFS-W4-04, AFS-W5-01.
- **Results:** suite results.
- **Acceptance:** suites green; EX-L-12 verified.
- **Evidence:** V-RUN.
- **Sources:** EXE, GOV, TRC, STA, REC, CFG, CTL, HRN families.

#### AFS-W6-08 ENT-AUDIT runs and HIST-85 re-judging
- **Legacy refs:** PT-C01 (runs), A3-004.
- **Goal:** independent re-judging sample of HIST-85 dispositions; ENT-AUDIT runs with the engine from AFS-W3G-08.
- **Depends:** AFS-W4-04, AFS-W2-12 (DS-3), AFS-W3G-08.
- **Results:** sample verdict; run record.
- **Acceptance:** sample verdict recorded; ENT-AUDIT-X CLOSED per N3.
- **Evidence:** V-AUD.
- **Sources:** N3.

#### AFS-W6-09 Tree identity probe
- **Legacy refs:** identity probe.
- **Goal:** a docs-only change under `qualification/` passes required checks and the tree identity check at the pre-pin tip.
- **Depends:** W5 complete.
- **Results:** probe record.
- **Acceptance:** probe passes required checks; identity check reports product tree = G2.
- **Evidence:** V-RUN.
- **Sources:** N2.

#### AFS-W6-10 Campaign B manifest and charter (D13)
- **Legacy refs:** PT-D13, T-IGX-052-H.
- **Goal:** Campaign B digest-only manifest, charter and B-1 results published.
- **Depends:** AFS-W6-02.
- **Results:** manifest; charter.
- **Acceptance:** digests verify against the run artifacts.
- **Evidence:** V-RUN.
- **Sources:** N3 (EBH-7).

#### AFS-W6-11 EBH-7 final pin and independent B6 = M3
- **Legacy refs:** PT-Q11, T-IGX-052-H, EBH-7 B6, FREEZE_CERTIFICATION_SHA, TEST_EXECUTION_SHA.
- **Goal:** EBH-7 final pin with replay dispatch and independent B6; this pin is M3.
- **Requirements:** product tree = G2; EDER ready (AFS-W2-03); known-red only ENV/OUT.
- **Depends:** AFS-W6-04, AFS-W5-01, AFS-W5-03, AFS-W5-04, AFS-W5-06, AFS-W2-02 (D01, D05, D07), AFS-W6-02, AFS-W6-10, AFS-W6-09, AFS-W5-12, AFS-W2-03; soft: AFS-W6-05, AFS-W6-06, AFS-W6-01.
- **Results:** M3 pin; B6 verdict.
- **Acceptance:** M3 pinned; product tree equals G2; independent B6 PASS; known-red set contains no FIX row and no EXPECTED-RED-UNTIL row.
- **Evidence:** V-RUN; V-AUD.
- **Sources:** N1, N2, N3.

#### AFS-W6-12 M3 confirmation
- **Legacy refs:** OD-AF-14.
- **Goal:** the deciding authority confirms M3.
- **Contracts:** C-DEC; I-9.
- **Depends:** AFS-W6-11.
- **Results:** decision row; ladder row M3 (= FREEZE_CERTIFICATION = TEST_EXECUTION).
- **Acceptance:** row present; M3 ancestor of `development`.
- **Evidence:** V-DEC.
- **Sources:** N1, N2.

#### AFS-W6-13 Predecessor closure verification (N3)
- **Legacy refs:** SKILL-X, TOOL-LIFE-X, DIST-SCALE-X, EBH-7, ROADMAP-REPLAY-X, DUP-X, EVOL-X, ENT-AUDIT-X, MCP-SERVER-X, PDC-X; RM@499.
- **Goal:** every predecessor is CLOSED with RM@499 independence.
- **Depends:** AFS-W6-03, AFS-W6-04, AFS-W6-06, AFS-W6-08, AFS-W6-11.
- **Results:** predecessor closure table.
- **Acceptance:** 10/10 CLOSED; DIST-SCALE-X within scoped envelope; EBH-7 with independent B6 at M3; ROADMAP-REPLAY-X counter 0, independent.
- **Evidence:** V-AUD references per predecessor.
- **Sources:** N3.

---
### Stage W7 – Independent re-acceptance and promotion at M3

**Entry:** M3 confirmed (AFS-W6-12). Changes are documentation only under `qualification/`; I-2 applies.
**Stage-wide contracts:** C-AUD for audits; FRZ row promotion to PASS only per Q5 (at M3, independent audit row); N/A WITH EVIDENCE needs an evidence file. An audit FAIL returns the affected rows to W3.
**Exit:** architecture-scoped OPEN = 0 and BLOCKED = 0 except the W8 set {FRZ-FRZ-01, -02, -09, -10, -13}; ENTRY recorded.

Chain: AFS-W7-01 → AFS-W7-02 → AFS-W7-03 → AFS-W7-04 → {AFS-W7-05, -06, -07, -08..-20} → AFS-W7-21 → AFS-W7-22; AFS-W7-23 records publications as they occur.

#### AFS-W7-01 Freeze SHA lock (LOCK)
- **Legacy refs:** T-B7-LOCK, T-B7-LOCK-FREEZE-SHA.
- **Goal:** the freeze SHA is locked to M3.
- **Depends:** AFS-W6-12, AFS-W5-07, AFS-W2-02, AFS-W2-03.
- **Results:** lock record.
- **Acceptance:** locked SHA = M3; docs residuals (AFS-W2-02) closed.
- **Evidence:** V-DEC.
- **Sources:** FRZ-FRZ family.

#### AFS-W7-02 FREEZE certifying run (Q13)
- **Legacy refs:** PT-Q13.
- **Goal:** FREEZE certifying run at M3: L1–L3, FULL, clean checkout, FRZ-AUD-10 LIVE check, EDER populated.
- **Contracts:** C-RUN.
- **Depends:** AFS-W7-01, AFS-W4E-04.
- **Results:** run record (ladder: TEST_EXECUTION evidence).
- **Acceptance:** all levels exit 0 except classified ENV/OUT; FRZ-AUD-10 LIVE; EDER populated.
- **Evidence:** V-RUN.
- **Sources:** EXE, GOV, TRC, STA, REC, CFG, CTL, HRN families; N6, N7.

#### AFS-W7-03 ECAP section 2.C independent verdict
- **Legacy refs:** T-B7-ECAP-2C.
- **Goal:** ECAP section 2.C PASS at M3.
- **Contracts:** C-AUD; Q2 (distinct from AFS-W4-01).
- **Depends:** AFS-W7-02, AFS-W3G-06, AFS-W5-09.
- **Results:** ECAP verdict.
- **Acceptance:** ECAP executable in FREEZE mode exits 0; BLOCKER = 0, unclassified = 0, expired debt = 0.
- **Evidence:** V-AUD; executable output.
- **Sources:** N6.

#### AFS-W7-04 VBN independent acceptance
- **Legacy refs:** PT-VBN.
- **Goal:** VBN sections 2.1–2.7 plus SQLite annex accepted independently at M3.
- **Contracts:** C-AUD; Q2.
- **Depends:** AFS-W7-03, AFS-W5-10.
- **Results:** 7 per-artefact verdicts.
- **Acceptance:** 7/7 verdicts PASS.
- **Evidence:** V-AUD.
- **Sources:** FRZ-RPL family; N5.

#### AFS-W7-05 Historical-PASS requalification and label normalization
- **Legacy refs:** T-AF2-REQUAL-HIST-PASS, OD-AF-08, T-B5-EVOL-FRZ, T-B6-FRZ-AUD.
- **Goal:** previously PASS rows are re-accepted at M3 and labels normalized.
- **Scope:** families EXE, GOV, TRC, STA, REC, CFG, CTL, HRN, CMP, TEN; EVOL-01..10; FRZ-11; AUD-01..10.
- **Requirements:** OD-AF-08 label normalization after the row verdict; LIM-05 limitation recorded for EVOL.
- **Depends:** AFS-W7-04, AFS-W6-05, AFS-W6-07.
- **Results:** per-row re-acceptance records.
- **Acceptance:** every scoped row PASS at M3 with independent audit row, or recorded exclusion.
- **Evidence:** V-AUD per row.
- **Sources:** listed families; OD-AF-08.

#### AFS-W7-06 Tenant re-validation (TEN-REVAL)
- **Legacy refs:** T-B7-TEN-REVAL.
- **Goal:** all 12 TEN rows PASS at M3.
- **Depends:** AFS-W7-04, AFS-W6-06, AFS-W2-09, AFS-W3-18, AFS-W3-19.
- **Results:** row records.
- **Acceptance:** 12/12 TEN rows PASS (N4).
- **Evidence:** V-AUD per row.
- **Sources:** FRZ-TEN family; DP-59.

#### AFS-W7-07 Composition re-validation (CMP-REVAL)
- **Legacy refs:** T-B7-CMP-REVAL.
- **Goal:** CMP rows PASS at M3 incl. order-dependent red analysis (G-24).
- **Depends:** AFS-W7-04, AFS-W2-05.
- **Results:** row records.
- **Acceptance:** 8/8 CMP rows PASS.
- **Evidence:** V-AUD per row.
- **Sources:** FRZ-CMP family.

#### AFS-W7-08 .. AFS-W7-20 Family promotions (parametric task)
- **Legacy refs:** T-B7-PROMOTE-<FAMILY>.
- **Goal:** every row of the family is promoted to PASS at M3 or carries a recorded exclusion.
- **Scope:** one family per instance (table below).
- **Requirements:** per-row evidence at M3; independent audit row; remediation landed in W3.
- **Contracts:** stage-wide; Q5.
- **Depends:** AFS-W7-04 plus the instance prerequisites below.
- **Results:** per-row promotion records in the checklist.
- **Acceptance:** family OPEN = 0 and BLOCKED = 0 (except X-1/X-3 rows, recorded).
- **Evidence:** V-AUD per row.
- **Sources:** family rows in Appendix A.

| ID | Family | Rows | Instance prerequisites |
|---|---|---|---|
| AFS-W7-08 | BND | 6 | AFS-W3-01, AFS-W3G-09, AFS-W5-08 |
| AFS-W7-09 | CTR | 6 | AFS-W3-10, AFS-W3-20, AFS-W5-08 |
| AFS-W7-10 | DEBT | 6 | AFS-W2-03, AFS-W3-14, AFS-W3-15, AFS-W6-13, AFS-W7-17 |
| AFS-W7-11 | DOC | 6 | AFS-W2-02, AFS-W5-03..06, AFS-W5-08 |
| AFS-W7-12 | OBS | 7 | AFS-W3-14, AFS-W6-05 |
| AFS-W7-13 | OWN | 5 | AFS-W3-02, AFS-W3-20, AFS-W6-04 |
| AFS-W7-14 | PLG | 8 | AFS-W3-03, AFS-W3-07, AFS-W3-13, AFS-W3-20 (PLG-02: X-3) |
| AFS-W7-15 | PRD | 12 | AFS-W3-03..05, AFS-W5-02, AFS-W5-04 (X-1 rows stay OPEN) |
| AFS-W7-16 | REG | 10 | AFS-W2-05, AFS-W2-07, AFS-W4E-03 |
| AFS-W7-17 | REL | 11 | AFS-W3-04, AFS-W3-10, AFS-W3-11 |
| AFS-W7-18 | RPL | 4 | AFS-W3-17, AFS-W7-04 (after VBN acceptance) |
| AFS-W7-19 | SEC | 10 | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18 (X-1, X-2 recorded) |
| AFS-W7-20 | TYP | 6 | AFS-W2-04, AFS-W3-16, AFS-W3-17 |

#### AFS-W7-21 Coordination and counters (COORD)
- **Legacy refs:** T-B7-COORD-ARCH-FRZ.
- **Goal:** all promotions consolidated; counters verified.
- **Depends:** AFS-W7-05..AFS-W7-20.
- **Results:** coordination record.
- **Acceptance:** 225 rows / 26 families; architecture-scoped OPEN = 0, BLOCKED = 0 except the W8 set; only X-1 rows OPEN after W8.
- **Evidence:** counter script output.
- **Sources:** N4.

#### AFS-W7-22 ENTRY (L499 check)
- **Legacy refs:** ENTRY, L499.
- **Goal:** the deciding authority records ENTRY.
- **Contracts:** C-DEC.
- **Depends:** AFS-W7-21.
- **Results:** ladder row ENTRY.
- **Acceptance:** row present; L499 check PASS.
- **Evidence:** V-DEC.
- **Sources:** N1.

#### AFS-W7-23 Certification publication records
- **Legacy refs:** AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION.
- **Goal:** the publication rungs of the certification are recorded.
- **Depends:** AFS-W7-02 (AUDIT_EXECUTION), AFS-W7-03..AFS-W7-21 (EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION).
- **Results:** three ladder rows.
- **Acceptance:** rows present; each SHA ancestor of `development`; `executable_identity_violations(M3, SHA)` empty.
- **Evidence:** ladder diff.
- **Sources:** N1, N2.

---

### Stage W8 – Admission and closure

**Entry:** ENTRY. **Stage-wide invariant:** `executable_identity_violations(M3, HEAD)` is empty at every W8 commit.
**Exit:** N1–N13 all true; ARCH-FREEZE = CLOSED.

#### AFS-W8-01 Post-freeze policy verification (PFP-VERIFY)
- **Legacy refs:** T-B7-PFP-VERIFY.
- **Goal:** the post-freeze policy is active and verified (CHANGED-SINCE M3).
- **Depends:** AFS-W7-22, AFS-W5-07.
- **Results:** verification record.
- **Acceptance:** policy active; changes since M3 only within allowlist.
- **Evidence:** V-RUN.
- **Sources:** N11; FRZ-FRZ-10.

#### AFS-W8-02 Post-freeze baseline (FREEZE evidence bundle)
- **Legacy refs:** T-AF2-POST-BASELINE, OD-AF-16b, OD-AF-17 (file location).
- **Goal:** the FREEZE evidence bundle at M3 and the post-freeze ENT baseline are recorded.
- **Contracts:** I-5; C-DEC for OD-AF-16b.
- **Depends:** AFS-W8-01.
- **Results:** evidence bundle; post-freeze ENT baseline; OD-AF-16b row.
- **Acceptance:** bundle digests verify; baseline JSON changed only via allowlist.
- **Evidence:** V-RUN; V-DEC.
- **Sources:** N1, N2, N12.

#### AFS-W8-03 Independent W8 confirmation
- **Legacy refs:** T-AF2-W8-INDEP-CONFIRM.
- **Goal:** independent row verdicts for the W8 set {FRZ-FRZ-01, -02, -09, -10, -13} and the ECAP section 15 12-item confirmation.
- **Contracts:** C-AUD; Q2 (distinct from AFS-W4-01, AFS-W7-03, AFS-W7-04).
- **Depends:** AFS-W8-02.
- **Results:** verdict report.
- **Acceptance:** 5/5 rows PASS; 12/12 ECAP §15 items confirmed.
- **Evidence:** V-AUD.
- **Sources:** FRZ-FRZ family.

#### AFS-W8-04 FRZ-FRZ admission dossier
- **Legacy refs:** T-B7-FRZ-FRZ.
- **Goal:** the ECAP section 15 admission dossier is complete.
- **Depends:** AFS-W8-03.
- **Results:** dossier.
- **Acceptance:** dossier references every N1–N12 evidence item.
- **Evidence:** V-DOC.
- **Sources:** FRZ-FRZ family.

#### AFS-W8-05 Formal admission decisions
- **Legacy refs:** DS-ADM, OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b, EDER-D-0170, EDER-D-0172, EDER-D-0173.
- **Goal:** the deciding authority admits the freeze.
- **Scope:** OD-ARCH-FREEZE-01; OD-AF-15 (closure text and promotions); OD-AF-16b (if not recorded in AFS-W8-02); EDER decisions D-0170/0172/0173.
- **Contracts:** C-DEC; I-9.
- **Depends:** AFS-W8-04.
- **Results:** decision rows.
- **Acceptance:** N12 rows present.
- **Evidence:** V-DEC.
- **Sources:** N12.

#### AFS-W8-06 Closure publication (FORMAL_CLOSURE_PUBLICATION)
- **Legacy refs:** T-B8-ROADMAP.
- **Goal:** closure text, node ledger, ladder and validator results are published at the closure SHA.
- **Depends:** AFS-W8-05.
- **Results:** closure commit; ladder row FORMAL_CLOSURE_PUBLICATION; roadmap state CLOSED.
- **Acceptance:** validators exit 0 at the closure SHA; ladder complete (N1).
- **Evidence:** V-RUN; V-DOC.
- **Sources:** N1.

#### AFS-W8-07 Downstream handoff (ECAP section 16)
- **Legacy refs:** T-B8-ECAP-16.
- **Goal:** ECAP section 16 handoff to SFX, SEF-X and SCENARIO-READINESS-X.
- **Depends:** AFS-W8-06.
- **Results:** handoff record.
- **Acceptance:** each receiving programme references the frozen contracts.
- **Evidence:** V-DOC.
- **Sources:** ECAP §16.

#### AFS-W8-08 Terminal consistency check (N13)
- **Legacy refs:** `continuation/w8/W8_N13_TERMINAL_PREP.md`.
- **Goal:** post-publication consistency check at FORMAL_CLOSURE_PUBLICATION.
- **Depends:** AFS-W8-06, AFS-W8-07.
- **Results:** check record.
- **Acceptance:** N1–N12 re-verified true at the closure SHA; N13 true.
- **Evidence:** V-RUN.
- **Sources:** N13.

---

## Part III – Dependencies

Hard dependencies are those listed in each task's **Depends** field. Stage-level ordering:

```text
W2 ─┐
W3 ─┼─> G2 -> W4 -> W4E ─┐
W3G┘          └-> W5 ────┴─> W6 (M3) -> W7 (ENTRY) -> W8 (CLOSED)
```

Return rules: a product change after G2 returns to W3/W4 (new G2); a test or gate change after M3 returns to W6/W7; an audit FAIL returns the affected rows to W3; any invalidating outcome (Q6) returns to the stage named by its cause. The scope of the work repeated after a return is set by section 1.8a rule 2.

---

## Part IV – Final acceptance criteria (ARCH-FREEZE CLOSED iff all true)

| ID | Condition | Satisfied by |
|---|---|---|
| N1 | Ladder records exist: AUDIT_BASELINE_2, G2, R, FCS, M3 (= FREEZE_CERTIFICATION = TEST_EXECUTION), AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION, the RB-2 phases, pre- and post-freeze ENT baselines, FORMAL_CLOSURE_PUBLICATION. | AFS-G2-02, AFS-W4-02, AFS-W4-03, AFS-W4-04, AFS-W5-11, AFS-W6-12, AFS-W7-23, AFS-W8-02, AFS-W8-06 |
| N2 | Every ladder SHA is an ancestor of `development`; `git diff G2 R` docs only; held paths at FCS and product tree at M3 equal G2; after M3 only the EBH-7 allowlist applies, `executable_identity_violations(M3, HEAD)` empty; baseline JSON only through OD-AF-17 A. | AFS-W3G-01, AFS-W3G-02, AFS-W3G-07, AFS-W4-03, AFS-W4-04, AFS-W6-09, AFS-W6-11, AFS-W7-23, AFS-W8-02 |
| N3 | Predecessors CLOSED with RM@499 independence: SKILL-X, TOOL-LIFE-X, DIST-SCALE-X (scoped envelope), EBH-7 (independent B6 at M3), ROADMAP-REPLAY-X (counter 0, independent), DUP-X, EVOL-X, ENT-AUDIT-X, MCP-SERVER-X, PDC-X. | AFS-W6-03, AFS-W6-04, AFS-W6-06, AFS-W6-08, AFS-W6-11, AFS-W6-13 |
| N4 | FRZ architecture-scoped OPEN = 0 and BLOCKED = 0; all TEN rows PASS; only Path B rows OPEN; counters 225/26. | AFS-W5-09, AFS-W7-05..AFS-W7-21, AFS-W8-03 |
| N5 | VBN sections 2.1–2.7 plus the SQLite annex accepted independently at M3 (7 verdicts). | AFS-W5-10, AFS-W7-04 |
| N6 | ECAP section 2.C PASS at M3; FREEZE exit 0; BLOCKER = 0, unclassified = 0, expired debt = 0. | AFS-W3G-06, AFS-W5-09, AFS-W7-02, AFS-W7-03 |
| N7 | EDER frozen: PARTIAL = 0, DEFERRED disposed, every N/A evidenced; residual qualification accepted. | AFS-W2-03, AFS-W7-10 |
| N8 | Manifests frozen and drift-gated. | AFS-W3G-05, AFS-W5-08 |
| N9 | IIAC IN_FORCE bound to G2 (IIAC-GOV-1 PASS); validators exit 0; `_CLOSURE` lint clean. | AFS-W2-06, AFS-W4-02 |
| N10 | Required checks LIVE on `main` (section 1.8, AF-SPEC-C3): activation observed, negative trial blocked, positive trial accepted, PT-AUD-ENFA PASS; programmatic enforcement on `development` proven. | AFS-W2-10, AFS-W2-11, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04 |
| N11 | Post-freeze policy active and verified (PFP-VERIFY). | AFS-W5-07, AFS-W8-01 |
| N12 | OD-ARCH-FREEZE-01, OD-AF-15 and OD-AF-16b recorded. | AFS-W8-02, AFS-W8-05 |
| N13 | Post-publication consistency check at FORMAL_CLOSURE_PUBLICATION (`continuation/w8/W8_N13_TERMINAL_PREP.md`). | AFS-W8-08 |

---

## Part V – Reuse as a template

This document's structure is the template for the delivery specifications of Enterprise Campaign, Intergrax Intelligence and Adaptive Harness. A derived specification keeps:

1. Part I sections 1.1–1.11 (purpose, goal, scope table, registers, exclusions, invariants, ladder or equivalent milestone chain, definitions, contract classes, verification classes, task template);
2. Part II stages with entry/exit criteria and SDD task blocks using the ten fields of 1.11; parametric tasks only for structurally identical instances, with a per-instance table;
3. Part III dependencies and return rules;
4. Part IV final acceptance criteria, each mapped to satisfying tasks;
5. Appendix A requirement→task mapping covering 100% of the source requirements, plus Appendix B legacy-ID mapping;
6. state-freedom (status lives in registers) and independence from any execution tooling.

---

## Appendix A – FRZ requirement → task mapping (225 rows, 26 families)

Generated from [`ARCH_FREEZE_REQUIREMENT_TRACE.md`](../qualification/ARCH_FREEZE_REQUIREMENT_TRACE.md) (semantic owner, remediation task, closing nodes) and `rw_plan.v1.json` (row-level remediation). "Baseline status" is the checklist status at the spec baseline and is informative only. Every row is additionally covered by AFS-W5-09 (recount), AFS-W7-21 (counters) and AFS-W8-08 (terminal check).

| FRZ ID | Baseline status | Requirement | Semantic owner | AFS tasks | Exclusion |
|---|---|---|---|---|---|
| FRZ-BND-01 | OPEN | Layer boundaries | EBH-2*, EBH-3, EBH-4 | AFS-W3-01, AFS-W3G-05, AFS-W3G-09, AFS-W5-08, AFS-W7-08 |  |
| FRZ-BND-02 | OPEN | Layer boundaries | EBH-2*, EBH-3, EBH-4 | AFS-W3-01, AFS-W3G-05, AFS-W3G-09, AFS-W5-08, AFS-W7-08 |  |
| FRZ-BND-03 | OPEN | Layer boundaries | EBH-2*, EBH-3, EBH-4 | AFS-W2-04, AFS-W3-01, AFS-W3G-05, AFS-W3G-09, AFS-W5-08, AFS-W7-08 |  |
| FRZ-BND-04 | OPEN | Layer boundaries | EBH-2*, EBH-3, EBH-4 | AFS-W3-01, AFS-W3G-05, AFS-W3G-09, AFS-W5-08, AFS-W7-08 |  |
| FRZ-BND-05 | OPEN | Layer boundaries | EBH-2*, EBH-3, EBH-4 | AFS-W3-01, AFS-W3-02, AFS-W3G-05, AFS-W3G-09, AFS-W5-08, AFS-W7-08 |  |
| FRZ-BND-06 | OPEN | Layer boundaries | EBH-2*, EBH-3, EBH-4 | AFS-W3-01, AFS-W3-07, AFS-W3-24, AFS-W3G-05, AFS-W3G-09, AFS-W5-08, AFS-W7-08 |  |
| FRZ-OWN-01 | OPEN | Ownership | EBH-2*, EBH-3 | AFS-W3-02, AFS-W3-20, AFS-W6-04, AFS-W7-13 |  |
| FRZ-OWN-02 | OPEN | Ownership | EBH-2*, EBH-3 | AFS-W3-02, AFS-W3-07, AFS-W3-20, AFS-W6-04, AFS-W7-13 |  |
| FRZ-OWN-03 | OPEN | Ownership | EBH-2*, EBH-3 | AFS-W3-02, AFS-W3-20, AFS-W6-04, AFS-W7-13 |  |
| FRZ-OWN-04 | OPEN | Ownership | EBH-2*, EBH-3 | AFS-W3-02, AFS-W3-20, AFS-W6-04, AFS-W7-13 |  |
| FRZ-OWN-05 | OPEN | Ownership | EBH-2*, EBH-3 | AFS-W3-02, AFS-W3-20, AFS-W6-04, AFS-W7-13 |  |
| FRZ-CTR-01 | OPEN | Contracts / abstraction | EBH-2*, EBH-3, EBH-4 | AFS-W3-10, AFS-W3-20, AFS-W3G-05, AFS-W5-08, AFS-W7-09 |  |
| FRZ-CTR-02 | OPEN | Contracts / abstraction | EBH-2*, EBH-3, EBH-4, **EBH-5**, **EBH-6** | AFS-W3-10, AFS-W3-20, AFS-W3G-05, AFS-W5-08, AFS-W7-09 |  |
| FRZ-CTR-03 | OPEN | Contracts / abstraction | EBH-2*, EBH-3, EBH-4 | AFS-W3-10, AFS-W3-20, AFS-W3G-05, AFS-W5-08, AFS-W7-09 |  |
| FRZ-CTR-04 | OPEN | Contracts / abstraction | EBH-2*, EBH-3, EBH-4 | AFS-W3-10, AFS-W3-20, AFS-W3G-05, AFS-W5-08, AFS-W7-09 |  |
| FRZ-CTR-05 | OPEN | Contracts / abstraction | EBH-2*, EBH-3, EBH-4 | AFS-W3-10, AFS-W3-20, AFS-W3G-05, AFS-W5-08, AFS-W7-09 |  |
| FRZ-CTR-06 | OPEN | Contracts / abstraction | EBH-2*, EBH-3, EBH-4, **EBH-5**, **EBH-6** | AFS-W3-10, AFS-W3-20, AFS-W3G-05, AFS-W5-08, AFS-W7-09 |  |
| FRZ-TYP-01 | OPEN | Strong typing | EBH-2* | AFS-W2-04, AFS-W3-17, AFS-W7-20 |  |
| FRZ-TYP-02 | OPEN | Strong typing | EBH-2* | AFS-W2-04, AFS-W3-17, AFS-W7-20 |  |
| FRZ-TYP-03 | OPEN | Strong typing | EBH-2* | AFS-W2-04, AFS-W3-17, AFS-W7-20 |  |
| FRZ-TYP-04 | OPEN | Strong typing | EBH-2* | AFS-W2-04, AFS-W3-17, AFS-W7-20 |  |
| FRZ-TYP-05 | OPEN | Strong typing | EBH-2* | AFS-W2-04, AFS-W3-16, AFS-W3-17, AFS-W3-24, AFS-W7-20 |  |
| FRZ-TYP-06 | OPEN | Strong typing | EBH-2* | AFS-W2-04, AFS-W3-17, AFS-W7-20 |  |
| FRZ-PLG-01 | OPEN | Pluginability | EBH-2*, EBH-5 | AFS-W3-07, AFS-W3-13, AFS-W3-20, AFS-W7-14 |  |
| FRZ-PLG-02 | OPEN | Pluginability | EBH-2*, EBH-5 | AFS-W3-07, AFS-W3-13, AFS-W3-20, AFS-W7-14 | X-3 |
| FRZ-PLG-03 | OPEN | Pluginability | EBH-2*, EBH-5 | AFS-W3-13, AFS-W3-20, AFS-W7-14 |  |
| FRZ-PLG-04 | OPEN | Pluginability | EBH-2*, EBH-5 | AFS-W3-13, AFS-W3-20, AFS-W7-14 |  |
| FRZ-PLG-05 | OPEN | Pluginability | EBH-2*, EBH-5 | AFS-W3-03, AFS-W3-13, AFS-W3-20, AFS-W3-24, AFS-W7-14 |  |
| FRZ-PLG-06 | OPEN | Pluginability | EBH-2*, EBH-5 | AFS-W3-07, AFS-W3-13, AFS-W3-20, AFS-W7-14 |  |
| FRZ-PLG-07 | OPEN | Pluginability | EBH-2*, EBH-5 | AFS-W3-07, AFS-W3-13, AFS-W3-20, AFS-W7-14 |  |
| FRZ-PLG-08 | OPEN | Pluginability | EBH-2*, EBH-5 | AFS-W3-13, AFS-W3-20, AFS-W7-14 |  |
| FRZ-RPL-01 | OPEN | Replaceability | **EBH-5** (primary), **EBH-7** (convergence) | AFS-W5-10, AFS-W7-04, AFS-W7-18 |  |
| FRZ-RPL-02 | OPEN | Replaceability | **EBH-5** (primary), **EBH-7** | AFS-W5-10, AFS-W7-04, AFS-W7-18 |  |
| FRZ-RPL-03 | OPEN | Replaceability | **EBH-5** (primary), **EBH-7** | AFS-W5-10, AFS-W7-04, AFS-W7-18 |  |
| FRZ-RPL-04 | OPEN | Replaceability | **EBH-5** (primary), **EBH-7** | AFS-W3-17, AFS-W5-10, AFS-W7-04, AFS-W7-18 |  |
| FRZ-EXE-01 | PASS | Execution | HARNESS-*, EBH-4, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-EXE-02 | PASS | Execution | HARNESS-*, EBH-4, GOV-X1, GOV-X2 | AFS-W3-03, AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-EXE-03 | PASS | Execution | HARNESS-*, EBH-4, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-EXE-04 | PASS | Execution | HARNESS-*, EBH-4, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-EXE-05 | PASS | Execution | HARNESS-*, EBH-4, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-EXE-06 | PASS | Execution | HARNESS-*, EBH-4, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-EXE-07 | PASS | Execution | HARNESS-*, EBH-4, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-01 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-02 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-03 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-04 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-05 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-06 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-07 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-08 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-09 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-GOV-10 | PASS | Governance | HARNESS-*, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-OBS-01 | OPEN | Observability / diagnostics | HARNESS-*, TRACE-X, CTRL-X, **EBH-5**, **EBH-6** | AFS-W3-14, AFS-W6-05, AFS-W7-12 |  |
| FRZ-OBS-02 | OPEN | Observability / diagnostics | HARNESS-*, TRACE-X, CTRL-X, **EBH-5**, **EBH-6** | AFS-W3-14, AFS-W6-05, AFS-W7-12 |  |
| FRZ-OBS-03 | OPEN | Observability / diagnostics | HARNESS-*, TRACE-X, CTRL-X, **EBH-5**, **EBH-6** | AFS-W3-14, AFS-W6-05, AFS-W7-12 |  |
| FRZ-OBS-04 | OPEN | Observability / diagnostics | HARNESS-*, TRACE-X, CTRL-X, **EBH-5**, **EBH-6** | AFS-W3-14, AFS-W6-05, AFS-W7-12 |  |
| FRZ-OBS-05 | OPEN | Observability / diagnostics | HARNESS-*, TRACE-X, CTRL-X, **EBH-5**, **EBH-6** | AFS-W3-14, AFS-W6-05, AFS-W7-12 |  |
| FRZ-OBS-06 | OPEN | Observability / diagnostics | HARNESS-*, TRACE-X, CTRL-X, **EBH-5**, **EBH-6** | AFS-W3-14, AFS-W6-05, AFS-W7-12 |  |
| FRZ-OBS-07 | OPEN | Observability / diagnostics | HARNESS-*, TRACE-X, CTRL-X, **EBH-5**, **EBH-6** | AFS-W3-14, AFS-W6-05, AFS-W7-12 |  |
| FRZ-TRC-01 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-02 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-03 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-04 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-05 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-06 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-07 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-08 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-09 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-10 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-11 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-TRC-12 | PASS | Traceability | TRACE-X, GOV-X1, GOV-X2 | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-STA-01 | PASS | Persistence / state | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-STA-02 | PASS | Persistence / state | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-STA-03 | PASS | Persistence / state | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-STA-04 | PASS | Persistence / state | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-STA-05 | PASS | Persistence / state | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-STA-06 | PASS | Persistence / state | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-STA-07 | PASS | Persistence / state | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-STA-08 | PASS | Persistence / state | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-01 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-02 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-03 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-04 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-05 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-06 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-07 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-08 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-09 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-REC-10 | PASS | Recovery / durability | STATE-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CMP-01 | PASS | Compatibility / evolution | COMPAT-X | AFS-W2-05, AFS-W7-07 |  |
| FRZ-CMP-02 | PASS | Compatibility / evolution | COMPAT-X | AFS-W2-05, AFS-W7-07 |  |
| FRZ-CMP-03 | PASS | Compatibility / evolution | COMPAT-X | AFS-W2-05, AFS-W7-07 |  |
| FRZ-CMP-04 | PASS | Compatibility / evolution | COMPAT-X | AFS-W2-05, AFS-W7-07 |  |
| FRZ-CMP-05 | PASS | Compatibility / evolution | COMPAT-X | AFS-W2-05, AFS-W7-07 |  |
| FRZ-CMP-06 | PASS | Compatibility / evolution | COMPAT-X | AFS-W2-05, AFS-W7-07 |  |
| FRZ-CMP-07 | PASS | Compatibility / evolution | COMPAT-X | AFS-W2-05, AFS-W7-07 |  |
| FRZ-CMP-08 | PASS | Compatibility / evolution | COMPAT-X | AFS-W2-05, AFS-W7-07 |  |
| FRZ-CFG-01 | PASS | Configuration / provider activation | CONFIG-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CFG-02 | PASS | Configuration / provider activation | CONFIG-X | AFS-W3-05, AFS-W3-06, AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CFG-03 | PASS | Configuration / provider activation | CONFIG-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CFG-04 | PASS | Configuration / provider activation | CONFIG-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CFG-05 | PASS | Configuration / provider activation | CONFIG-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CFG-06 | PASS | Configuration / provider activation | CONFIG-X | AFS-W3-05, AFS-W3-06, AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CFG-07 | PASS | Configuration / provider activation | CONFIG-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CFG-08 | PASS | Configuration / provider activation | CONFIG-X (historical PASS), QUAL-X, **EBH-5** (RPL-G / current-HEAD gates), **ENT-AUDIT-X** | AFS-W3-06, AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-SEC-01 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-SEC-02 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 |  |
| FRZ-SEC-03 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 |  |
| FRZ-SEC-04 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-05, AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 | X-1 (live part) |
| FRZ-SEC-05 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 | X-2 (NOT_CLAIMED part) |
| FRZ-SEC-06 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 | X-2 (NOT_CLAIMED part) |
| FRZ-SEC-07 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 |  |
| FRZ-SEC-08 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 |  |
| FRZ-SEC-09 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-SEC-10 | OPEN | Security / isolation | CTRL-X, PROD-Q | AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18, AFS-W7-19 |  |
| FRZ-REL-01 | OPEN | Reliability | CTRL-X, **TOOL-LIFE-X**, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 |  |
| FRZ-REL-02 | OPEN | Reliability | CTRL-X, **TOOL-LIFE-X**, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 |  |
| FRZ-REL-03 | OPEN | Reliability | CTRL-X, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-REL-04 | OPEN | Reliability | CTRL-X, **TOOL-LIFE-X**, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 |  |
| FRZ-REL-05 | OPEN | Reliability | CTRL-X, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-REL-06 | OPEN | Reliability | CTRL-X, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 |  |
| FRZ-REL-07 | OPEN | Reliability | CTRL-X, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 |  |
| FRZ-REL-08 | OPEN | Reliability | HARNESS-W4, CTRL-X, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-REL-09 | OPEN | Reliability | HARNESS-W4, CTRL-X, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-REL-10 | OPEN | Reliability | HARNESS-W4, CTRL-X, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-REL-11 | OPEN | Reliability | HARNESS-W4, CTRL-X, PROD-Q | AFS-W3-04, AFS-W3-10, AFS-W3-11, AFS-W7-17 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-CTL-01 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-02 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-03 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-04 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-05 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-06 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-07 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-08 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-09 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-10 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-11 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-CTL-12 | PASS | Cross-cutting control planes | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-PRD-01 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 | X-1 |
| FRZ-PRD-02 | OPEN | Production qualification | PROD-Q, **EBH-5** (replaceability matrix), **EBH-6** (hardcoding register) | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 | X-1 |
| FRZ-PRD-03 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 | X-1 (live part) |
| FRZ-PRD-04 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-PRD-05 | OPEN | Production qualification | PROD-Q | AFS-W3-02, AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 |  |
| FRZ-PRD-06 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 |  |
| FRZ-PRD-07 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 |  |
| FRZ-PRD-08 | OPEN | Production qualification | PROD-Q, **EBH-5**, **EBH-6**, **DUP-X** | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W3-07, AFS-W5-04, AFS-W7-15 | X-1 (live part) |
| FRZ-PRD-09 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 |  |
| FRZ-PRD-10 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 |  |
| FRZ-PRD-11 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-PRD-12 | OPEN | Production qualification | PROD-Q | AFS-W3-03, AFS-W3-04, AFS-W3-05, AFS-W5-04, AFS-W7-15 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-REG-01 | OPEN | Regression / qualification infrastructure | QUAL-X | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-REG-02 | OPEN | Regression / qualification infrastructure | QUAL-X, **EBH-5** (RPL-G vendor-coupling gates) | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-REG-03 | OPEN | Regression / qualification infrastructure | QUAL-X | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-REG-04 | OPEN | Regression / qualification infrastructure | QUAL-X | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-REG-05 | OPEN | Regression / qualification infrastructure | QUAL-X | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-REG-06 | OPEN | Regression / qualification infrastructure | QUAL-X | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-REG-07 | OPEN | Regression / qualification infrastructure | QUAL-X | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-REG-08 | OPEN | Regression / qualification infrastructure | QUAL-X | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 | X-1 (live sub-row B, OD-AF-27) |
| FRZ-REG-09 | OPEN | Regression / qualification infrastructure | QUAL-X | AFS-W2-05, AFS-W2-07, AFS-W3-14, AFS-W3-24, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-REG-10 | OPEN | Regression / qualification infrastructure | QUAL-X, **QUAL-X-P5** | AFS-W2-05, AFS-W2-07, AFS-W4E-03, AFS-W7-16 |  |
| FRZ-EVOL-01 | PASS - SCOPED | Enterprise evolvability / change safety | **EVOL-X** | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-02 | PASS | Enterprise evolvability / change safety | **EVOL-X** | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-03 | PASS | Enterprise evolvability / change safety | **EVOL-X** | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-04 | PASS | Enterprise evolvability / change safety | **EVOL-X**, COMPAT-X (policy) | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-05 | PASS | Enterprise evolvability / change safety | **EVOL-X** | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-06 | PASS - SCOPED | Enterprise evolvability / change safety | **EVOL-X**, QUAL-X (infra) | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-07 | PASS (EVOL-X SCOPED) | Enterprise evolvability / change safety | **EVOL-X**, PROD-Q (supporting) | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-08 | PASS - SCOPED | Enterprise evolvability / change safety | **EVOL-X**, ENT-AUDIT-X (continuous) | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-09 | PASS - SCOPED | Enterprise evolvability / change safety | **EVOL-X**, **EBH-5** (stage owner — not the `FRZ-PLG-*` family token) | AFS-W2-06, AFS-W7-05 |  |
| FRZ-EVOL-10 | PASS - SCOPED | Enterprise evolvability / change safety | **EVOL-X**, ENT-AUDIT-X | AFS-W2-06, AFS-W7-05 |  |
| FRZ-HRN-01 | PASS | Harness / Top-Tier | HARNESS-FINAL | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-HRN-02 | PASS | Harness / Top-Tier | HARNESS-FINAL | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-HRN-03 | PASS | Harness / Top-Tier | HARNESS-FINAL | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-HRN-04 | PASS | Harness / Top-Tier | HARNESS-FINAL | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-HRN-05 | PASS | Harness / Top-Tier | HARNESS-FINAL | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-HRN-06 | PASS | Harness / Top-Tier | HARNESS-FINAL | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-HRN-07 | PASS | Harness / Top-Tier | HARNESS-FINAL | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-HRN-08 | PASS | Harness / Top-Tier | HARNESS-FINAL | AFS-W6-05, AFS-W6-07, AFS-W7-02, AFS-W7-05 |  |
| FRZ-DOC-01 | OPEN | Documentation / canon | EBH-6, ARCH-FREEZE | AFS-W2-02, AFS-W3G-05, AFS-W5-08, AFS-W7-11 |  |
| FRZ-DOC-02 | OPEN | Documentation / canon | EBH-6, ARCH-FREEZE | AFS-W2-02, AFS-W3G-05, AFS-W5-08, AFS-W7-11 |  |
| FRZ-DOC-03 | OPEN | Documentation / canon | EBH-6, ARCH-FREEZE | AFS-W2-02, AFS-W3G-05, AFS-W5-08, AFS-W7-11 |  |
| FRZ-DOC-04 | OPEN | Documentation / canon | EBH-6, ARCH-FREEZE | AFS-W2-02, AFS-W3G-05, AFS-W5-08, AFS-W7-11 |  |
| FRZ-DOC-05 | OPEN | Documentation / canon | EBH-6, ARCH-FREEZE | AFS-W2-02, AFS-W3G-05, AFS-W5-08, AFS-W7-11 |  |
| FRZ-DOC-06 | OPEN | Documentation / canon | EBH-6, ARCH-FREEZE | AFS-W2-02, AFS-W3G-05, AFS-W5-08, AFS-W7-11 |  |
| FRZ-DEBT-01 | OPEN | Architecture debt | ARCH-FREEZE | AFS-W2-03, AFS-W7-10 |  |
| FRZ-DEBT-02 | OPEN | Architecture debt | ARCH-FREEZE | AFS-W2-03, AFS-W3-15, AFS-W7-10 |  |
| FRZ-DEBT-03 | OPEN | Architecture debt | ARCH-FREEZE | AFS-W2-03, AFS-W3-15, AFS-W3-24, AFS-W7-10 |  |
| FRZ-DEBT-04 | OPEN | Architecture debt | ARCH-FREEZE | AFS-W2-03, AFS-W3-14, AFS-W3-24, AFS-W7-10 |  |
| FRZ-DEBT-05 | OPEN | Architecture debt | ARCH-FREEZE | AFS-W2-03, AFS-W7-10 |  |
| FRZ-DEBT-06 | OPEN | Architecture debt | ARCH-FREEZE | AFS-W2-03, AFS-W7-10 |  |
| FRZ-FRZ-01 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-02 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-03 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-04 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-05 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-06 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-07 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-08 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-09 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-10 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-01, AFS-W3G-02, AFS-W3G-05, AFS-W5-07, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-01, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-11 | PASS - SCOPED | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-12 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-FRZ-13 | OPEN | Freeze mechanics | ARCH-FREEZE | AFS-W3G-05, AFS-W5-08, AFS-W7-01, AFS-W7-05, AFS-W8-03, AFS-W8-04, AFS-W8-05 |  |
| FRZ-AUD-01 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-02 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-03 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-04 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-05 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-06 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-07 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-08 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-09 | PASS | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-AUD-10 | PASS - COMPENSATING (SCOPED) | Continuous enterprise audit | ENT-AUDIT-X | AFS-W2-10, AFS-W4E-01, AFS-W4E-03, AFS-W4E-04, AFS-W7-05 |  |
| FRZ-TEN-01 | PASS | Tenant isolation | TENANT-X, EBH-7 | AFS-W3-07, AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-02 | PASS | Tenant isolation | TENANT-X, TRACE-X | AFS-W2-09, AFS-W3-19, AFS-W3-24, AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-03 | PASS | Tenant isolation | TENANT-X, GOV-X2, EBH-4 | AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-04 | PASS | Tenant isolation | TENANT-X, STATE-X | AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-05 | PASS | Tenant isolation | TENANT-X, CONFIG-X | AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-06 | PASS | Tenant isolation | TENANT-X, PROD-Q, CONFIG-X | AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-07 | PASS | Tenant isolation | TENANT-X, TRACE-X | AFS-W2-09, AFS-W3-19, AFS-W3-24, AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-08 | PASS | Tenant isolation | TENANT-X, STATE-X | AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-09 | PASS | Tenant isolation | TENANT-X, GOV-X2 | AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-10 | PASS | Tenant isolation | TENANT-X | AFS-W3-18, AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-11 | PASS | Tenant isolation | TENANT-X, EBH-5 | AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |
| FRZ-TEN-12 | PASS | Tenant isolation | TENANT-X, QUAL-X, EBH-7 | AFS-W5-01, AFS-W6-06, AFS-W7-06 |  |

Totals: 225 rows, 26 families, rows without task: 0.

## Appendix B – Legacy ID → AFS task

Legacy IDs from historical plans map to AFS tasks as follows (from the **Legacy refs** fields; trace closing nodes and remediation tasks included).

| Legacy ID | AFS task(s) |
|---|---|
| PT-AUD-ENFA | AFS-W4E-04 |
| PT-D01/D05/D07/D12 | AFS-W2-02 |
| PT-D02 | AFS-W2-03 |
| PT-D10 | AFS-W5-04 |
| PT-E02 | AFS-W2-07 |
| PT-FC1..FC3 | AFS-W3-03, AFS-W3-04, AFS-W3-05 |
| PT-FC2 | AFS-W3-04 |
| PT-G01 | AFS-W3G-09 |
| PT-G02 | AFS-W3-20 |
| PT-Q04 | AFS-W5-01 |
| PT-Q05 | AFS-W6-04 |
| PT-Q06 | AFS-W6-05 |
| PT-Q07 | AFS-W6-06 |
| PT-Q12 | AFS-W6-07 |
| PT-Q13 | AFS-W7-02 |
| PT-R01..R03 | AFS-W2-03 |
| PT-S01..S06 | AFS-W2-10, AFS-W4E-01, AFS-W4E-03 (PT-S05: AFS-W4E-02 WITHDRAWN) |
| T-IGX-053-H Part A / Part B | AFS-W3G-03 / AFS-W4E-02 (both WITHDRAWN, AF-SPEC-C1) |
| PT-S06 | AFS-W4E-03 |
| PT-VBN | AFS-W7-04 |
| PT-WA | AFS-W3-01 |
| PT-WB | AFS-W3-02 |
| PT-WF | AFS-W3-07 |
| T-AF2-MANIFESTS | AFS-W3G-05, AFS-W5-08 |
| T-AF2-RED-CLASSES | AFS-W2-05 |
| T-AF2-REQUAL-HIST-PASS | AFS-W7-05 |
| T-AF2-REQUAL-HIST-PASS (FRZ-11) | AFS-W7-05 |
| T-AF2-RW-GATES | AFS-W3-14 |
| T-AF2-RW-RECOVERY | AFS-W3-11 |
| T-AF2-RW-RUNTIME | AFS-W3-10 |
| T-AF2-RW-SUPPLY | AFS-W3-13 |
| T-AF2-RW-TENANT | AFS-W3-18 |
| T-AF2-RW-TRUST | AFS-W3-12 |
| T-AF2-RW-TYP | AFS-W3-17 |
| T-AF2-TYP-MEASURE | AFS-W2-04 |
| T-AF2-VBN-DOSSIER | AFS-W5-10 |
| T-AF2-W8-INDEP-CONFIRM (01/02/09/10/13) | AFS-W8-03 |
| T-B2-BND03-RECONCILE | AFS-W2-04, AFS-W3-01 |
| T-B2-DEBT | AFS-W2-03 |
| T-B2-VBN | AFS-W5-10 |
| T-B3-DOC | AFS-W2-02 |
| T-B5-EVOL-FRZ | AFS-W2-06, AFS-W7-05 |
| T-B6-FRZ-AUD | AFS-W4E-04, AFS-W7-05 |
| T-B7-CMP-REVAL | AFS-W7-07 |
| T-B7-FRZ-FRZ | AFS-W8-04 |
| T-B7-LOCK | AFS-W7-01 |
| T-B7-PROMOTE-BND | AFS-W7-08 |
| T-B7-PROMOTE-CTR | AFS-W7-09 |
| T-B7-PROMOTE-DEBT | AFS-W7-10 |
| T-B7-PROMOTE-DOC | AFS-W7-11 |
| T-B7-PROMOTE-OBS | AFS-W7-12 |
| T-B7-PROMOTE-OWN | AFS-W7-13 |
| T-B7-PROMOTE-PLG | AFS-W7-14 |
| T-B7-PROMOTE-PRD | AFS-W7-15 |
| T-B7-PROMOTE-REG | AFS-W7-16 |
| T-B7-PROMOTE-REL | AFS-W7-17 |
| T-B7-PROMOTE-RPL | AFS-W7-18 |
| T-B7-PROMOTE-SEC | AFS-W7-19 |
| T-B7-PROMOTE-TYP | AFS-W7-20 |
| T-B7-TEN-REVAL | AFS-W7-06 |
| T-PATHB-EXCL | AFS-W5-04 |
