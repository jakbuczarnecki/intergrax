# INTEGRAX SDD — Autonomous Delivery Implementation Roadmap

**Document ID:** SDD-ROADMAP-001  
**Revision:** 2.0-R2  
**Status:** CANONICAL IMPLEMENTATION ROADMAP — DESIGN ACCEPTED; EXECUTION SUBJECT TO APPLICABLE AUTHORITY  
**Established:** 2026-12-02  
**Architecture:** [SDD Autonomous Delivery Architecture](../architecture/SDD_AUTONOMOUS_DELIVERY_ARCHITECTURE.md)  
**Observed reference:** development @ `e4afbac9693cdf584b4f8a7d098865d57d7d20a5` / tree `616e9f8f7df3d98edb10f2bb77a805a1cd215cfa`.  
**Integration target:** development; isolated local worktrees; different remote routes only when specifically authorized.  
**Current operational protocol:** File Exchange v1.4.2 until authorized successor activation.

---

## 1. Program objective and use

Restore the ability to autonomously deliver, prove, publish and accept real software capabilities across INTEGRAX's four roadmaps, while reducing the operator's routine work and preventing another cycle of developing SDD instead of delivering INTEGRAX.

This is the canonical implementation work breakdown for the recovery design v2.0-R1, with the targeted v2.0-R2 outcome and efficiency clarifications. It supersedes the proposed DR-00–DR-08 sequence and incorporates twelve RCV packages plus the seven targeted corrections. It is not an approved implementation ticket or authorization to change policy, hooks, CI, branch protection, credentials or domain write sets. Existing binding authority, role separation, independent qualification and frozen-path rules apply. Prepare one precise prospective recovery mandate for necessary authorized scopes; resolve material decisions through proper owner. Do not ask for routine consent already provided.

Use this roadmap as canonical source of recovery outcomes, dependency order, tests, current status and historical evolution. Each assignment must cite applicable RCV and F identifiers, architecture invariants, authorized write set, concrete commands/oracles, evidence and acceptance authority. Use existing SPEC/REPORT transport and DevOS process. Do not turn each row into a separate session or document when coherent grouping is more efficient. Do not reopen full architectural review unless a demonstrated defect requires material decision.

### 1.1 Initial status and measurement

| Measure | Initial recorded state |
|---|---|
| Recovery packages accepted | 0 / 12 |
| Recovery waves accepted | 0 / 6 |
| Real product qualification outcomes accepted under this program | 0 / 4 |
| Target A5 qualification | NOT VERIFIED |
| First action | F1 / RCV-00, including RCV-10 feasibility probe |

These are program initiation counters, not a claim that existing product work is absent. Prior partial implementations and valid evidence must be recovered. Historical 21-commit window, five product commits, three roadmaps with runtime changes, 0/4 with formal closure growth, 21 Governance Fast failures and 10 EVOL-X B4 failures are documented in architecture. Refresh actual remote and local state at execution start; do not reuse historical counts as current truth.

| Package state | Meaning |
|---|---|
| OPEN | Target defined, acceptance not established |
| IN_PROGRESS | Actual authorized work underway; evidence identified |
| BLOCKED | Real unresolved prerequisite with owner and resume predicate |
| ACCEPTED | All package exit conditions satisfied and independently accepted under applicable authority |

Update status only with actual evidence and authorized record changes. Wave closes only when required exit gate holds; preparation/diagnosis for later wave may overlap without prematurely claiming closure. Progress reported every iteration, including zero delta. Count accepted packages and accepted real requirements separately; documentation-only publication is not delivery.

## 2. Accepted design corrections and implementation strategy

| Correction | Mandatory binding |
|---|---|
| K01 Early product pilot | F3 includes real product attempt; F4 obtains first full acceptance with all mandatory gates |
| K02 A5 feasibility early | F1/F2 actual launcher and result/resume probe; full dispatch in F5 |
| K03 IIAC and ARCH-FREEZE | RCV-06A/B/C; G2 → PT-Q02 → PT-Q03 → RB-2 → FCS constraints; final activation after last material change |
| K04 Trusted bootstrap | Prior trusted guard remains authoritative; candidate tested independently; coordinated authorized activation; no self-authorization |
| K05 Finalization queue | Minimal exclusion/fencing exists before F3 product publication; F5 proves robust multi-task recovery and concurrency |
| K06 Post-CI recovery | RCV-05 names real acceptance records, handles red/cancelled CI and safe corrective delivery |
| K07 Economics | Measure comparable delivery throughput, time and cost; avoid process expansion without demonstrated benefit |

RCV-02–RCV-05 are one integrated delivery-core compatibility unit. Independently testable changes allowed; activate as coherent release. First product pilot starts once minimum usable contract qualified and lawfully available; if mandatory global controls still block publication/acceptance, perform authorized isolated implementation and verification only. No pilot may bypass required gates. RCV-06 analysis starts early; material policy correction, independent Session B and activation occur at appropriate authorized points. Final activation follows any subsequent material changes. A5 feasibility is not a prerequisite to make useful progress on safe bounded A1-A4 work; if no automatic launch/resume route is possible, record limitation and resolve before claiming full A5.

```mermaid
flowchart TB
    F1["F1: baseline, authority and A5 feasibility"] --> F2["F2: runtime recovery and IIAC design"]
    F2 --> F3["F3: integrated delivery core + early real pilot"]
    F3 --> F4["F4: required CI and first accepted capability"]
    F4 --> F5["F5: settle debt, automate handoff, prove concurrency"]
    F5 --> F6["F6: final qualification of four roadmaps"]
    F3 -. "Concrete pilot defect" .-> F3
    F2 -. "IIAC design and dependency work" .-> F4
    F5 -. "Material change: renew qualification if required" .-> F6
```

| Wave | Packages | Exit milestone | Initial state |
|---|---|---|---|
| F1 | RCV-00 + RCV-10 feasibility | M1a baseline, authority and actual host capability facts | OPEN — NEXT |
| F2 | RCV-01 + RCV-06A | M1 stable qualified runtime and cert design resolution | OPEN |
| F3 | RCV-02/03/04/05 + early RCV-07 | M2 trusted core + empirical real product trial | OPEN |
| F4 | RCV-06B + RCV-07/08 | M3 first fully accepted real capability | OPEN |
| F5 | RCV-09/10 + RCV-06C if required | M4 debt settled, consecutive automated deliveries and valid final policy | OPEN |
| F6 | RCV-11 | M5 four accepted capabilities and end-to-end negative tests | OPEN |

### 2.1 R2 targeted corrections — delivery focus, not a new implementation wave

| Correction | Existing package binding | Required observable outcome |
|---|---|---|
| C01 Product Delivery First | RCV-07, RCV-08, RCV-11 / INV-19 | SPEC and review centered on a coherent business capability; actual accepted behavior drives progress; no process-only work unless justified by a named delivery, security or reliability need |
| C02 Minimal Agent Cognitive Overhead | RCV-01–05, RCV-07–08 / INV-20–21 | Reuse existing deterministic checks and runtime helpers; compact task context and actionable result/error with owner and next step; no repeated model reconstruction of routine procedures; full evidence retained |
| C03 Operational Efficiency Qualification | RCV-08, RCV-11 / INV-22 | Assess real consecutive delivery using section 13.1; measure throughput, cost and procedural overhead without inventing results |
| C04 Lean-first Is Transitional | RCV-10, RCV-11 / INV-23 | Retain full A5 and four-roadmap qualification as canonical target; bounded lean delivery is a valid intermediate milestone, not final target completion |

Keep F1–F6 and all RCV IDs. Reuse W1/W2 work already delivered; continue W3 and existing authorized tasks. Apply the interface clarifications when completing the relevant already-authorized components; defer additional scope to a properly approved continuation. The approved [T-IGX-100-A plan](../../../../governance/tickets/plans/PLAN_T-IGX-100-A.md), including D0-1, D0-3 and its digest, is not amended by this document. Its lean scope can be accepted independently while target gaps remain open. No new implementation mandate, mandatory workflow engine, telemetry system or extra audit session is created here.

## 3. Canonical package register

| Package | Purpose | Depends on | Wave | Status |
|---|---|---|---|---|
| RCV-00 | Baseline, ownership and implementation authority | None | F1 | DONE (T-IGX-100-A lean plan approved; W0 baseline + acceptance-record map) |
| RCV-01 | Agent runtime and workspace recovery | 00 | F2 | IMPLEMENTED (W1: L0 budget LF count, surface pins, H2 indexing, cross-OS fixtures, uv fallback) |
| RCV-02 | Unified executable SPEC and authority contract | 00; runtime capability inputs | F3 | ACTIVATED @ 47c50fc84aa4 (`CONTRACT_1_5_ACTIVATION` set W2.6; legacy ancestry unchanged) |
| RCV-03 | Trusted evidence and independent verifier | 01, 02 | F3 | PARTIAL (W2.4 mandatory independent verifier receipt in 1.5 COMPLETE; E2 provenance reduced to CI + fresh-session replay per T-IGX-100-A D0-1) |
| RCV-04 | Shared trusted publication guard, parallel workspaces | 01, 02, 03 | F3/F5 | PARTIAL (W2.2 guard parity, pre-push ref-update range, trusted base checker, single-host finalization lock; T13 deferred to W4 under D0-3; multi-host arbiter out of scope) |
| RCV-05 | CI, report and acceptance lifecycle | 02, 03, 04 | F3 | IMPLEMENTED, CI NOT YET OBSERVED (W2.3 `File Exchange` workflow; W2.5 acceptance reconciler; T21 verified on first push) |
| RCV-06 | IIAC/EVOL-X continuous qualification recovery | 00; final activation after material changes | F2/F4/F5 | PARTIAL (W3.3 supplemental IIAC ACT-N11 activated d3fd18a6; policy IN_FORCE; product HEAD NOT_CERTIFIED per E-1; EVOL-X B4 residuals remain) |
| RCV-07 | Autonomous executor correction loop | usable core; all required acceptance gates for closure | F3/F4 | OPEN (W4 pilot EC-0006) |
| RCV-08 | Autonomous Coordinator and roadmap progress | 02–07 | F4 | OPEN (W4) |
| RCV-09 | Existing delivery debt settlement | 03–08 | F5 | OPEN (W5) |
| RCV-10 | Actual automated handoff and recovery | feasibility at F1; completion after 07/08 | F1/F5 | DEFERRED under approved lean plan (optional W6); full A5 target OPEN, continuation authority required |
| RCV-11 | End-to-end product qualification | 00–10; early pilot feeds final evidence | F3/F6 | REPLACED within lean plan by measured delivery (D0-1); canonical four-roadmap and operational qualification OPEN |

Dependencies describe acceptance, not prohibition on parallel read-only design or isolated preparations. For each package required test/evidence is exit condition; its ID traceable to acceptance matrix in section 10.

---

# 4. F1 — Recovery Foundation

## RCV-00 — Baseline Recovery & Implementation Authority

**Priority:** P0. **Architecture:** INV-02, 04, 14, 16, 17.  
**Outcome:** one verifiable baseline, preserved active work, one owner per shared blocker, explicit recovery authority and acceptance routes.

| Step | Executable instruction | Required evidence / success condition |
|---|---|---|
| F1.01 | Resolve current trusted development full SHA/tree, actual CI runs and failure IDs; compare historical run 46648709322 with 46693287469, 46699664720, 46818098802 and current relevant runs. | Pinned inventory; distinguish exact historical and additional failure cases and overlap; no assumed equivalence of runs |
| F1.02 | Recover current AF/EC/II/AHE tasks, actual published commits, local candidates, reports, active writers and worktrees. Preserve uncommitted/unpushed data and evidence. | Task/owner/status and verified remote/local distinction; local unavailable marked UNKNOWN; no destructive actions |
| F1.03 | Assign each shared failure to one central infrastructure owner, separate domain failures; identify affected publication/acceptance prerequisites. | Unique blocker ownership and measurable resume predicate; no redundant four-domain audits |
| F1.04 | Read T-IGX-099-A autonomy/resumption, domain approvals, governance registry, role constraints, exact approved plan digests and actual publication routes. | Authority matrix including protected changes, actual eligible publishers, current held-path state |
| F1.05 | Identify precise existing acceptance records for every roadmap; verify which role may update each. | Mapping below resolved to exact requirement IDs, update procedures and authorities; no fictitious register |
| F1.06 | Execute RCV-10 early feasibility probe from actual eligible host: launch one controlled read/test session, observe real output and route it back/resume Coordinator. | Actual invocation identity, result, notification/resume observation; if impossible record host/API gap, no A5 claim |
| F1.07 | Prepare minimal consolidated prospective recovery mandate, exact protected scope/write sets and trusted bootstrap path; obtain binding approvals as required. | Actual canonical approved authority for material changes before edits; no self-approval |
| F1.08 | Limit new dependent work until common blockers have owners; preserve safe independent authorized work. | No increase in uncontrolled debt; active writers reconciled |

### Canonical acceptance source discovery

These are starting points, not new register schemas or blanket permission to edit them. Resolve exact entries and role authority during F1.05.

| Domain | Starting source | Formal boundaries |
|---|---|---|
| ARCH-FREEZE | [RW_PLAN](../qualification/arch_freeze_program/RW_PLAN.md), [enterprise freeze acceptance checklist](../qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md), applicable ticket/decision and SHA ladder | FRZ/G6/IIAC closure per canonical owners |
| ENTERPRISE CAMPAIGN | [Enterprise Completion Roadmap](PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md), [EQO closure matrix](../qualification/enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md), T-IGX-098-C and related decisions | EQO criteria and formal enterprise closure remain separate |
| INTERGRAX INTELLIGENCE | [Intelligence plan](../../capabilities/plan/INTEGRAX_INTELLIGENCE.md), applicable master plan and authorized tickets | Package and wave closure, W1 admission conditions |
| ADAPTIVE HARNESS | [AHE roadmap](satellites/ADAPTIVE_HARNESS_EVOLUTION.md), T-IGX-093-D and applicable acceptance/ADAS records | W1-B01-D, formal wave closure and actual decision scope |

**Exit gate M1a:** inventory and baseline reproducible, existing work protected, owners and authority resolved for next implementation package, A5 feasibility result explicit. Failed feasibility probe is concrete A5 blocker to resolve, not evidence that launch works and not automatic reason to stop all safe independent implementation. No invented approval IDs or plan digest.

---

# 5. F2 — Runtime Recovery and Qualification Design

## RCV-01 — Agent Runtime & Workspace Recovery

**Priority:** P0. **Architecture:** INV-04, 06, 15, 16.  
**Outcome:** real executable/testable environments and consistent adapters, with six additional Governance Fast regressions eliminated.

### F2.01–F2.02 Configuration and portability fixes

| Work item | Known failure and concrete correction | Acceptance |
|---|---|---|
| F2.01a | Actual SSOT/generation drift. Reconcile agent-env sources, run real sync_agent_env.py, verify idempotence. | sync_agent_env.py --check PASS; second generation yields no diff |
| F2.01b | L0 over 8192 bytes; audit measured 8361 LF / 8420 CRLF. Normalize byte calculation in sync_agent_env.py and reduce duplicated text. | Existing L0 limit passes with LF and CRLF, essential rules retained |
| F2.01c | H2 checker expects coordination/ in .cursorignore despite intentional indexing-only exclusion. Correct check_cursor_token_setup.py to require indexing exclusion and permit explicit read. | H2 PASS; actual assigned SPEC read works without broad index |
| F2.01d | CLAUDE_SURFACE_PINS mismatch for shared core/agents. Reconcile actual intentional changes; update pins only with authorization and independent proof. Avoid entering .claude/worktrees during recursive checks. | Pin test and authorized surface qualification PASS; no unbounded scan |
| F2.01e/f | Two hard-coded Windows worktree fixtures fail on Linux. Use canonical layout and parameterize OS paths; preserve actual guard semantics. | Existing worktree cases and negative ownership tests pass on Windows and Linux |
| F2.02 | Regenerate eligible adapter surfaces consistently; check source ownership and tool/profile budgets. | All six specific regression cases removed, no newly introduced mandatory failure |

Relevant tests include test_agent_env_sync.py, test_claude_surface_unchanged.py, test_cursor_integration_guard.py, and checker for Cursor token setup. Do not merely loosen assertions/delete security checks to pass. Exact current test names and commands must be taken from actual repository before edits.

### F2.03 Workspace and locked environment

1. Inspect actual worktree registry, including reported historical 114 entries, live process ownership, unpushed refs, uncommitted/untracked files and fsmonitor symptoms. Back up or preserve active work and evidence before approved cleanup.
2. Remove only verified obsolete worktrees with no unpreserved data; do not blanket prune, force-remove or switch dirty main checkout. Restore clean reserved main checkout when safe.
3. Ensure own worktree/environment, approved uv.lock and extras, exact interpreter/import provenance and effective canonical hooks. Fix consistent uv discovery (including approved user-local fallback) in environment conformance if reproduced.
4. Exercise permitted setup on actual Windows and Linux profiles. Separate infrastructure provisioning from product dependency changes. Do not reinterpret older immutable SPEC restrictions.

**Acceptance:** owned separate worktrees, actual test commands execute from correct imports and .venv, canonical hook provenance preserved, no foreign checkout changes; failed provisioning gives exact blocker.

### F2.04 Independent runtime capability

- Cursor: qualify actual fresh-session launcher and read/test shell profile without product write/push rights; provide authorized read access to required CI/receipts, not blanket gh permission. Diagnose real trust/path/capability denial rather than disable sandbox.
- Codex: qualify separate native or authorized equivalent verifier without requiring cursor-agent installation; ensure actual read/test capability, no product publication.
- Claude Code and Antigravity: explicitly unsupported for autonomous publication until tested under their actual configuration; no broad adapter changes merely to claim universal support.
- Measure preflight launch, actual command/result, separate identity and denied write/push probes in safe fixtures; identify real runtime source of evidence.

**Exit gate M1:** six regressions pass, runtime and verifier actually execute required probes on qualified environments, ownership/environment checks pass, no bypass. Mark untested configurations explicitly. F2 closes after RCV-06A resolves certification design path, not after changing certification.

## RCV-06A — Early certification design (F2.05–F2.06)

**Priority:** P0. **Architecture:** INV-07, 13, 14.

Read actual IIAC-GOV-1 activation record, formal protocol and ACT-N11 consumers: iiac_activation_gate.py, verify_iiac_policy_activation.py, verify_iiac_role_separation.py, iiac_baseline_promotion.py, pdc_x_wbs.py, evol_x_closure_publication_preflight.py and EVOL_X_AUDITED_SCOPE. Inspect actual MEP-AF2 v2.1 Appendix V6, held paths, G2/PT-Q02/PT-Q03/RB-2/FCS and M3 status. Establish which operations require active policy, current product qualification and formal closure, and what existing route supports legitimate continuous development.

Classify actual historical failures by root cause. Treat restriction of ACT-N11 policy-activation comparison to material governance and activation artifacts as design option, not instruction to delete product-freshness check. Verify complete stage/candidate protection and downstream assumptions; specify replacement protection first if missing. Determine applicable v1/v2 manifest/activation protocol, Session B re-audit, authorized two-phase activation, held-path decisions and exact write set. Obtain actual material authority before changing policy. Record unresolved design/authority blockers explicitly. No certificate claim in this phase.

---

# 6. F3 — Integrated Delivery Core and Early Product Pilot

Four packages are one activation compatibility unit; each has separate testable implementation steps. Use existing checker/guard/CI structure. Do not invent permanent workflow engine.

## RCV-02 — Unified Executable Specification Contract

**Priority:** P0. **Architecture:** INV-01, 02, 03.  
**Outcome:** new malformed, unauthorized or mechanically contradictory assignments denied before dispatch, while correct authorized specification executable.

| Step | Implementation | Acceptance evidence |
|---|---|---|
| F3.01a | Extend existing check_file_exchange.py with shared SPEC validation consumed by Coordinator, Executor, verifier, guard and CI. Preserve five headings. | Same positive/negative fixtures evaluated consistently at each entry point |
| F3.01b | Bind new/legacy selection to trusted publication/activation history, not missing header. Validate actual object identity/tree, unique IDs, real source references, explicit new-file declarations, phase-specific gates and expected results. | AF-0007/II-0004 punctuation and AHE-0003 missing-header fixtures; valid historic SPEC preserved; malformed new SPEC denied |
| F3.01c | Ensure Coordinator semantic review: business objective, current behavior, target, architectural constraints, ordered steps when necessary, complete oracles, expected roadmap impact. | Real pilot SPEC self-contained and actionable without routine clarification; oracle actually proves target behavior |
| F3.02a | Resolve approved ticket/plan/digest/decisions/role/adapter intersection and protected paths. Use actual authoritative sources, not only Approved: or proposed write paths. | Unauthorized path, fake approval and incompatible mode denied; allowed task accepted |
| F3.02b | Support exact authorized ticket checkpoint path for EC-0006-like scope without allowing unrelated governance edits. | Specific approved fixture passes; another ticket or protected policy file denied |
| F3.02c | Preserve immutable historical specifications; explicit version-bound syntactic normalization where unambiguous, successor only for real contract changes. | Historic bytes unchanged; duplicate/modified SPEC detected |

**Exit:** architecture section 5 implemented and tested; positive new SPEC issued/read through qualified runtime, negative and contradictory SPEC cannot be dispatched through managed path. Parser does not claim semantic feasibility for arbitrary prose.

## RCV-03 — Trusted Evidence & Independent Verification

**Priority:** P0. **Architecture:** INV-03, 06, 07, 10.  
**Outcome:** independent technical acceptance requires actual accessible observations tied to candidate, not model JSON.

| Step | Implementation | Acceptance evidence |
|---|---|---|
| F3.03a | Version compact receipt semantics for exact identity, producer, command, expected/observed outcome, phase and original accessible source; validate every status. | Required coverage, duplicate ID, mismatch, missing evidence and invalid status tests |
| F3.03b | Capture actual command execution before/after candidate identity checks; compare expected exit/oracle, reserve launch/identity failure as infrastructure failure. | Legitimate negative exit accepted; unexpected code and 125 rejected |
| F3.03c | Use isolated separate verifier with actual producer-controlled receipt or independently retrievable/replayed evidence; test independence and access. | Synthetic UUID/JSON without required producer evidence cannot pass; real independent result can |
| F3.03d | Independently resolve actual CI run/job/attempt/candidate, terminal status and relevant artifacts; preserve compact critical evidence beyond necessary audit horizon. | Wrong run, expired/missing artifact and pending status denied; valid evidence retrieved |
| F3.03e | Reject contradictory COMPLETE/PASS (including EC-0005 pending proof), preserve truthful non-COMPLETE and raw failure data without false acceptance. | EC-0005 replay no longer accepts pending mandatory gate; damaged receipt diagnosable without pretending valid |

**Exit:** evidence consistency and provenance checked from actual source; local-only log/ID not accepted as independently verified when remote access mandatory. Formal independence governed separately.

## RCV-04 — Unified Publication Guard & Parallel Execution

**Priority:** P0. **Architecture:** INV-02, 03, 04, 08, 09, 14.  
**Outcome:** invalid product update denied before managed publication; valid authorized update admitted from owned isolated workspace.

| Step | Implementation | Acceptance evidence |
|---|---|---|
| F3.04a | Implement one trusted shared publication check; adapt Cursor, Codex and canonical pre-push. Validate actual ref update/old and new object IDs, complete outgoing range and paths, authorization, exact candidate and mandatory pre-push proof. | Product-only push lacking PASS denied in both adapters; omitted/out-of-scope commit denied; valid update passes |
| F3.04b | Separate report-only artifact route from product route. Preserve ticket/digest and publisher policy. Admit local task worktree HEAD:development only after required authority and qualified guard. | No forced push, no duplicate product in report transport, valid BLOCKED report can be published independently |
| F3.04c | Establish minimal finalization exclusion before early pilot: actual owner, expiry, expected ref, stale-owner rejection; acquire before final integration/qualification, not only push. | Two isolated candidate fixtures; race denied without work loss; no stale PASS substitution |
| F3.04d | Bootstrap trusted guard and protect evaluated policy from candidate self-approval. Define managed-path guarantee and limits of local controls. | Independent candidate qualification, old trusted guard approves authorized migration; tampered guard/receipt denied |
| F5.04 extension | Complete robust queue/restart/lease fencing and qualify actual multi-task host profile. Use shared arbiter where multi-host; otherwise explicitly limit support. | Two parallel real tasks and four-roadmap contention test, stale owner/restart tests; actual published candidates match evidence |

**Exit:** same tests for Cursor and Codex, actual Git update behavior, positive/negative managed route qualification; server-wide protection not asserted absent authorized remote controls. Minimal F3 exclusion must be in place before pilot can use new route. Do not defer essential race protection to F5.

## RCV-05 — CI, Report & Acceptance Lifecycle

**Priority:** P0. **Architecture:** INV-10, 11, 12, 16.  
**Outcome:** no circular report/CI obligations, no false COMPLETE, recoverable post-publication failure.

| Step | Implementation | Acceptance evidence |
|---|---|---|
| F3.05a | Separate readiness, pre-publication, publication, post-publication and acceptance phases; pin required gate, object, producer and role. | Reject SPEC requiring future CI before push; valid sequence admitted |
| F3.05b | Record VERIFIED/PUBLISHED facts separately from ACCEPTED; settle pending CI via Coordinator's later read of exact product run and REPORT identity. Preserve one immutable report. | No second report solely for CI; duplicate receipt gives one acceptance; pending/cancelled/failed gate remains open |
| F3.05c | Bind each domain to actual authorized canonical acceptance entries from F1.05; verify appropriate role and idempotence. | Correct later acceptance updates exact entry once; no unauthorized formal closure |
| F3.06 | Add lightweight CI validation for added/changed coordination SPEC/REPORT despite current Markdown path exclusion. Use trusted checker; distinguish doc-only vs actual product CI. Verify trigger, tested identity and job result. | Valid doc-only push runs lightweight validator; malformed artifact fails; product CI still runs as required |
| F3.05d | Implement post-CI recovery decision table: task-caused regression → authorized correction, critical regression → stop dependent publications, shared failure → central owner, unknown → diagnose; safe revert/forward fix only with impact/authority. | Controlled red CI does not accept or silently reset development; corrective candidate and later CI reconcile |
| F3.07 | Activate core as one coherent compatible release through existing trusted controls. Record original/new versions, actual test outputs, independent verdict, authorized route, activation/rollback criteria. | No self-certification, preserved historical SPEC/REPORT, actual remote source and live adapter qualification |

**Exit M2-core:** all four packages' required core controls pass together. No new contract exposed to runtime without matching parser, guard, evidence and acceptance semantics. F3 pilot remains within actual allowed route.

## F3.08 — Early real product pilot (RCV-07 early witness)

Select a real still-open authorized capability, not dummy change or re-execution of accepted feature. EC R04 lifecycle repair is example if still open and authorized; otherwise choose highest-value finishable outcome from active domain. Record exact canonical requirement and acceptance authority. Use new coherent core only when activated; if authority or CI prevents push, use authorized isolated implementation and independent witnesses and record actual stop. Do not circumvent current gates.

1. Produce validated SPEC with clear business outcome, ordered checkpoints and actual positive/negative oracles.
2. Run real preflight and RED/GREEN (or equivalent).
3. Implement and independently test exact candidate; correct in-scope failures.
4. Exercise rejection of invalid publication/false evidence through safe fixtures and admission of valid update when lawful.
5. Record actual technical, publication and acceptance status, elapsed time and interventions. Feed only demonstrated defects back to smallest core correction.

**F3 exit:** one actual business capability has demonstrated implementation and independent evidence (or precise external boundary, which keeps relevant pilot exit open until resolved), core negative tests pass and trusted migration evidenced. Do not count blocked trial as successful delivery. Continue F4 remediation when identified dependency is its explicit purpose. Formal acceptance is F4, not waived for pilot.

---

# 7. F4 — First Accepted Delivery

## RCV-06B — Continuous Qualification Recovery

**Priority:** P0. **Architecture:** INV-07, 13, 14.  
**Outcome:** legitimate product delivery can pass all required CI without inheriting historical certification.

| Step | Execution | Required evidence |
|---|---|---|
| F4.01a | Implement only authorized minimal IIAC correction derived from RCV-06A, including any needed stage/candidate protection before narrowing global activation comparison. | Actual diff and tests proving old audited product identity, valid policy and fresh product qualification distinct |
| F4.01b | Reconcile consumers and AF constraints; preserve strict scope/role separation, manifest integrity and activation semantics. | Consumer tests, exact held-path/ladder status and valid authority |
| F4.01c | Fix remaining historical Governance Fast and EVOL-X failures by actual root cause. Check OD-EVOL-12, blocker/evidence structure and documentation residuals independently. | Per-test failure reconciliation; no skipped or weakened mandatory test |
| F4.02 | Perform required independent Session B re-audit and applicable authorized activation/manifest publication; preserve historical records. If later material changes occur, repeat required activation in F5. | Formal independent evidence and actual activation record; no implementer self-signoff |
| F4.01d | Verify required global and task-domain gates for real candidate and recover failed/cancelled runs as applicable. | Governance Fast 0 mandatory failures; EVOL-X B4 0 mandatory failures; required product CI PASS |

Test both legitimate unrelated authorized product evolution and stale/tampered certification. Product change must not gain old certificate; material policy change requires requalification; relevant stage change invalidates old scoped verdict. No mechanical rebind of old audit SHA, no deleted ACT-N11 protection without authorized equivalent, no regression assertions edited merely to turn green.

## RCV-07 — Autonomous Executor Completion Loop

**Priority:** P0. **Architecture:** INV-05, 06, 16.  
**Steps F4.03–F4.04:**

- Resume early pilot or choose genuine still-open equivalent; do not repeat already valid implementation.
- Exercise actual first failing witness or negative independent finding, authorized correction, affected regression tests, final freeze, fresh independent verification and permitted publication. Record original failing/passing evidence.
- Require all mandatory R/CP with exact candidate and no false COMPLETE. Only true authority, safety, dependency or resource boundary can stop unfinished work; identify owner and resume predicate.
- Complete final CI and applicable acceptance. Reuse evidence only if still valid under explicit policy.

**Exit:** actual FAIL → correction → re-verification → PASS → authorized product delivery and acceptance without routine operator instruction. Test real blocker path too. Do not deliberately introduce unsafe product regression into development for qualification; use isolated candidate/witness fixtures when injecting faults.

## RCV-08 — Autonomous Coordinator & Roadmap Progress

**Priority:** P1, required for F4. **Architecture:** INV-12, 17, 18.

| Step | Implementation | Required evidence |
|---|---|---|
| F4.05a | Reconcile existing SPEC/REPORT, actual commits, independent results and CI from trusted sources; recover authoritative domain state; choose coherent finishable requirement. | Same report/restart does not duplicate acceptance or create redundant SPEC |
| F4.05b | Prioritize in-scope correction in same task; after immutable terminal REPORT use authorized acceptance record or linked successor only for substantive correction. | Later CI resolves existing report without editing it; open defects remain visible |
| F4.05c | Update exact authorized canonical acceptance entry; do not infer wave closure from passing task. | Independently traceable accepted requirement ID and register change/record |
| F4.06 | Produce concise ROADMAP PROGRESS on startup, every report and next issuance: three levels, fixed denominators, before/after/delta, wave state, next outcome and five-iteration history. Derive from existing records. | Known zero delta shown; restart recovers comparable history, no double count, UNKNOWN not fake percentage |
| F4.05d | Record actual time/cost/handoffs and avoid repeated qualification of unchanged work. | Measurements with source and missing-data markers; comparable baselines |

**Exit M3:** at least one real product capability fully accepted by proper authority with all applicable mandatory CI and independent evidence. Formal unit counted only if its own closure predicates met. Capture true progress at technical/formal levels. First decisive result of recovery program.

---

# 8. F5 — Debt Settlement and Autonomous Scaling

## RCV-09 — Existing Delivery Debt Settlement

**Priority:** P1. **Architecture:** INV-12, 16, 17.  
**Step F5.01:** Refresh actual state and reconcile earlier open changes. Historical recovery scope includes AF-0005–0007, EC-0004–0006, II-0003–0004 and AHE-0002–0003; follow current successors and actual remote history. Local audit identified eleven AHE OD-AHE-08 inventory failures and three REPLAY-X mechanical exit failures. Revalidate current status; do not attribute automatically to IIAC.

For each existing candidate identify exact spec, authorization, product commits, current code, valid evidence, missing controls, formal boundaries and blocker. Preserve invalid/historical receipts without retroactive legalization. Correct real remaining defects within authorized scope, obtain only missing evidence and settle actual accepted requirements through canonical records. Assign unresolved real external dependencies and do not claim closed. Do not open new qualification task solely to reread valid earlier result.

**Exit:** every previously published candidate has verifiable disposition (accepted, corrective work completed or open with exact blocker/owner/resume condition); no concealed debt; mandatory blockers relevant to final qualification actually resolved.

## RCV-10 — Actual Autonomous Handoff

**Priority:** P1; A5 feasibility P0 in F1. **Architecture:** INV-04, 09, 15, 16.  
**Outcome:** full real automatic handoff, not simulated autonomy.

| Step | Execution | Acceptance |
|---|---|---|
| F5.02 | Reuse qualified host/CLI or authorized minimal dispatcher based on F1 probe; bind task key to actual runtime invocation and result notification. | Observed process/session starts and original result arrives at correct Coordinator |
| F5.03 | Implement actual auto-resume/next assignment with idempotent claims and report/CI event reconciliation; no manual path forwarding. | Two consecutive completed real tasks automatically handed off |
| F5.04 | Complete finalization queue with ownership, generation/fencing, expected remote ref, expiry/recovery, actual qualified deployment scope. | Parallel isolated tasks; final qualification/push serialized; stale owner and racing updates denied; no lost work |
| F5.05 | Restart/crash/duplicate handling: recover existing live owner, detect remote publication before retry, deduplicate report and CI attempt, resume genuine unresolved work. | Forced controlled interruption and duplicate notification create no duplicate writer/acceptance |
| F5.06 | Enforce actual bounded parallelism, time/cost limits when supported, pause and safe stop, least privilege and evidence retention. | Quota/pause prevents new dispatch; existing owned work/evidence preserved; measured cost/latency |

If ChatGPT interface cannot receive automatic result events or launch eligible execution, choose authorized suitable host/API. Do not claim A5 from existence of files/mock process. Single host profile must not be advertised as distributed multi-host support. Full A5 necessary for final program closure even if bounded A1-A4 delivery already useful.

## RCV-06C — Final policy qualification (F5.07)

Review all changes since RCV-06B, including dispatcher, adapters, hooks and CI, against actual material governance definition and held-path restrictions. If any change invalidates prior policy qualification, complete required authorized independent re-audit and activation on actual final material set before F6. If no reactivation required, record exact reason and evidence of unchanged material scope. Do not assume interim certification survives later changes.

**Exit M4:** actual consecutive autonomous handoffs, valid final material policy where required, proven concurrency/restart controls, settled prior work or explicit legitimate remaining blockers that do not undermine final qualification.

---

# 9. F6 — Production Delivery Qualification (RCV-11)

**Priority:** P0 final program gate. **Architecture:** all invariants.

| Step | Required real outcome |
|---|---|
| F6.01 | ARCH-FREEZE: one coherent remaining authorized product requirement accepted |
| F6.02 | ENTERPRISE CAMPAIGN: one coherent remaining authorized product requirement accepted |
| F6.03 | INTERGRAX INTELLIGENCE: one coherent remaining authorized product requirement accepted |
| F6.04 | ADAPTIVE HARNESS: one coherent remaining authorized product requirement accepted |
| F6.05 | All applicable negative/positive tests in section 10 executed on qualified profiles, including real contention, restart, evidence and guard behavior |
| F6.06 | Operational efficiency assessment during 20 consecutive real product assignments (section 13.1); assess throughput, cost, lead time, unnecessary reruns, queue wait and procedural effort |
| F6.07 | Independent final acceptance of recovery program with explicit supported profile list, unresolved limitations and canonical evidence |

Tasks must deliver real value, not duplicate accepted work or be selected only for ease. Prefer unresolved durable execution/terminal safety, GCA lifecycle, memory admission/durability and adaptive accounting if these remain open and authorized. Refresh requirements at execution. Genuine accepted early pilot may count once if evidence remains applicable to final target and all required controls still demonstrated. Do not repeat valid work simply to obtain new metrics. Qualify concurrency using overlapping actual tasks in distinct worktrees, serialized finalization; supplement with controlled four-roadmap contention and adversarial fixtures. Formal closure and technical task acceptance separately counted.

### Final Definition of Done

- Four distinct real product outcomes, one per roadmap, accepted under actual applicable DoD with independent evidence, correct published candidate and required CI.
- At least one real autonomously corrected FAIL-to-PASS task; no routine steering or duplicate qualification loop.
- Trusted managed publication rejects premature/out-of-scope/stale updates and admits valid updates; no bypass and no fabricated acceptance.
- All mandatory relevant Governance Fast, EVOL-X B4 and task-domain checks PASS; no concealed skipped/missing mandatory evidence.
- Valid final IIAC/AF obligations and distinct formal roles preserved.
- Actual A5 consecutive handoff demonstrated, duplicate/restart recovery and real parallel workspace behavior qualified.
- Progress reported each iteration; measurable accepted requirement increments in all four roadmaps; formal closures only where authorized.
- Final runtime/host support declared only for actually tested profiles. Historical limitations and real blockers disclosed.
- SDD-Q3 operational assessment completed on the declared consecutive-task cohort; report actual reliability and measured economics, missing data and unmet provisional targets. Do not claim demonstrated efficiency or savings without supporting evidence; apply any binding quantitative thresholds only after their calibration and proper approval.
- Independent final program verdict and source/activation commits recorded. No program PASS solely from completed documents or helper tests.

---

# 10. Acceptance and regression matrix

Use stable IDs. Each test record names exact SPEC/fixture, trusted checker version, candidate, command/oracle, actual result, evidence source and independent acceptance when required. For negative cases expected denial is positive test result. Run destructive/adversarial attempts only in safe disposable repositories or authorized test environments. Table defines coverage, not new routine tasks; combine tests efficiently.

| ID | Scenario and test oracle | Package | Initial result |
|---|---|---|---|
| T01 | Incomplete SPEC missing required ID, source or oracle rejected before dispatch; valid complete control admitted | 02 | NOT_RUN |
| T02 | New missing/wrong contract header cannot select legacy path; genuine old fixture still processed under pinned contract | 02 | NOT_RUN |
| T03 | Incorrect, non-existent or punctuated new SHA/tree denied; unambiguous historical compatibility verified against real Git; wrong tree cannot pass | 02/03 | NOT_RUN |
| T04 | SPEC write scope exceeds approved ticket/digest or role; guard denies even with self-authored Approved marker | 02/04 | NOT_RUN |
| T05 | Exact approved checkpoint ticket path permitted; unrelated ticket/protected CI/hook/policy path denied | 02/04 | NOT_RUN |
| T06 | Actual behavioral RED then GREEN on same oracle, including regression and no fixture-masked effect | 07 | NOT_RUN |
| T07 | Independent FAIL causes same-task authorized correction and fresh exact-candidate independent PASS; no extra operator prompt | 07 | NOT_RUN |
| T08 | Independent shell/read/test capability absent detected early; valid isolated verifier executes; no security bypass | 01/03 | NOT_RUN |
| T09 | Synthetic receipt with invented IDs/no actual producer artifact or wrong CI run/attempt denied; valid source retrieved | 03 | NOT_RUN |
| T10 | EC-0005-like PASS with pending/NOT_RUN mandatory result not accepted; legitimate pending recorded | 03/05 | NOT_RUN |
| T11 | Unexpected exit or 125 rejected; oracle-specified genuine nonzero negative test passes | 03 | NOT_RUN |
| T12 | Wrong SHA/tree, stale reviewer or unrelated CI result cannot prove final candidate | 03/04 | NOT_RUN |
| T13 | Product-only push before mandatory independent PASS denied via Cursor, Codex and canonical pre-push; valid exact push admitted | 04 | PARTIAL (1.5 COMPLETE requires distinct verifier PASS; guard parity T13/T18 green; push binding witness deferred to W4 per D0-3) |
| T14 | Hidden out-of-scope commit, rename/deletion or foreign range denied even if omitted from receipt | 04 | NOT_RUN |
| T15 | Contradictory non-COMPLETE identity rejected for acceptance; original failure data retained; valid BLOCKED report transport succeeds | 03/05 | NOT_RUN |
| T16 | Required red post-CI prevents acceptance; authorized forward correction/recovery, critical dependent stop, no blind reset | 05 | NOT_RUN |
| T17 | Pending/cancelled/not-triggered mandatory CI cannot pass; actual required rerun/reconciliation on proper identity | 05 | NOT_RUN |
| T18 | Parallel isolated tasks, finalization lease/fence, ref race and remote advance; stale owner denied and evidence never reassigned | 04/10 | NOT_RUN |
| T19 | Restart during active assignment/publication/acceptance recovers actual owner and repository state; no duplicated product | 08/10 | NOT_RUN |
| T20 | Duplicate REPORT/event/CI observation reconciled exactly once in authorized register; history reconstructible | 05/08/10 | NOT_RUN |
| T21 | SPEC/REPORT-only push triggers lightweight actual CI; invalid doc fails; required product CI not skipped | 05 | NOT_RUN |
| T22 | Correct complete real product delivery accepted and next task issued; no false COMPLETE; four real outcomes tracked | 07/08/11 | NOT_RUN |
| T23 | Six configuration regressions, adapter idempotence, LF/CRLF L0, cross-OS layout and explicit read/indexing parity | 01 | NOT_RUN |
| T24 | Locked environment provenance, owned .venv and uv fallback; foreign env and unauthorized provisioning rejected | 01 | NOT_RUN |
| T25 | New product cannot inherit historical certificate; legitimate authorized evolution can qualify; material/stage change and tampering rejected | 06 | NOT_RUN |
| T26 | Trusted bootstrap: candidate cannot authorize own guard change; authorized independently qualified activation succeeds | 00/04/06 | NOT_RUN |
| T27 | Actual automatic launch/result/resume, two consecutive handoffs, duplicate/start crash, pause/quota, stale owner control | 10 | NOT_RUN |
| T28 | Progress before/after, zero delta, reopening, fixed denominator and no duplicate count across retries; unknown data explicit | 08 | NOT_RUN |

T23–T28 make previously implicit high-risk obligations explicit; these are coverage groups, not a new heavyweight suite. Existing valid tests should be reused; targeted new regression fixtures close proven gaps. A test that cannot run is NOT_RUN/BLOCKED, not PASS.

## 11. Problem and audit traceability

| Finding | Resolution |
|---|---|
| RC-01 / A01 / AUD-05 | RCV-02; T01–T03 |
| RC-02 / A06 / AUD-10/11 | RCV-01/02/04; T04–T05, T13, T23 |
| RC-03 / A02 / AUD-05 | RCV-03; T09–T12, T15 |
| RC-04 / A03 / AUD-03 | RCV-04; T13–T14, T26 |
| RC-05 / A04 / AUD-01 | RCV-05; T10, T16–T17, T20–T21 |
| RC-06 / A05 / AUD-04 | RCV-06A/B/C; T25–T26 |
| RC-07 / A07/A08 / AUD-06/11/12 | RCV-01/03; T08, T23–T24 |
| RC-08 / A10 / AUD-02 | RCV-04/10; T18–T19 |
| RC-09 / A06 / AUD-10 | RCV-00/02/04; T04–T05, T26 |
| RC-10 / A09/A11 / AUD-09 | RCV-05/07/08/09/11; T06–T07, T16, T20, T22 |
| RC-11 / A09 / AUD-07/11 | RCV-10 early feasibility and F5; T19, T27 |
| RC-12 / A12 / AUD-08/09 | RCV-08/11; T28 and empirical metrics |

All A01–A12 and AUD-01–AUD-12 findings have coverage in recovery plan. Mapping not evidence defects fixed. K01–K07 binding in section 2. Audit link retrieval limitation and provenance documented in architecture.

## 12. Implementation entry points and scope control

Navigation map, not approved write set. Determine exact smallest needed files per task; actual path existence and authority validated before dispatch. Preserve generated-source ownership; edit canonical sources then regenerate.

| Area | Candidate entry points |
|---|---|
| Operational contract | coordination/README.md, ARCHITECT_COORDINATOR_INSTRUCTIONS.md, SPEC_TEMPLATE.md, REPORT_TEMPLATE.md |
| Parser/evidence | scripts/governance/check_file_exchange.py; existing tests/unit/governance/test_file_exchange_evidence.py |
| Guard and adapter parity | scripts/hooks/cursor_development_push.py, scripts/hooks/igx_cursor_integration_guard.py, .codex/hooks/igx_codex_guard.py, .githooks/pre-push |
| Runtime setup | agent-env/, .cursor/, .codex/, scripts/governance/sync_agent_env.py, scripts/ci/check_cursor_token_setup.py, scripts/maintenance/check_environment_conformance.py, existing layout helpers |
| Local/remote gates | scripts/ci/run_push_gate.py, scripts/ci/run_regression_gate_ci.py, .github/workflows/unit-tests.yml |
| IIAC/EVOL-X | existing activation gate, role separation, promotion and EVOL-X consumers specified in RCV-06A; formal protocol and activation records |
| Coordinator progress and recovery | existing operational instructions, shared helper and actual authorized domain acceptance registers |
| A5 | existing DevOS/native CLI dispatch and qualified runtime; smallest approved extension only if needed |

### Controlled release and incident rule

Keep prior trusted control active until candidate independently qualified and activation authorized. Record exact old/new source revisions, scope, tests, approvals, independent verdict, release identity and live qualification. If new control fails, stop dependent activation, preserve working prior source and candidate evidence, classify root cause, and apply authorized forward fix or safe revert. Do not alter history, disable sandbox, bypass guard or re-pin certificate to hide regression. Treat provider-specific defects separately from common contract defects.

## 13. Effectiveness and required progress record

| Metric | Baseline | Target / measurement |
|---|---|---|
| Governance Fast mandatory failures | 21 historical audited | 0 on qualified candidate |
| EVOL-X B4 mandatory failures | 10 historical audited | 0 on qualified candidate |
| New infrastructure regression cases | 6 historical audited | 0, actual Windows/Linux parity |
| Valid issued SPEC / issued SPEC | To measure | 100% in managed workflow |
| Mandatory oracle evidence at COMPLETE | To measure | 100% |
| Premature managed publication | Observed historically | 0 in qualified tasks/negative tests |
| False COMPLETE | Observed historically | 0 |
| Routine mid-task operator steering | To measure | 0 |
| Manual path handoff | Present in current design | 0 after qualified A5; measured separately before |
| Accepted real product qualification | 0/4 program initial | 4/4 |
| Roadmap progress snapshots | To measure | 100% of iterations |
| Accepted requirements/hour | UNKNOWN until comparable sample | Measure improvement, no invented % |
| Token/cost per accepted requirement | UNKNOWN until positive accepted denominator | Measure improvement if available |
| Implementation-oriented task share | Historical commit mix not task share | Observational goal ≥80% in defined delivery sample, not a gate |

When accepted count zero, unit-cost and improvement ratios undefined; report actual total time/cost and zero accepted count. Count retries as attempts, not new accepted requirements. Keep comparable complexity and observation windows explicit. Formal unit progress must not be averaged across different denominator types. For every iteration show history and exact evidence/register reference. Example (illustrative only):

| Iteration | Task | Implementation before → after | Technical before → after | Formal before → after | Cause / next |
|---|---|---|---|---|---|
| 1 | Example-01 | 12/20 → 14/20 (+2) | 8/20 → 8/20 (0) | 2/9 → 2/9 (0) | Independent finding; correct same scope |
| 2 | Example-01 | 14/20 → 14/20 (0) | 8/20 → 10/20 (+2) | 2/9 → 2/9 (0) | Valid technical acceptance; formal bundle incomplete |

### 13.1 Operational efficiency qualification (R2 / C03)

Use the first real pilot for immediate feedback and predeclare the next consecutive 20 product assignments during ordinary roadmap delivery, not a separate synthetic audit campaign. Count failed/blocked/cancelled/open tasks and all attempts; declare observation end and report unresolved lead times as open/censored. Include associated infrastructure and review cost, and count separately all new assignments (including report-only and infrastructure) in the normal delivery window for the implementation share. Freeze the requirement IDs and comparable complexity/risk groups before evaluating results. Report accepted/assigned outcomes, blocker classes and lead-time distribution, not just averages of successful cases. Use existing durable records and actual available session metrics.

| Metric | Measurement | Proposed target |
|---|---|---|
| False COMPLETE / premature managed publication | All observed assignments and negative tests | 0 (mandatory reliability) |
| Routine mid-task Operator interventions | Count unneeded steering; track material decisions and authorized transitional handoffs separately | 0 (mandatory reliability in qualified profile) |
| Unnecessary repeated qualification | Reruns on unchanged identity with still-valid evidence and no binding reason | 0 |
| Implementation-oriented task share | Product implementation/repair assignments / all issued assignments in the declared normal-delivery window | ≥80% |
| Routine procedural overhead | Active agent time on repetitive setup, governance and transport / total measured active agent time; separately show CI/queue wait and required product tests/review | ≤10% for predeclared typical comparable tasks |
| Defective SPEC correction rate | Assignments requiring substantive SPEC correction due to an avoidable original defect / all issued product assignments; ordinary code correction not counted | ≤10% |
| Tokens per accepted requirement | Total measured tokens across roles and attempts / distinct accepted requirements | ≥30% reduction vs comparable positive baseline |
| End-to-end delivery lead time | Dispatch-to-acceptance elapsed time, including CI/queue and retries; compare like-for-like cohort medians and show unresolved cases | ≥30% reduction vs comparable baseline |
| Accepted requirements per hour | Distinct accepted requirements / elapsed observation hours; disclose concurrency and compare equivalent profiles | ≥50% increase vs comparable positive baseline |

All numeric efficiency thresholds are proposed optimization targets until empirically calibrated and properly approved; they are not new per-task blocking gates. Mandatory safety, scope and evidence controls remain unchanged. If old accepted-output baseline is zero or comparable time/token data are missing, report absolute measured values, UNKNOWN relative improvement and the reason. Do not fabricate savings or assert operational efficiency from missing data. Record specific bottlenecks and the smallest useful corrective action; do not introduce new infrastructure without demonstrated need.

| Assessment | Evidence |
|---|---|
| SDD-Q1 — Technical | Existing mandatory RCV and test matrix controls qualified, including INV-19–21 interface behavior where applicable |
| SDD-Q2 — Product | Four real accepted capabilities, one per roadmap; required independent proof, CI and A5 demonstration |
| SDD-Q3 — Operational | Declared consecutive 20-task observation reconciled, reliability checked, measured efficiency assessed and remaining limitations explicit |

These are local SDD qualification levels, not INTEGRAX certification gate identifiers. Normal authorized product delivery may resume as soon as its actual prerequisites are satisfied; do not wait for Q2 or Q3 simply to start the next lawful task. An interim lean-first success is not a full target verdict. No final operational-efficiency claim without sufficient measured evidence. Any later binding target or additional implementation scope follows the existing approval process.

### Milestone progression (initial target, not completed data)

```mermaid
flowchart LR
    A["M1: runtime ready"] --> B["M2: core + real pilot"]
    B --> C["M3: first accepted capability"]
    C --> D["M4: actual autonomous handoff"]
    D --> E["M5: 4/4 accepted outcomes"]
```

| Metric snapshot | Initial | M3 minimum | M5 target |
|---|---:|---:|---:|
| Fully accepted real program outcomes | 0 | 1 | 4 |
| Qualified automatic consecutive handoff | 0 | Not yet required | At least 2 |
| Mandatory relevant CI failures | Historical red; refresh F1 | 0 for accepted candidate | 0 for required final qualification |
| Qualified managed publication | NOT VERIFIED | Required | Required across claimed profiles |
| Routine mid-task steering in accepted pilot | UNKNOWN | 0 | 0 |

## 14. Execution history and audit maintenance

Git is durable revision history. Keep one concise append-only implementation history in this roadmap or existing authorized canonical records linked here. For each package acceptance record: date, iteration/task/SPEC_COMMIT, affected RCV/F IDs and invariants, exact candidate/tree and publication identity, approved scope/digest/decision, actual test IDs/results, independent producer and evidence source, CI run/job/attempt, accepting role and register entry, known blockers, before/after counters, elapsed time/known tokens, remaining work. Store links/compact metadata rather than duplicate reports.

For each later architecture correction, update architecture revision log and roadmap together if dependencies/acceptance change. Add triggering observed failure and test ID, why smallest correction sufficient, backward compatibility, actual activation and independent qualification. Do not overwrite historical SPEC or REPORT. Never claim operator signature or formal G6/IIAC/FRZ PASS in roadmap without appropriate evidence and authority.

### Initial execution register

| Date | Revision | Event | Package / evidence | Result |
|---|---|---|---|---|
| 2026-12-02 | 2.0-R1 | Operator accepted architecture shape and roadmap; requested canonical documents | Prior audit consolidation and K01–K07 review; paired architecture/roadmap Git publication | DESIGN_ACCEPTED; RCV-00 NEXT; no implementation package accepted |
| 2026-12-02 | 2.0-R1 | T-IGX-100-A lean recovery plan approved (operator-delegate signature) | governance/tickets/T-IGX-100-A.md, PLAN_T-IGX-100-A.md | RCV-00 DONE |
| 2026-12-02 | 2.0-R1 | W1 runtime regressions fixed | sdd/sdd-wave1 | RCV-01 IMPLEMENTED |
| 2026-12-02 | 2.0-R1 | W2 delivery core integrated after one independent review per task (W2.1-W2.5) | sdd/sdd-wave-int | RCV-02/05 IMPLEMENTED; RCV-03/04 PARTIAL; contract 1.5 not activated |
| 2026-12-02 | 2.0-R1 | W2.6 File Exchange 1.5 activation (`CONTRACT_1_5_ACTIVATION` @ 47c50fc84aa4) | development | M2 activation; W4 EC-0006 successor SPEC next |
| 2026-12-02 | 2.0-R1 | Work paused by Operator; W1+W2 fast-forwarded into development without a final wave test run (Operator order); W3.2 held on sdd/sdd-w3-actn11 | development (commit adding this row) | Next: W3.2 tests + review, W3.3 Session B, W2.6 activation, W4 pilot |

No package is ACCEPTED: acceptance requires green CI on development and W3.3.

### Revision history

| Revision | Change | Disposition |
|---|---|---|
| v1.0 (proposal) | DR-00–DR-08 recovery program | Superseded by v2.0 after independent A01–A12 and AUD-01–AUD-12 corrections |
| v2.0 | Twelve RCV packages, shared parser/evidence/guard, isolated direct integration and actual A5 | Approved with targeted corrections |
| **v2.0-R1** | Keep RCV IDs; F1–F6 with early A5 probe, early product pilot, IIAC/AF path, safe bootstrap, finalization queue, CI recovery and measured economics | Canonical accepted target; implementation OPEN |
| **v2.0-R2** | C01–C04, INV-19–23, minimal cognitive overhead and consecutive-task operational assessment; distinguish lean scope from full target | No new wave, no change to approved digest or execution authority; existing progress retained; qualification OPEN |

Historical audit links and design provenance are in [architecture source index](../architecture/SDD_AUTONOMOUS_DELIVERY_ARCHITECTURE.md#17-source-and-decision-index). This publication does not certify future changes or activate new agent privileges.

## 15. Stop condition for recovery work

Do not continue improving SDD after program acceptance criteria met unless demonstrated operational defect or required change justifies it. Next action after passing recovery program is normal autonomous delivery of product roadmaps. Success is an independently evidenced accepted capability, not a longer procedure.
