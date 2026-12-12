# INTELLIGENCE-X execution plan (orchestration aid)

## 1. Purpose, status, sources

- **Status: LAUNCH-READY PLAN (2026-12-04), orchestration aid, non-normative.** Per-package launch plans: [`intelligence_x/IX_W0_W2.md`](intelligence_x/IX_W0_W2.md), [`intelligence_x/IX_W3_W5.md`](intelligence_x/IX_W3_W5.md), [`intelligence_x/IX_W6_W9.md`](intelligence_x/IX_W6_W9.md); launch sequence in section 10. The master plan wins on any conflict. This file is not an executable ticket, approves nothing, opens no gate, and adds no scope beyond the master plan.
- **Purpose:** let sub-sessions pick up the 69 packages (W0..W9) one at a time once gates and approvals open, using the repo's ticket, File Exchange and role rules.
- **Abbreviations:** `MP` = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md`; `REG` = `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`; `ROLE` = `governance/agent-control-plane/role_registry.yaml`; `FX` = `coordination/README.md`. Cites are `FILE:line`.
- **Sources and revisions**
  - MP: RATIFIED, Master Roadmap v1.0 R3 (OD-INTELLIGENCE-01; header corrected by T-IGX-079-G, merged PR #824/#825/#828). DEC-02 settled.
  - Repo state: origin/development `ed7322dc8` (2026-12-04); MP and REG identical to local `6554751a6`. Re-pin before every batch (MP:80).
  - Inputs: three session extracts (`.tmp/session/II-ORCH-20261204/execplan/R1..R3`); working notes, not evidence. Direct checks: MP:156-224, MP:3232-3237, MP:3411-3464, `ROLE`:18-129, `FX`:3,16.
  - Package MP lines are the `### II-W*` heading lines. An independent review verified all 69 headings and dependency fields against the MP (2026-12-04); headings, dependency fields and "Primary semantic owner" fields (heading+8) were re-checked by grep on the same date. Titles below are verbatim MP titles.
- **Line cites:** MP cites at or after line 3260 were renumbered +1 on 2026-12-04 for the T-IGX-079-G note inserted after the section 8 table.
- **Edit rule:** only a package's own approved ticket scope may change files; this plan changes none.

## 2. Current state snapshot (2026-12-04)

| Item | State | Cite |
|---|---|---|
| W0-01..W0-04 | Closed (T-IGX-079-D) | REG (per caller); MP:234-370 |
| W0-05 | in_progress, T-IGX-079-E; blocked on EVOL-X manifest acceptance (A8), TENANT-X TEN-IDENTITY/TEN-FINAL, ENT-AUDIT-X ENT-A-PRD-01 owner fixes/acceptance, formal G6 | MP:402-412; REG:51 |
| W0-06 | T-IGX-079-F plan_pending, digest `c89c189c...`; Operator approval recorded CONDITIONAL on PROP section 9.5 rows 5-11 owner acceptances + EQO; no Approved line | MP:444-454 |
| W1-01, W1-02 | Read-only proposals exist under `.tmp` (inputs only, not evidence) | MP:38 |
| W1-03..W1-07 | Not authorized; W1 NOT_AUTHORIZED | REG:28 |
| All GATE-II-* | NOT_REACHED | REG:22-27 |
| ARCH-FREEZE | Formal closure pending (other roadmap); II is not its predecessor | MP:76 |
| coordination/intelligence | SPEC II-0004 PARTIAL; no II-0005 while another implementation SPEC is active; no SPEC names any II-W* ID | FX:16 |
| Tickets for W1..W9 | NONE | R1-R3 |
| Product-side executable work | NONE | section 7 |

Repo rules in force: orchestrator never commits (ROLE:26); implementer commits only on its worktree branch with `Ref: governance/tickets/T-IGX-NN-L.md` (ROLE:42; core rules); push/PR/merge are human; every product batch needs a ticket and an approved plan digest; one `uv`/pytest run at a time; File Exchange T13 pre-push needs a bound SPEC with `independent-pass:pre` for product paths.

## 3. Gate ladder

Rules: a wave exit gate is never a prerequisite of a package that produces it; no gate replaces ticket approval; opening a gate needs its proper authority and exact scoped evidence (MP:156).

Two separate package lists exist per gate and are shown in separate columns. "Exit prerequisites (MP section 12)" is the formal whole-wave dependency (MP:3419,3421-3456). "MP section 8 owner / produced-by" is the traceability row (MP:3232-3237); how the two relate is unstated in MP. Authority cell wording for gates II-ENTRY..II-ENTERPRISE: section 8 owner (MP:3232-3236); opening authority "proper authority" (MP:156), relationship unstated.

| Gate / node | Entry criteria | Exit prerequisites (MP section 12) | MP section 8 owner / produced-by | Authority | Status |
|---|---|---|---|---|---|
| AUTH-W0 | External authorized input (MP:3423) | none | n/a | UNKNOWN; W0 docs proceed under "separate authorized W0 documentation scope" (MP:260) | Not recorded in extracts |
| FOUNDATION-ACCEPTED | W0-06 supplies the approved predicate only; actual external AF/EC evidence and authority required (MP:3419,3424) | II-W0-06 (MP:3424) | n/a (not a section 8 gate row) | Binding approval: Operator + affected AF/EC owners (MP:109). Acceptance owner/date UNKNOWN (REG:33) | Unsatisfied |
| GATE-II-ENTRY | ARCH-FREEZE closed; Foundation binding criteria accepted with exact evidence; baseline + execution authority recorded (MP:121,109, 3232) | AUTH-W1 + FOUNDATION-ACCEPTED (MP:3426) | Program authority; produced by II-W0-06, II-W1-01 (MP:3232); see DEC-21 | Binding approval: Operator + affected AF/EC owners (MP:109). Gate opening: "Program authority" (MP:3232, MP:121), identity UNKNOWN | NOT_REACHED |
| AUTH-W1 | External authorized input (MP:3425) | none | n/a | UNKNOWN | Not recorded |
| ENTRY-W1 | EXIT-W0 + GATE-II-ENTRY (MP:3429) | EXIT-W0 = W0-01..06 (MP:3428) | n/a | n/a | Not open |
| GATE-II-ARCH | W0 and W1 complete incl. executable scopes, ownership, locked benchmark method (MP:122, 3233) | EXIT-W0 + EXIT-W1 = W0-01..06, W1-01..07 (MP:3447,3428,3430) | Platform Architecture; produced by II-W0-05, II-W1-07 (MP:3233) | Section 8 owner (MP:3232-3236); opening authority "proper authority" (MP:156), relationship unstated | NOT_REACHED |
| ENV-QUALIFIED | EXIT-W1 + W0-05 (MP:3448); executable proof after W1 refinement, before W2 (MP:156) | EXIT-W1, II-W0-05 (MP:3448) | n/a; W0-05 supplies the plan only; proof owner UNKNOWN (MP:3403-3409 trials; not a 70th package, MP:3411) | UNKNOWN (Operator environment authority implied, MP:3411) | None qualified |
| ENTRY-W2 | ENV-QUALIFIED + GATE-II-ARCH (MP:3431) | see above | n/a | n/a | Not open |
| GATE-II-CORE | W2, W3, W4 qualified (MP:123, 3234) | EXIT-W2 + EXIT-W3 + EXIT-W4 = W2-01..06, W3-01..06, W4-01..07 (MP:3449) | Execution / Cognition / Orchestration; produced by II-W2-06, II-W3-06, II-W4-07 (MP:3234) | Section 8 owner (MP:3232-3236); opening authority "proper authority" (MP:156), relationship unstated | NOT_REACHED |
| ENTRY-W5 | GATE-II-CORE (MP:3437) | n/a | n/a | n/a | Not open |
| GATE-II-ADAPTIVE | W5, W6, W7 qualified (MP:124, 3235) | EXIT-W5 + EXIT-W6 + EXIT-W7 = W5-01..07, W6-01..08, W7-01..06 (MP:3450) | Tools / Verification / AHI; produced by II-W5-07, II-W6-08, II-W7-06 (MP:3235) | Section 8 owner (MP:3232-3236); opening authority "proper authority" (MP:156), relationship unstated | NOT_REACHED |
| GATE-II-ENTERPRISE | W8 qualified (MP:125, 3236) | EXIT-W8 = W8-01..08 (MP:3451,3444) | Capacity / Security / Execution; produced by II-W8-08 (MP:3236) | Section 8 owner (MP:3232-3236); opening authority "proper authority" (MP:156), relationship unstated | NOT_REACHED |
| AC-01..13-ACCEPTED | W9-01..07 (MP:3452) | W9-01..07 (MP:3452) | II-AC rows each list their own package sets; owner "Program acceptance owner" (MP:3238-3250) | Program acceptance owner (MP:3238-3250) | Not reached |
| AC-14-INDEPENDENT | W9-05, W9-06 (MP:3453) | W9-05, W9-06 | II-AC-14: Program acceptance owner; W9-05, W9-06, W9-08 (MP:3251) | Independent reviewer/certifier, identity UNKNOWN | Not reached |
| GATE-DECISION / GATE-INTELLIGENCE-CONSUME | AC-01..13 + AC-14-INDEPENDENT (MP:3454-3455); closure order MP:130-137 | GATE-DECISION (MP:3455) | Operator / authorized certifier; produced by II-W9-08, not a precondition of it (MP:3237) | "Authorized consumer-gate decision" (MP:134); Operator / authorized certifier (MP:3237) | NOT_REACHED. Gates SFX-P5+ after W0-06 adoption (MP:103) and scoped SEF adoption (MP:200-202); not an edge into W9-08 (MP:139) |
| AC-14-RECORD | AC-14-INDEPENDENT + GATE-INTELLIGENCE-CONSUME (MP:3456) | same | W9-08 requires it; it does not require W9-08 (MP:3458) | Operator/certifier | Not reached |
| EXIT-W9 | AC-14-RECORD + W9-01..08 (MP:3446) | W9-01..08 + AC-14-RECORD | n/a | EXIT-W9 alone owns formal closure; owner UNKNOWN (MP:3419) | Not reached |

Per-wave exit nodes (EXIT-W0..W8) depend on all packages of that wave (MP:3419,3428-3444). Every package also depends on its wave entry (MP:160,3419).

Wave entry summary (MP:143-154, 3427-3445): W0 AUTH-W0; W1 EXIT-W0 + GATE-II-ENTRY; W2 ENV-QUALIFIED + GATE-II-ARCH; W3 EXIT-W2; W4 EXIT-W2 + EXIT-W3; W5 GATE-II-CORE; W6 EXIT-W5; W7 EXIT-W6; W8 GATE-II-ADAPTIVE; W9 GATE-II-ENTERPRISE.

## 4. Standard package lifecycle (one package per sub-session)

Precondition checks before step 1, every time: package prerequisites accepted with actual evidence and authority; wave entry open; sources and evidence re-pinned; scope, risk, tests, rollback, authority validated (MP:80); no missing mandatory prerequisite (MP:80). Do not assume a Foundation capability from docs, classes or certificates (MP:80).

| Step | Action | Role (ROLE name / subagent) | Output / rule |
|---|---|---|---|
| 1 | Ticket scaffold `governance/tickets/T-IGX-<NN>-<L>.md` bound to the package ID; ticket number allocation UNKNOWN (DEC-17) | `orchestrator` (skills incl. `igx-devos-ticket-scaffold`, ROLE:19-26) | Ticket exists; W1+ write-sets/tests/thresholds come from the W1-07 outputs (MP:220), for W0/W1 from the ticket itself (MP:93) |
| 2 | Plan + digest (scope, steps, files, tests, risks, escalation triggers) | `architect-planner` via `igx-architect` (ROLE:28,120-123) | `agent-env/plans/` plan; digest recorded in ticket |
| 3 | Operator `Approved` line on the plan digest | Operator (human) | No gate or other approval substitutes (MP:156). CONDITIONAL is not Approved |
| 4 | File Exchange SPEC from `SPEC_TEMPLATE.md`, remote file and commit verified; at most one active implementation SPEC per roadmap (FX:16,24) | Coordinator (FX:24). Registry role UNKNOWN; closest `orchestrator` (DEC-17) | SPEC ID `II-00NN`; names the package ID and ticket |
| 5 | Implementation in a dedicated worktree (`/igx-worktree`, layout `<parent>/_wt/<repo>/<slug>`); first message plan-only, then execute | `implementer` via `igx-implementer`, `requires_worktree: true` (ROLE:36-42,111-115) | Commits only on its worktree branch with `Ref:` trailer; English messages; one uv/pytest per step |
| 6 | Independent diff review (not G6) | `reviewer` via `igx-reviewer`, read-only (ROLE:51-55,116-119) | Review findings recorded in ticket |
| 7 | Fresh-session independent verification/audit; G6 where the package or ticket requires it | `independent-quality-auditor` (separate session; `declares_g6_pass: false`, ROLE:64-69); `tester` for checkpoints (ROLE:44-49) | Never in the implementer chat. G6 is not referenced in MP:1860-3464; applicability per package UNKNOWN (DEC-10) |
| 8 | REPORT.md (FX template 1.5) with receipt | Coordinator/implementer per FX | Status COMPLETE/PARTIAL/BLOCKED/FAILED (FX:37) |
| 9 | CI: `uv run python -m scripts.governance.igx_gov ticket` (AGENTS.md) | `tester` / `delivery-closure` (ROLE:44-62) | T13 needs bound SPEC with `independent-pass:pre` for product paths |
| 10 | Acceptance record: register row `II-W*` in REG updated by authorized scope | `orchestrator` routes; edit only under an approved ticket | Package accepted; does not by itself close a wave or gate (MP:156) |
| 11 | Human push / PR / merge | Human (`delivery-closure` prepares PR text only, ROLE:57-62) | Agents never push, merge or integrate |

Notes: the `integrator` role is Cursor-only and never Claude (ROLE:71-79); out of scope here. W0 packages are documentation scope and use document review (MP:220,260). W1 is read-only / proposal-only before GATE-II-ENTRY (MP:38); W1 executable work needs an authorized viable environment and the W1 baseline contract (MP:156). Escalate rather than ask: unplanned architecture, scope/cost/reversibility decisions, plan/rules contradiction, forbidden action, missing access.

## 5. Waves

Legend. Deps column lists explicit package edges (MP "Explicit dependencies" field); every package also needs its wave entry. Owner = MP "Primary semantic owner" field (heading+8, verbatim; MP:24 preserves owners). "Std" authority = the wave-standard line under each heading. "Lane" shows logical order-independence only; physical execution is serial per roadmap while one active implementation SPEC per roadmap holds (FX:16) and only one uv/pytest runs at a time. Ready now: NO unless stated.

### W0 - documentation and ratification readiness (6)

Entry AUTH-W0 (MP:3423,3427); exit EXIT-W0 (MP:3428). Std authority: separate authorized W0 documentation scope (MP:260).

| ID | Title | MP | Deps | Owner | Key acceptance | Ready now | Unblock | Lane |
|---|---|---|---|---|---|---|---|---|
| II-W0-01 | Three-layer strategic architecture | 222 | - (234) | Platform Architecture (230) | Tier-0..3 unchanged (244) | DONE (Closed, T-IGX-079-D) | - | start |
| II-W0-02 | Intelligence capability contract | 264 | W0-01 (276) | Platform Architecture / Execution (272) | Definition/scope/non-goals accepted (286) | DONE (Closed) | - | after 01 |
| II-W0-03 | Twelve architectural invariants | 306 | W0-01 (318) | Platform Architecture / Governance (314) | 12-row traceability (328) | DONE (Closed, W1 deferral) | - | after 01 |
| II-W0-04 | Ownership model | 348 | W0-01, W0-03 (360) | All affected owners (356) | One owner per concern (370) | DONE (Closed, W1 deferral) | - | after 01, 03 |
| II-W0-05 | Main architecture documentation | 390 | W0-02, 03, 04 (402) | Documentation / architecture owners (398) | Canonical links, approved status (412); env trial spec | NO: in_progress T-IGX-079-E, blocked | EVOL-X A8; TEN-IDENTITY/FINAL; ENT-A-PRD-01; manifest authority; formal G6 | serial |
| II-W0-06 | Roadmap dependency amendments | 432 | W0-05 (444) | Operator / program owners (440) | AF/EQO/SFX/SEF deps ratified, no cycle (454) | NO: T-IGX-079-F plan_pending, CONDITIONAL | W0-05; PROP 9.5 rows 5-11 owner acceptances + EQO; Approved line; II-FIND-11/12 (MP:113) | after 05 |

Exit: EXIT-W0 also feeds GATE-II-ARCH (MP:3447). W0-06 supplies only the Foundation predicate; actual satisfaction is external (MP:3419). Drift: REG:52 shows W0-06 ticket "-" (stale; DEC-11).

### W1 - as-built baseline (7)

Entry ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY (MP:3429); exit EXIT-W1 (MP:3430). Std authority: GATE-II-ENTRY + W0 complete (MP:512). Write areas UNKNOWN until W1-07 (MP:220); W1 review/test commands bound by its own ticket (MP:93).

| ID | Title | MP | Deps | Owner | Key acceptance | Ready now | Unblock | Lane |
|---|---|---|---|---|---|---|---|---|
| II-W1-01 | Mechanism and contract inventory | 474 | W0-01..06 (486) | Domain owners; post-freeze SHA (482) | Code, contracts, consumers, tests mapped (496) | NO (read-only proposal exists, input only) | ENTRY-W1 | first, alone |
| II-W1-02 | Documentation/code reconciliation | 516 | W1-01 (528) | Domain owners (524) | II-AUD-01.. resolved (538) | NO (proposal exists) | W1-01 | lane A |
| II-W1-03 | Runtime connectivity audit | 558 | W1-01 (570) | Execution, Nexus, UAEP, Tools, AW (566) | Admission-to-outcome trace; bypass risks (580) | NO | W1-01 | lane B |
| II-W1-04 | Duplicate responsibility audit | 600 | W1-01 (612) | Architecture / EVOL-X (608) | No second owner (622) | NO | W1-01 | lane C |
| II-W1-05 | Reference workload suite | 642 | W1-01 (654) | Evaluation / domain adopters (650) | Reproducible tasks/seeds/oracles; held-out; 4 populations (664) | NO | W1-01 | lane D |
| II-W1-06 | Measure existing harness | 684 | W1-03, W1-05 (696) | Qualification (692) | Baseline trials/cost/latency/uncertainty (706) | NO (+ viable environment, MP:156) | W1-03, 05 | after B, D |
| II-W1-07 | Classify gaps and execution packages | 726 | W1-02, 03, 04, 06 (738) | Program owner (734) | REUSE/WIRING/EXTEND/NEW; tickets, tests, write-sets locked (748) | NO | W1-02, 03, 04, 06 | last |

Lanes after W1-01: A, B, C, D are order-independent. W1-07 locks manifests, write-sets, test commands and thresholds for W2..W9 (MP:220,746) and is the single source for them (DEC-13). Exit enables ENV-QUALIFIED (with W0-05) and GATE-II-ARCH (MP:3447-3448).

### W2 - canonical vertical slice (6)

Entry ENTRY-W2 = ENV-QUALIFIED + GATE-II-ARCH (MP:3431,806). Std authority: ARCH + qualified environment (MP:806). Needs: admitted host/Execution entry, planner/validator, authorized tool path, evidence, verification, durable recovery; both reference cases feasible without W3..W8 (MP:84). Exclusions: no competing owner/runtime, no frozen-contract change (MP:954).

| ID | Title | MP | Deps | Owner | Key acceptance | Ready now | Unblock | Lane |
|---|---|---|---|---|---|---|---|---|
| II-W2-01 | Goal and success criteria contract | 768 | W1-01..07 (780) | Execution/Cognition + AW (776) | Existing types reused (790) | NO | ENTRY-W2 | first |
| II-W2-02 | Goal-to-Execution binding | 810 | W2-01 (822) | Execution (818) | One admitted root; bypass-negative traces (832) | NO | W2-01 | lane A (critical) |
| II-W2-03 | Goal authorization and budget | 852 | W2-01 (864) | Governance / Execution (860) | Denied-scope negatives, HITL receipts (874) | NO | W2-01 | lane B |
| II-W2-04 | Progress and completion projection | 894 | W2-02 (906) | Execution / evidence owners (902) | Explicit incomplete result (916) | NO | W2-02 | after A |
| II-W2-05 | Durable checkpoint | 936 | W2-02 (948) | Existing persistence/recovery (944) | State and identity preserved on restart (958) | NO | W2-02 | after A |
| II-W2-06 | First reference E2E scenario | 978 | W2-02..05 (990) | Reference host / verification (986) | Two-case run bundle; real mechanisms, mocks rejected (1000-1004) | NO | W2-02..05 | last |

Lanes: after W2-02, W2-03, W2-04, W2-05 are order-independent (W2-03 needs only W2-01).

### W3 - planning (6)

Entry ENTRY-W3 = EXIT-W2 (MP:148,1058,3433); exit EXIT-W3. Std authority: "proper authority" (unnamed), plus ticket approval, W1-refined scope and authorized environment (MP:156). Write area UNKNOWN until W1 (MP:1060). Owner = MP primary semantic owner (extra refs in brackets).

| ID | Title | MP | Deps | Owner | Key acceptance | Lane |
|---|---|---|---|---|---|---|
| II-W3-01 | Improve Nexus plan generation | 1020 | W2-01..06 (1032) | Cognition (1028) | Measurable improvement over baseline; easy-task-only claim rejected (1042,1046) | first, alone |
| II-W3-02 | Iterative plan validation and repair | 1062 | W3-01 (1074) | Cognition / validators (1070) [OPR-06.02] | Invalid plans rejected; bounded repair/fallback (1084) | then 03, 05, 06 |
| II-W3-03 | Dynamic decomposition | 1104 | W3-02 (1116) | Cognition (1112) [held-out set disjoint from W9 final population] | Unseen goal decomposed (1126) | with 05, 06 |
| II-W3-04 | Dependency and ordering revision | 1146 | W3-03 (1158) | Orchestration / Execution (1154) [OPR-05.03, 06.03] | Valid revision preserves unaffected work; stale/cyclic denied (1168) | with 05, 06 |
| II-W3-05 | Three-plane cognition integration | 1188 | W3-01 (1200) | Cognition / UAEP / tools (1196) [OPR-05.02] | Typed cross-plane feedback (1210) | with 02..04, 06 |
| II-W3-06 | Non-progress detection | 1230 | W3-02 (1242) | Execution / diagnostics / Cognition (1238) [OPR-03.04, 06.13] | Stagnation detected; bounded alternative or stop (1252) | with 03..05 |

All W3 rows: Ready now NO; Unblock = ENTRY-W3 + deps. W3-03..06 have no direct W2 package edge; wave entry covers it (R2 gap 2). W3-03 disjointness from the W9 population is defined in MP section 9 (DEC-18). W3-04 is a cross-wave source for W4-07 and W6-04.

### W4 - collaboration (7)

Entry ENTRY-W4 = EXIT-W2 + EXIT-W3 (MP:149,1310,3435). Std authority: proper authority (unnamed). W4-01 has no package edge to W3; held by wave entry only (R2 gap 4).

| ID | Title | MP | Deps | Owner | Key acceptance | Lane |
|---|---|---|---|---|---|---|
| II-W4-01 | Capability-based agent selection | 1272 | W2-01..06 (1284) | Agent assembly/catalog (1280) [OPR-05.04] | Eligible roles selected, unqualified refused (1294) | first |
| II-W4-02 | Delegation and responsibility hierarchy | 1314 | W4-01 (1326) | Orchestration / Execution (1322) [non-disableable ExecutionAuthorityPolicy checkpoint, 1330] | Canonical child admission (1336) | then 03, 06 |
| II-W4-03 | SharedTaskContext and artifact cooperation | 1356 | W4-02 (1368) | Nexus / Context / evidence (1364) | No cross-tenant leakage (1378) | with 06, 07 |
| II-W4-04 | Typed questions, answers and handoffs | 1398 | W4-03 (1410) | Orchestration/Nexus owner (1406) | Causal scoped comms; replay negatives (1420) | with 06, 07 |
| II-W4-05 | Conflict and disagreement resolution | 1440 | W4-04 (1452) | Decision Deliberation / verification (1448) [OPR-06.09] | Resolved or escalated (1462) | with 06, 07 |
| II-W4-06 | Dynamic team replacement | 1482 | W4-01, W4-02 (1494) | Assembly / Orchestration (1490) [OPR-06.04] | Qualified substitute, no duplicate work (1504) | with 03..05, 07 |
| II-W4-07 | Local blocker isolation and safe parallelism | 1524 | W3-04, W4-02 (1536) | Nexus / Execution / capacity (1532) [canonical Budget, 1540; OPR-02.03, 03.05, 03.13, 04.07] | Unrelated work continues; limits respected (1546) | with 03..06 |

All W4 rows: Ready now NO; Unblock = ENTRY-W4 + deps. W4-07 must not rely on future W5-07; an approved split/resequence is required (MP:86; DEC-04). Cross-wave edges: W4-07 from W3-04. Exit feeds GATE-II-CORE (with EXIT-W2, EXIT-W3).

### W5 - tools, context, resources (7)

Entry ENTRY-W5 = GATE-II-CORE (MP:123,150,1604,3437). Std authority: proper authority (unnamed). W5-01 depends on all 13 W3/W4 packages (MP:1578), overlapping GATE-II-CORE; added value of the gate is unstated (DEC-16).

| ID | Title | MP | Deps | Owner | Key acceptance | Lane |
|---|---|---|---|---|---|---|
| II-W5-01 | Tool selection quality | 1566 | W3-01..06, W4-01..07 (1578) | Tool cognition (1574) [OPR-06.11, 03.11, 05.04] | Accuracy measurements (1588) | gateway, first |
| II-W5-02 | Intelligent tool operation composition | 1608 | W5-01 (1620) | Tools / UAEP (1616) [OPR-03.11] | Bounded valid sequences (1630) | parallel |
| II-W5-03 | Result verification and alternatives | 1650 | W5-01 (1662) | Tools / verification (1658) [OPR-06.08, 03.11] | Incorrect results rejected (1672) | parallel |
| II-W5-04 | Dynamic context distribution | 1692 | W5-01 (1704) | Context Engineering / UCL (1700) [OPR-01.04] | Scoped per-agent context (1714) | parallel; 05 follows |
| II-W5-05 | Evidence-preserving compaction | 1734 | W5-04 (1746) | Context / Memory (1742) [OPR-03.10] | Lower tokens, no evidence loss (1756) | after 04 |
| II-W5-06 | Task-appropriate model routing | 1776 | W5-01 (1788) | Model routing / AHI (1784) [OPR-03.11, 06.01] | Profile-driven; cost/quality evidence (1798) | parallel |
| II-W5-07 | Aggregate cost and execution budget | 1818 | W5-01 (1830) | Execution / capacity / Worker budgets (1826) [canonical Budget, 1834; OPR-03.12, 04.12, 05.08, 06.12] | Concurrent reservations enforce limits (1840) | parallel |

All W5 rows: Ready now NO; Unblock = GATE-II-CORE + deps. W4-07/W5-07 overlap on aggregate limits (DEC-04). Cross-wave: W5-01 from all W3/W4. Exit feeds ENTRY-W6 and GATE-II-ADAPTIVE (MP:3235).

### W6 - recovery and verification (8)

Entry ENTRY-W6 = EXIT-W5 (MP:3439); MP:151 says "qualified W5 plus relevant earlier mechanisms" (DEC-06). Std authority: unnamed unless noted. Template: write area/tests/thresholds/rollback UNKNOWN, bound by W1 (MP:1900); exclusions MP:1878; closure rule MP:1898; evidence MP:1894.

| ID | Title | MP | Deps | Owner | Key acceptance | Authority if named | Lane |
|---|---|---|---|---|---|---|---|
| II-W6-01 | Common obstacle classification | 1860 | W5-01..07 (1872) | Execution / ERL / Self-Healing (1868) [OPR-05.05; AC-07] | Correct owner/recoverability; unknown effect is not safe retry | - | first |
| II-W6-02 | Recovery strategy selection | 1902 | W6-01 (1914) | Recovery / Self-Healing (1910) [OPR-04.13, 06.10] | Reconcile uncertain effects; no privilege laundering | - | then 05, 06 |
| II-W6-03 | Local work correction | 1944 | W6-02 (1956) | UAEP / Execution (1952) | IDs unchanged on local retry | "authorized policy" | with 04, 08 |
| II-W6-04 | Global strategy revision | 1986 | W3-04, W6-02 (1998) | Cognition / Orchestration (1994) | No objective change or admission bypass | - | with 03, 08 |
| II-W6-05 | Independent branch continuation | 2028 | W6-01 (2040) | Nexus / Execution (2036) | Independent branches progress | - | with 02, 06 |
| II-W6-06 | Goal completeness verification | 2070 | W6-01 (2082) | Decision Verification / domain owner (2078) [OPR-01.02, 01.11; AC-02, 07, 12] | Mandatory criteria backed by current evidence | domain owner | with 02, 05 |
| II-W6-07 | Independent outcome evaluation | 2112 | W4-05, W6-06 (2124) | Verification (2120) | Plausible false success rejected; no self-assessment | independent evaluator (unnamed, DEC-10) | after 06 |
| II-W6-08 | Controlled stop and escalation | 2154 | W6-02 (2166) | Execution / Governance (2162) [OPR-05.10] | Safe stop; no budget reset | operator escalation (implied) | with 03, 04 |

All W6 rows: Ready now NO; Unblock = ENTRY-W6 + deps. Cross-wave edges: W6-04 from W3-04; W6-07 from W4-05.

### W7 - adaptation (6)

Entry ENTRY-W7 = EXIT-W6 (MP:3441); MP:152 adds "required telemetry", unnamed with no producing package (DEC-05). Std authority: unnamed unless noted.

| ID | Title | MP | Deps | Owner | Key acceptance | Authority if named | Lane |
|---|---|---|---|---|---|---|---|
| II-W7-01 | Feed verified outcomes into AHI | 2196 | W6-01..08 (2208) | AHI / evidence (2204) [AC-08] | Advisory only | - | first |
| II-W7-02 | Identify successful strategy patterns | 2238 | W7-01 (2250) | AHI / Self-Healing (2246) | No unsupported generalization | - | with 04, 05 |
| II-W7-03 | Experience reuse in future executions | 2280 | W7-02 (2292) | Memory / Cognition (2288) [OPR-06.16, 07.06; AC-08, 09] | No poisoned, cross-tenant or held-out contamination | held-out custody, MP section 9 | with 04, 05 |
| II-W7-04 | Model/tool optimization recommendations | 2322 | W7-01 (2334) | AHI / routing / tools (2330) [OPR-07.08] | No direct production change | independent evaluation | with 02, 03, 05 |
| II-W7-05 | Durable governance of adaptation decisions | 2364 | W7-01 (2376) | AHI / Governance (2372) | Survives restart; no forged approval | approval authority unnamed | with 02, 04 |
| II-W7-06 | Controlled experiments, promotion and rollback | 2406 | W7-04, W7-05 (2418) | AHI / Experimentation (2414) [OPR-02.05, 07.05, 07.07] | Shadow/canary; no silent mutation | promotion authority unnamed | last |

All W7 rows: Ready now NO; Unblock = ENTRY-W7 + deps. Exit feeds GATE-II-ADAPTIVE.

### W8 - enterprise scale and consumers (8)

Entry ENTRY-W8 = GATE-II-ADAPTIVE (MP:124,153,3443). Std authority: unnamed unless noted.

| ID | Title | MP | Deps | Owner | Key acceptance | Authority if named | Lane |
|---|---|---|---|---|---|---|---|
| II-W8-01 | Resolve process-local parallelism limitations | 2448 | W7-01..06 (2460) | Capacity / Execution (2456) [16 atomic obligations; AC-10] | Real bounded distributed parallelism (2470); process-local parallelism rejected as proof (2474) | UNKNOWN (W8-01 names none; MP:2486 "proper authority") | first |
| II-W8-02 | Distributed budget enforcement | 2490 | W8-01 (2502) | Execution / capacity (2498) | No double debit/overcommit | - | with 04 |
| II-W8-03 | Recovery after process loss | 2532 | W8-01, W8-02 (2544) | Persistence / ERL (2540) | No stale owner/orphaned claim | - | with 04 |
| II-W8-04 | Tenant isolation in cooperation | 2574 | W8-01 (2586) | Security / Governance / context (2582) | No cross-tenant access | security owner | with 02, 03 |
| II-W8-05 | Adversarial and security qualification | 2616 | W8-03, W8-04 (2628) | Security / domain owners (2624) | No sandbox escape/laundering | security/domain owners | with 06 |
| II-W8-06 | Autonomous Work integration | 2658 | W8-02, W8-03 (2670) | AW / Execution (2666) [OPR-02.04] | No duplicate dispatch | background-work approval | with 04, 05 |
| II-W8-07 | SFX and SEF consumer contract | 2700 | W8-04, W8-05, W8-06 (2712) | Platform / SFX / SEF owners (2708) [10 atomic obligations] | Six real adoption runs; HO-2 not bypassed | SFX/SEF owners; section 4.2 reconciliation (DEC-08) | after 05, 06 |
| II-W8-08 | ARCH-FREEZE impact and regression | 2742 | W8-01..07 (2754) | EVOL-X / ENT-AUDIT-X / qualification (2750) [OPR-07.02, 07.09] | Exact-SHA recertification | EVOL-X/ENT-AUDIT-X/IIAC | last |

All W8 rows: Ready now NO; Unblock = ENTRY-W8 + deps. Exit feeds GATE-II-ENTERPRISE (produced-by W8-08, MP:3236).

### W9 - independent qualification (8)

Entry ENTRY-W9 = GATE-II-ENTERPRISE (MP:125,154,3445). Qualification protocol (MP:3356-3393): four populations kept separate; leak means reseal + matched rerun; load profiles LOAD/STRESS/SPIKE/SOAK/RECOVERY/MIXED-TENANT with numbers set by W1. EXIT-W9 requires AC-14-RECORD (MP:3446).

| ID | Title | MP | Deps | Owner | Key acceptance | Authority if named | Lane |
|---|---|---|---|---|---|---|---|
| II-W9-01 | Final behavioral benchmark | 2784 | W8-01..08 (2796) | Qualification (2792) [OPR-07.03; AC-02, 11] | Held-out locked criteria; no retuning | independent custody/reveal (DEC-10) | first |
| II-W9-02 | Comparison with W1 baseline | 2826 | W9-01 (2838) | Evaluation (2834) [AC-11] | Matched comparison | - | with 03..05 |
| II-W9-03 | Multi-domain qualification | 2868 | W9-01 (2880) | Domain owners / certifier (2876) [~26 obligations] | No hidden critical failure | certifier | parallel |
| II-W9-04 | Cost and latency verification | 2910 | W9-01 (2922) | Evaluation / observability (2918) [30 obligations; 6 load profiles; AC-10, 11] | p99, full denominators | unnamed; infra vs freeze (DEC-07) | parallel |
| II-W9-05 | Independent architecture audit | 2952 | W9-01 (2964) | Separate qualified reviewer (2960) [AC-01, 14] | Exact SHA; no self-certification | external reviewer | parallel (critical) |
| II-W9-06 | Enterprise delta certification | 2994 | W9-05 (3006) | Existing certification authority (3002) [Path B; AC-08, 09, 13, 14] | No self-issued certificate | external certifier | after 05 |
| II-W9-07 | Documentation and evidence publication | 3036 | W9-01..06 (3048) | Program owner / authorized publisher (3044) [AC-13; pre-decision dossier] | No unapproved push | human publication | after 06 |
| II-W9-08 | Consumer gate opening | 3078 | W9-01..07 (3090) + AC-14-RECORD | Operator / authorized certifier (3086) | No unapproved gate | Operator/certifier (+PROD-Q, IIAC supporting) | last |

All W9 rows: Ready now NO; Unblock = ENTRY-W9 + deps. W9-07 publishes the pre-decision dossier; W9-08 publishes the authorized decision record separately (MP:3458; DEC-09).

### Cross-wave edges (package level)

| Edge | Source |
|---|---|
| W3-01 from W2-01..06 | MP:1032 |
| W4-01 from W2-01..06 | MP:1284 |
| W4-07 from W3-04 | MP:1536 |
| W5-01 from all W3 and W4 packages | MP:1578 |
| W6-01 from W5-01..07 | MP:1872 |
| W6-04 from W3-04 | MP:1998 |
| W6-07 from W4-05 | MP:2124 |
| W2-01 from all W1 packages | MP:780 |
| W1-01 from W0-01..06 | MP:486 |
| W7-01, W8-01, W9-01 from the whole prior wave | MP:2208, 2460, 2796; see DEC-16 |
| W9-08 from AC-14-RECORD | MP:3458 |

## 6. Critical path

Authoritative: the procedural path in MP section 12 (MP:3462), unit weights, not duration. Package spine:

W0-01 -> 03 -> 04 -> 05 -> 06 -> [FOUNDATION-ACCEPTED, GATE-II-ENTRY] -> W1-01 -> 03 -> 06 -> 07 -> [ENV-QUALIFIED, GATE-II-ARCH] -> W2-01 -> 02 -> 04 -> 06 -> W3-01 -> 02 -> 03 -> 04 -> W4-01 -> 02 -> 03 -> 04 -> 05 -> [GATE-II-CORE] -> W5-01 -> 04 -> 05 -> W6-01 -> 02 -> 03 -> W7-01 -> 02 -> 03 -> [GATE-II-ADAPTIVE] -> W8-01 -> 02 -> 03 -> 05 -> 07 -> 08 -> [GATE-II-ENTERPRISE] -> W9-01 -> 05 -> 06 -> 07 -> [AC-01..13, GATE-DECISION, GATE-INTELLIGENCE-CONSUME, AC-14-RECORD] -> W9-08 -> EXIT-W9.

Discrepancy resolved conservatively: the section 6.2 chain (MP:214) omits W3, although section 5.2 gives W4 the entry "qualified W2 and W3" (MP:149) and section 12 lists ENTRY-W4 = EXIT-W2 + EXIT-W3 (MP:3435) and the W3 chain (MP:3462). This plan treats W3 as on the critical path. MP:214 is read as a package-edge-only chain; MP:3462 wins (MP:160,3419).

Off-spine items to watch: ENV-QUALIFIED proof has no owning package (DEC-03); W1-07 outputs gate every later write-set (DEC-13).

## 7. Immediate next actions and executable-now

**Executable now (product side): nothing.** No W1..W9 ticket exists; W1 is NOT_AUTHORIZED; all GATE-II-* are NOT_REACHED; W0-05 and W0-06 are blocked. No II-W* package may open a File Exchange SPEC while II-0004 (or any other) implementation SPEC is active (FX:16).

**Allowed read-only prep (no repo edit, no approval implied):**
- Re-pin sources (MP, REG, ROLE, FX, origin/development SHA) and diff the plan counts (section 9).
- Review the W1-01/W1-02 proposals under `.tmp` as inputs only; they cannot become evidence (MP:38).
- Prepare Operator decision briefs for DEC-01..DEC-29 (session scratch under `.tmp/session/` only).
- Pre-read the packages next in line (W1-01 deps and acceptance) to shorten later planning.

**Ordered actions, each triggered the moment its blocker clears:**

| # | Trigger | Next action | Role |
|---|---|---|---|
| 1 | EVOL-X A8 accepted; TEN-IDENTITY/TEN-FINAL and ENT-A-PRD-01 owner fixes accepted; manifest authority named; formal G6 passes | Finish W0-05 under T-IGX-079-E: review, REPORT, CI, acceptance record | existing W0-05 owner, `reviewer`, `independent-quality-auditor` |
| 2 | W0-05 accepted AND PROP 9.5 rows 5-11 owner acceptances AND EQO AND Operator Approved line on digest `c89c189c...` | Run W0-06 (T-IGX-079-F): SPEC, implementation, review, audit | per section 4 |
| 3 | EXIT-W0 AND ARCH-FREEZE formally closed AND FOUNDATION-ACCEPTED (DEC-12) AND AUTH-W1 | Open GATE-II-ENTRY decision (binding: Operator + AF/EC owners; opening: Program authority, DEC-01/DEC-21); then ticket, plan, Approved, SPEC for W1-01 | `orchestrator`, `igx-architect` |
| 4 | W1-01 accepted | Plan W1-02, W1-03, W1-04, W1-05 (order-independent); execute serially | `igx-implementer` per package |
| 5 | W1-03 and W1-05 accepted (and viable environment) | W1-06 | per section 4 |
| 6 | W1-02, 03, 04, 06 accepted | W1-07: lock write-sets, tests, thresholds, ticket bindings for W2..W9 | per section 4 |
| 7 | EXIT-W1 | Execute environment proof (owner per DEC-03), then GATE-II-ARCH decision (authority per DEC-01) | UNKNOWN |
| 8 | ENTRY-W2 open | W2-01, then W2-02; then W2-03, 04, 05; W2-06 last | per section 4 |
| 9 | EXIT-W2 | W3-01, then W3-02; then W3-03..06 (W3-04 unlocks W4-07 and W6-04) | per section 4 |
| 10 | EXIT-W2 and EXIT-W3, DEC-04 settled | W4-01, then 02; then 03..07 | per section 4 |
| 11 | EXIT-W2/W3/W4 and GATE-II-CORE decision | W5-01, then 02..07 | per section 4 |
| 12 | EXIT-W5 (DEC-06 settled) | W6-01, then W6-02 etc. | per section 4 |
| 13 | EXIT-W6 and telemetry defined (DEC-05) | W7-01, then 02..06 | per section 4 |
| 14 | GATE-II-ADAPTIVE decision; infra authority (DEC-07) | W8-01, then 02..08 (W8-07 after DEC-08) | per section 4 |
| 15 | GATE-II-ENTERPRISE decision | W9-01, then 02..07; AC acceptance; independent AC-14; gate decision; record; W9-08 | per section 4, independent parties (DEC-10) |

Between steps: update the register row for each accepted package only through an approved ticket scope (section 4 step 10).

## 8. Decision/gap register

Owner column: "Operator" means the human operator; no agent is the owner. Recommended options respect the master plan and are proposals only.

**Decision status (2026-12-04).** Operator-decided (option A, recorded in `governance/tickets/T-IGX-079-G.md`, merged): DEC-01, DEC-02, DEC-03, DEC-07, DEC-12, DEC-21. Resolved in this plan: DEC-14. All others are **adopted as plan defaults** (Operator instruction 2026-12-04: "take the recommended options autonomously"): each default is applied in the per-package plans and becomes binding only when the owning ticket receives its digest-bound `Approved:` line. Defaults: DEC-04 W1-07 binds canonical Budget owner paths, any W4-07/W5-07 split is an approved amendment without renumbering; DEC-05 W7 telemetry = named W6 outputs listed by W1-07; DEC-06 ENTRY-W6 = EXIT-W5; DEC-08 II-FIND-11/12 closed by W0-06 owner acceptances, rechecked at ENTRY-W8; DEC-09 two publications (W9-07 dossier, W9-08 record), EXIT-W9 owner = Operator; DEC-10 internal independence = `independent-quality-auditor` fresh session, external parties named in the ticket before `Approved:`; DEC-11 REG:52 corrected inside the T-IGX-079-F write-set; DEC-13 W1-07 acceptance precedes every W2+ `Approved:`; DEC-15 exit-evidence template and thresholds in W1-07; DEC-16 package edges only; DEC-17 tickets reserved T-IGX-120..130 (section 10), Coordinator = `orchestrator`; DEC-18 custody in W1-05; DEC-19 edge count during W0-06 review; DEC-20 W0-05/W0-06 stay on existing tickets.

| ID | Question | Why it blocks | Owner/authority | Recommended | Blocks |
|---|---|---|---|---|---|
| DEC-01 | MP section 8 names an owner per gate (ENTRY: Program authority; ARCH: Platform Architecture; CORE: Execution/Cognition/Orchestration; ADAPTIVE: Tools/Verification/AHI; ENTERPRISE: Capacity/Security/Execution; MP:3232-3236), but does not say who decides to open the gate; MP:156 says only "proper authority" (MP:122-125,156) | A gate cannot be opened or recorded without a named deciding authority and its relation to the section 8 owner | Operator (MP:109 for ENTRY binding only) | Operator confirms in an approved MP amendment (W0 documentation scope) whether the section 8 owner is the opening authority, or names another; until then opening authority stays UNKNOWN and gates stay closed | W2 (ARCH), W5 (CORE), W8 (ADAPTIVE), W9 (ENTERPRISE), W1 (ENTRY) |
| DEC-02 | MP header says FINAL DRAFT pending ratification, no Approved line (MP:16,20); REG:37,41 says ratified by OD-INTELLIGENCE-01 at R3.1; revision labels differ (REG:11,17 vs MP:15) | Which document governs and at what revision when packages are bound | Operator | Operator records one ratification fact and revision; until then treat MP as FINAL DRAFT and this plan as DRAFT | All; first needed at W0-06 and any new ticket |
| DEC-03 | Who owns the executable environment qualification proof (5 trials, MP:3403-3409) before W2? W0-05 owns the plan only; it is not a 70th package (MP:156,3411) | ENTRY-W2 requires ENV-QUALIFIED; no owning package or ticket | Operator (environment authority) | Authorize a separate ticket/scope (not a renumbered package, MP:3415) owned by one named role, run after EXIT-W1 | W2-01..06 and all later |
| DEC-04 | W4-07 must not rely on future W5-07; MP requires approved split/resequence (MP:86); aggregate limits overlap; ExecutionAuthorityPolicy and canonical Budget not named by path (MP:1330,1540,1834) | Ambiguous owner for aggregate budget; acceptance of W4-07 may be unreachable | Operator + W1-07 refinement | Resolve in W1-07: bind owner paths for canonical Budget; if a split is needed, authorize it as an approved amendment without renumbering (MP:3415) | W4-07, W5-07 |
| DEC-05 | What is the W7 "required telemetry" (MP:152,3441) and which package produces it? | W7 entry unmeasurable | Operator + W1-07 | Define it as named W6 outputs during W1-07; else treat EXIT-W6 as the only entry predicate | W7-01..06 |
| DEC-06 | What are the "relevant earlier mechanisms" for W6 entry (MP:151) versus ENTRY-W6 = EXIT-W5 only (MP:3439)? | Two different entry predicates | Operator | Use section 12 (EXIT-W5); list extra mechanisms explicitly in the W6 tickets | W6-01..08 |
| DEC-07 | W8-01 requires "Infrastructure manifest, worker/claim traces, load curves" (MP:2468) and AC-10 requires proof "on the required infrastructure" (MP:3247); W9-04 is also an AC-10 producer (MP:3247). Core rules freeze the Windows environment: no Docker migration, new vendor integrations or production configuration (intergrax-core C10/C15). INFERENCE: real distributed/multi-worker proof may conflict with the freeze; MP does not say so and no extract confirms it | If the inference holds, the conflict must not be resolved by an agent | Operator | Operator decides before the ADAPTIVE gate: lift the freeze for the scoped infrastructure, or define an in-freeze substitute that still satisfies MP acceptance (MP:2470,2474); escalate if neither | W8-01..03, W9-04 |
| DEC-08 | W8-07 depends on SFX reconciliation (section 4.2) and II-FIND-11/12, unresolved (MP:113) | Consumer contract cannot be bound while findings are open | SFX/SEF owners + Operator | Close II-FIND-11/12 in W0-06 owner acceptances (PROP 9.5); recheck at ENTRY-W8 | W8-07, W9-08 |
| DEC-09 | W9 closure publication: AC-13 via W9-07 pre-decision dossier versus W9-08 separate decision-record publication; second publication SHA? EXIT-W9 owner unnamed (MP:3419,3458) | Closure record owner and SHA binding undefined | Operator (human publication) | Two publications: W9-07 dossier SHA, then W9-08 record SHA; Operator names EXIT-W9 owner | W9-07, W9-08, EXIT-W9 |
| DEC-10 | Identities of the independent evaluator (W6-07), custody/reveal party (W9-01), external reviewer (W9-05), certifier (W9-03, W9-06), gate certifier (W9-08); mapping to repo `reviewer`/`independent-quality-auditor`/G6 unstated (G6 absent from MP:1860-3464) | Independence cannot be shown without named parties | Operator + certification authority | Name parties per package in each ticket; map to `independent-quality-auditor` only where a separate session suffices; external ones remain human | W6-07, W9-01, 03, 05, 06, 08 |
| DEC-11 | REG:52 shows the W0-06 ticket as "-"; T-IGX-079-F exists | Register drift misleads pick-up | Register owner | Correct REG:52 under an authorized W0 documentation scope | W0-06 pick-up (documentation only) |
| DEC-12 | FOUNDATION-ACCEPTED has no named owner or date (REG:33; MP:109,3419); GATE-II-ENTRY opening authority is "Program authority" with unknown identity (MP:3232,121) | GATE-II-ENTRY cannot be recorded | Operator + AF/EC owners (binding); Program authority (opening) | Record owner, evidence set and date when ARCH-FREEZE closes; name the Program authority | W1-01..07 (executable) |
| DEC-13 | W1-07 is the only source of write-sets, tests, thresholds, ticket bindings and approval routes for W2..W9 (MP:220,746,1060,1900); none exist | No package can be planned with files or tests until W1-07 is accepted | Operator (W1-07 approval) | Treat W1-07 acceptance as hard precondition for every W2+ plan; plans before it are scoping only | W2-01..W9-08 |
| DEC-14 | MP:214 chain omits W3; MP:3462 includes it | Wrong path misorders work | None needed | Resolved in this plan: W3 on critical path (section 6). Master plan should be corrected on next authorized amendment | none |
| DEC-15 | "Qualified wave" and "integrated wave evidence" are undefined (MP:156); thresholds ("measurable improvement", "accuracy", "lower token cost") UNKNOWN until W1 | Wave exit cannot be judged | Operator + W1-07 | Define exit evidence template and thresholds in W1-07 | EXIT-W2..W8 |
| DEC-16 | Whole-prior-wave prerequisites (W5-01, W7-01, W8-01, W9-01) versus "exit gate is never a package prerequisite" (MP:156,1578) | Possible redundancy or circularity with gates | Operator | Read as package-to-package edges only (no gate edge); confirm in an amendment | W5-01, W7-01, W8-01, W9-01 |
| DEC-17 | No SPEC names an II-W* ID; ticket number allocation for W1+ and the Coordinator role mapping are unspecified; one active implementation SPEC per roadmap (FX:16) | Cannot start execution flow | Operator | Allocate tickets (T-IGX-<NN>-<L>) per package at ticket step; map Coordinator to `orchestrator` unless Operator names a role; allocate next II-00NN after II-0004 closes | all packages |
| DEC-18 | W3-03 held-out set must be disjoint from W9 final population (MP:1126; section 9) but custody owner for the populations is set in W1-05 | Contamination risk | Operator + W1-05 | Bind custody in W1-05; test disjointness at W3-03 acceptance | W3-03, W7-03, W9-01 |
| DEC-19 | 344 procedural edges stated in PLAN_T-IGX-079-C.md:21 are unconfirmed against MP:3421-3456 | Graph integrity unverified | Operator | Count the section 12 table and package edges once during W0-06 review; record the result | none (informational) |
| DEC-20 | W0-05/W0-06 routing: ticket-only versus File Exchange SPEC; existing II SPECs concern memory and none names II-W* | Unknown route for W0 tail packages | Operator | Keep W0-05/W0-06 on their existing tickets; open a SPEC only if a product path is touched | W0-05, W0-06 |
| DEC-21 | MP:3232 lists II-W1-01 as a producer of GATE-II-ENTRY, while GATE-II-ENTRY is a prerequisite of ENTRY-W1 (MP:3429) and MP:156 says an exit gate is never a prerequisite of a package producing it. Apparent circularity | W1-01 cannot be both a precondition and a product of the gate it needs to start | Program authority (identity UNKNOWN, DEC-01) | Read W1-01's contribution as the read-only/proposal-only part allowed before ENTRY (MP:38); ask the Program authority to confirm that reading | W1-01, GATE-II-ENTRY |
| DEC-22 | Package acceptance "proper authority" is not named per package (MP:156) | Package closure unrecordable | Operator | Adopted default: the Operator accepts each package after an independent audit (DEC-10); the ticket names it before `Approved:` | all packages |
| DEC-23 | No location is defined for gate and environment decision records | Gate records cannot be found or bound | Operator | Adopted default: `docs/project/maintainers/qualification/intelligence_x/gates/`, written only inside the T-IGX-129-A / T-IGX-130-* write-sets | T-IGX-129-A, T-IGX-130-A..F |
| DEC-24 | File Exchange routing for W1+ (extends DEC-17/20) | Unknown execution route | Operator | Adopted default: W1 (documents/evidence only) is ticket-only; W2+ product-path tickets need a SPEC with independent-pass:pre (T13); next II-00NN only after II-0004 closes | W1-01..W9-08 |
| DEC-25 | Where G6 / independent audit applies | Independence evidence unclear | Operator | Adopted default: G6 or `independent-quality-auditor` in a fresh session is required for every T-IGX-130-* gate record and T-IGX-129-A; per package as the ticket states (DEC-10) | gates, ENV-QUALIFIED |
| DEC-26 | T-IGX-130-F (GATE-INTELLIGENCE-CONSUME decision) versus W9-08 (T-IGX-128-H) | Two artifacts for one gate | Operator | Adopted default: 130-F is the Operator GATE-DECISION record; W9-08 publishes the gate record and completes AC-14 (MP:3237) | W9-08, CONSUME |
| DEC-27 | Some package "final acceptance" lines cite AC rows that differ from MP section 8 producers (e.g. W6-06, W7-03, W7-04, W8-01, W8-02) | Gate evidence may be attributed wrongly | Operator + W1-07 | Adopted default: MP section 8 rows govern gate evidence; re-verify each package's AC list at ticket time | W6..W8 |
| DEC-28 | GATE-II-ENTERPRISE precedes W9-04, yet W9-04 is an AC-10 producer (MP:3247) | AC-10 split across a gate | Operator | Adopted default: the gate uses W8-side AC-10 evidence; W9-04 completes AC-10 for AC acceptance; flag in T-IGX-130-E | GATE-II-ENTERPRISE, W9-04 |
| DEC-29 | Live model/provider calls and infrastructure for W1-03, W1-06, W2-06 within the environment freeze (C10/C15) | Spend and vendor scope undefined | Operator | Adopted default: existing configured providers only, no new vendors, call budget set in the ticket before `Approved:` | W1-03, W1-06, W2-06 |

## 9. Verification of this plan

Package count by wave: W0 6, W1 7, W2 6, W3 6, W4 7, W5 7, W6 8, W7 6, W8 8, W9 8 = 69 (6+7+6+6+7+7+8+6+8+8; MP:3415). Each ID appears exactly once as a table row in section 5 (W0 01-06, W1 01-07, W2 01-06, W3 01-06, W4 01-07, W5 01-07, W6 01-08, W7 01-06, W8 01-08, W9 01-08). Verification command for a future checker: grep the section 5 table rows `^| II-W[0-9]-[0-9]{2} ` and expect 69 unique IDs.

Other checks: an independent review verified all 69 headings and dependency fields against the MP (2026-12-04); owners (heading+8), gate rows (MP:3232-3237) and the cross-wave lines were re-read against the MP on the same date. Acceptance, authority and parallelism cells rest on the R1-R3 extracts and a spot-check; re-verify against MP at ticket time. Nothing here is evidence. Open items: DEC-01..DEC-29.

## 10. Launch readiness and sequence

**Meaning of "launch-ready".** Every package has a launch plan (ticket reservation, entry checks, deliverables, acceptance, write-set rule, verification, agents, authority, rollback, escalation) in the three wave-group files. Launching a package still requires its own ticket, plan digest and Operator `Approved:` line (section 4). No gate opens and no implementation starts from this plan.

**Ticket reservations** (re-check free numbers at scaffold time; letters A.. in package order): W1 T-IGX-120-A..G; W2 121-A..F; W3 122-A..F; W4 123-A..G; W5 124-A..G; W6 125-A..H; W7 126-A..F; W8 127-A..H; W9 128-A..H; environment qualification T-IGX-129-A; gate decision records T-IGX-130-A ENTRY, -B ARCH, -C CORE, -D ADAPTIVE, -E ENTERPRISE, -F CONSUME. Existing: W0-05 T-IGX-079-E, W0-06 T-IGX-079-F.

**Ticket renumbering (2026-12-04).** The IX reservations moved from T-IGX-104..114 to T-IGX-120..130: W1 104-A..G -> 120-A..G; W2 105-A..F -> 121-A..F; W3 106-A..F -> 122-A..F; W4 107-A..G -> 123-A..G; W5 108-A..G -> 124-A..G; W6 109-A..H -> 125-A..H; W7 110-A..F -> 126-A..F; W8 111-A..H -> 127-A..H; W9 112-A..H -> 128-A..H; environment qualification 113-A -> 129-A; gate decision records 114-A..F -> 130-A..F. Reason: collision with `agent-env/plans/ENTERPRISE_CAMPAIGN_EXECUTION_PLAN.md:136` (provisional T-IGX-104-A..111-A allocation, 111-A and up reserved) and with the existing `T-IGX-104-A` and `T-IGX-105-A` tickets of other roadmaps; local, unpublished AHE worktree branches `ahe-w1-b01-t107`..`ahe-w1-b01-t111` (observed 2026-12-04) also target T-IGX-107-A..111-A. Only IX reservations changed.

**Launch sequence (L-stages).** Each stage starts when the previous one's trigger is recorded.

| Stage | Trigger (all required) | Action | Who |
|---|---|---|---|
| L0 | now | Operator statements R0, R4-R11 (`.tmp/session/II-ORCH-20261204/079F/OWNER_ACCEPTANCE_BRIEFS.md`) | Operator |
| L1 | L0 | Checkpoint `II-W0-C-OWNER-ACCEPTANCES-01` + `Approved:` on digest `c89c189c...` in T-IGX-079-F; independent review | implementer, reviewer, Operator |
| L2 | EVOL-X A8, TEN-IDENTITY/FINAL, ENT-A-PRD-01 owner dispositions; formal G6 | Close W0-05 (T-IGX-079-E) | external owners, auditor, Operator |
| L3 | L1 + L2 | Execute W0-06 (T-IGX-079-F): roadmap/SFX/SEF overlays, REG:52 fix; EXIT-W0 | implementer, reviewer, auditor |
| L4 | EXIT-W0 + ARCH-FREEZE formally closed (other roadmap) | FOUNDATION-ACCEPTED record + GATE-II-ENTRY decision (T-IGX-130-A) | Operator, independent verification |
| L5 | L4 | W1 tickets T-IGX-120-A..G: W1-01, then W1-02..05, W1-06, W1-07 | per section 4 |
| L6 | EXIT-W1 | T-IGX-129-A environment qualification; GATE-II-ARCH (T-IGX-130-B) | implementer, auditor, Operator |
| L7 | L6 | W2 -> W3 -> W4; GATE-II-CORE (130-C) | per section 4 |
| L8 | GATE-II-CORE | W5 -> W6 -> W7; infra/freeze decision (DEC-07); GATE-II-ADAPTIVE (130-D) | per section 4, Operator |
| L9 | GATE-II-ADAPTIVE | W8; GATE-II-ENTERPRISE (130-E) | per section 4 |
| L10 | GATE-II-ENTERPRISE | W9-01..07; AC-01..13; AC-14 independent; GATE-INTELLIGENCE-CONSUME (130-F); W9-08; EXIT-W9 | per section 4, external parties |

**First executable step for agents:** L1 (documentation-only ticket edit), as soon as the Operator gives L0. First product-code step: L5 W1-01 read-only inventory under GATE-II-ENTRY.

**External critical blockers outside this roadmap:** ARCH-FREEZE formal closure; EVOL-X A8 accepted baseline; TENANT-X TEN-IDENTITY/FINAL; ENT-AUDIT-X ENT-A-PRD-01.
