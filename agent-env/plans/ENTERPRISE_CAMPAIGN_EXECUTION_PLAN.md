# Enterprise Campaign (EC) Execution Plan — ARCHIVED

> Historical planning and evidence provenance only. Superseded as EC product entry upon acceptance of [Enterprise Campaign product roadmap](../../docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_ROADMAP.md). No orchestration rule, execution queue, model/role assignment, old publication restriction or routine authorization procedure in this archived text is binding. Historical decisions and evidence below are retained verbatim; actual authority remains in its source records and the current shared policy hierarchy.

Status: READY FOR EXECUTION (EC-P-00 and EC-P-00b executed 2026-12-04; OD-EC-P2-SCOPE DECIDED 2026-12-04; zero open Operator decisions for starting; no implementation task started)
Baseline: `development @ 7f562afd3` (pre-flight SHA). This revision (v2) is published to development under Operator instruction D18, which supersedes v1.
Author role: igx-architect (planning only). Nothing in this plan grants G6, IIAC or FRZ. Every new ticket needs a plan digest and an `Approved:` line (Operator, or operator-delegate with `Delegation:`) BEFORE implementation (`governance/tickets/README.md:1-56`). An implementer never writes its own `Approved:` line.
Conventions: citations are `path:line` (paths relative to repo root unless prefixed). Line anchors were re-verified at 7f562afd3 (about 85 citations OK; fixes in section 0). `UNKNOWN(Uxx)` = not verifiable from files read; see section 8. No agent claims G6, IIAC or FRZ anywhere in this plan.

Path aliases:
- ROADMAP = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- EQO = `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/`
- T5 = `.tmp/session/ec-orch/` (orchestrator session state)
- GT = `governance/tickets/`
- TERMINAL_REPORT.json = `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_01/TERMINAL_REPORT.json` (full path; the shorthand always means this file)

---------------------------------------------------------------------------------------------------
## 0. Pre-flight results (EC-P-00, EC-P-00b), 2026-12-04

Facts verified by the orchestrator with git on origin/development 7f562afd3.

- Baseline: ed7322dc8 is an ancestor of origin/development (PASS).
- Ticket ids taken since plan v1:
  - `T-IGX-104-A` = "EC-0009 independent verification and acceptance of a green development candidate carrying the EC-0007 R04 repair".
  - `T-IGX-105-A` = "AHE W2 Propose-Probe-Compose: plan and ticket preparation".
  - There are no tickets above 105 yet.
  - File Exchange `0009-ec-0007-r04-repair-acceptance-on-green-development` is published (commit c7bb093f1, REPORT Status COMPLETE). It supersedes the EC-0007 candidate 2fecb00 (in RECOVERY, CI_FAILURE:Regression gate) for acceptance.
- Rule change (D19): the plan no longer pre-assigns ticket numbers. Every "new ticket" is created with the next free `T-IGX-<NN>-A` id read from origin/development at creation time. The next free File Exchange id is 0010. Provisional ids of plan v1 map to names as follows:

| Name | Meaning | Task | Former provisional id |
|---|---|---|---|
| NEW-P3 | Production GovernanceService composition (P3 re-ticket) | EC-P-05 | 102-A / 104-A |
| NEW-PRELLM | Pre-LLM default-allow provenance stamp | EC-P-13 | 105-A |
| NEW-NEXUS | R01 nexus import fix | EC-P-07 | 106-A |
| NEW-STORE | Durable store composition for GCA host replay/metrics | EC-P-11 | 107-A |
| NEW-DEF | Definitions of R15-R18, R20 | EC-P-17 | 108-A |
| NEW-TRIAGE | Triage of the 4 pre-existing failures | EC-P-20 | 109-A |
| NEW-CLOSE | EC closure evidence pack | EC-P-23 | 110-A |
| NEW-REPLAY | Contingency ticket for REPLAY-X fixes outside the 098-B write set | EC-P-10 | 111-A |

- R04: the EC-0009 REPORT is COMPLETE on green development. EC-P-01 is SUPERSEDED, no action, because the P1 branch is withdrawn and EC-0009 covers the R04 repair. EC-P-02 is "Coordinator acceptance confirmation of EC-0009 via `file_exchange_accept.py`, read-only". The R04 row shows EC-0009 as its evidence.
- CI (gh run list, 2026-12-04): the Regression gate is green on push for 10db2bee6 and 6ccbef3af; File Exchange is green on 3334f1706, 6554751a6 and 13801e268. The EVOL-X A-11 gate (D01, EC-P-21) is therefore PROBABLY CLEARED; EC-P-21 re-confirms it on the acceptance SHA. U16 resolved.
- SCHED-01: pin 433ff5fb9 is an ancestor of origin/development, and no commit touched `intergrax/runtime/scheduling` since the pin. U13 resolved.
- The 4 pre-existing failures (U11). Last-touch commits:
  - `test_runtime_context_governance.py`: e4f2113f1, "fix(execution): close agent plugin governance gaps", 2026-09-10.
  - `test_reference_harness_strict.py`: c5b012f55, 2026-09-20.
  - `test_gov_x2_r3_post_run_tenant_contract.py`: 2d6a9d27a (T-IGX-043-A A7), 2026-11-19.
  - The commits that introduced `dependency_concurrency_admission` in `intergrax/` are 3306d7c1e (2026-11-17), e79f17f8a and bee38a76b.
  - U11 is PARTIAL: owner candidates are listed; EC-P-20 confirms the owners.
- EC-P-00b result:
  - Commit 457210625 touches `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py` and `governance/tickets/T-IGX-097-B.md`.
  - Commit abe86bc79 touches `agents/external_contractor_adapter/tests/test_strict_host_dependency_injection.py`.
  - The approved 097-B write set (097-B:21-26) is tests and ticket only. The production file appears only in the "Proposed OD-EC-02-01 residual scope (not approved)" (097-B:49-80 is the whole "Proposed residual scope" section; :53-59 is the production write set, :61-68 the tests/ticket write set).
  - Result: OUT OF APPROVED SCOPE. Escalated as Operator decision OD-EC-P2-SCOPE: either approve the 097-B proposed residual write set (:53-59), or drop 457210625 and keep only the test commit.
  - EC-P-03 stayed blocked on that decision.
  - OD-EC-P2-SCOPE: DECIDED 2026-12-04 by the Operator in chat, verbatim "Zatwierdzam zakres" = APPROVE the 097-B residual write set (production :53-59, tests/ticket :61-68 of the pre-decision ticket). Recorded in `GT/T-IGX-097-B.md` (approval line, merged write set, heading no longer "(not approved)"). 457210625 is in approved scope and is not dropped. EC-P-03, EC-P-04 and EC-P-12 are released into their normal waves; EC-P-03 still needs an Operator push of `ec-orch/t6-mse` @ 457210625. There are zero open Operator decisions for starting.
- Line anchors (U-anchors): about 85 citations were verified OK at 7f562afd3. Fixes applied: the earlier-session plan citation (`dazzling-hatching-minsky...md`) is not in the repo and was removed; `GT/README.md:1-57` is now `:1-56`; the shorthand `TERMINAL_REPORT.json` is expanded to its full path (path aliases).
- U01-U05 (R15-R18, R20): CONFIRMED UNDEFINED IN REPO. A repo-wide grep for `EC04-R15..R20` matches only TERMINAL_REPORT.json:22-27 (dispositions) and `ec_acceleration_04_delta_02/ARCHITECTURE_RECOVERY_PACKAGE_0.json`. EC-P-17 (NEW-DEF) is the only path to a definition; it needs the source author or the Operator to supply the text.
- U06 (R19): PARTIAL. Package 0 = EC04-R01 + EC04-R19 (`GT/T-IGX-098-A.md:5`; `ARCHITECTURE_RECOVERY_PACKAGE_0.json:4`). The likely content is at 098-A:5 ("register corrective owner ticket bindings per OD; preserve OTLP/P2C/R6 and historical evidence"), but it is not stated as the definition.
- U15: PARTIAL. R11 = LKW replay disposition (098-B:38). R05-R09 are lumped together (097-B:90). R13 work is per finding id (186 ids, `W4_186_ACCOUNTING.jsonl`). TERMINAL_REPORT.json:19-20 records R12 PASS and R13 PASS at delta-01 (added to the R12 and R13 rows).
- U10: the candidate detail sources are `EQO_WAVE*_MANIFEST.md` and `orchestration/EQO_EXECUTION_CHECKPOINT.json`. EC-P-22 reads them.

---------------------------------------------------------------------------------------------------
## 1. Scope and sources

### 1.1 Scope
In scope: delivering EC04 requirement packages R01-R20 (tickets 098-A, 098-B, 098-C, 098-D, 098-E, 097-B), accepting the EC-0007 candidate verification chain, checking and then publishing the P2 work (097-B) once its scope is settled, re-ticketing and re-verifying the P3 work (NEW-P3), commissioning independent audits, and the closure evidence pack for the EC portion of the parent roadmap.
Out of scope: EVOL-X (external gate, D01), ARCH-FREEZE (owned by the Arch-Freeze roadmap), SCENARIO-* (gated until after the freeze), SDD mechanism changes, new enrollments (K6/K7 unchanged), new vendors, Docker, production configuration, live provider qualification (PROD-Q live slice, Dimension B).

### 1.2 Hard constraints (carried from the task statement and core rules)
- Tier boundaries: `intergrax/` must not import `agents/` or `applications/`; `agents/` must not import `applications/` (`AGENTS.md` hard boundaries).
- Commit rights: only `may_commit` roles; implementer commits on its own worktree branch with `Ref: governance/tickets/T-IGX-<NN>-<L>.md`; orchestrator `may_commit: false`; push, PR, merge are Operator-only except the single push that publishes this plan (D18) (`agent-env/rules/intergrax-core.md` Autonomy).
- A task closes only via its own acceptance criterion in section 4; File Exchange tasks close via Coordinator acceptance: `scripts/governance/file_exchange_accept.py` (read-only; exit 0 ACCEPTED, 2 OPEN, 3 RECOVERY, 1 invalid; required workflows "Regression gate" and "File Exchange", `push` runs only; `file_exchange_accept.py:1-45`).
- Published SPEC/REPORT are immutable; a changed task gets a new ID; at most one active implementation SPEC per roadmap (`coordination/README.md:1-63`).
- Test budget: one `uv run pytest`/`ruff` per verification step; no parallel uv/python/pytest (`intergrax-core.md` Test budget).

### 1.3 Source list (all read; line anchors as cited)
| Source | Used for |
|---|---|
| Orchestrator-verified git facts, `origin/development @ 7f562afd3`, 2026-12-04 (plan v1 facts were taken at ed7322dc8) | existing tickets (100-A, 101-A, 102-A, 103-A, 104-A, 105-A; 104-A and 105-A were taken since v1); no 102-B, none above 105; `coordination/enterprise-campaign/` 0001..0009 (0009 = `0009-ec-0007-r04-repair-acceptance-on-green-development`, c7bb093f1); 0008 published by 707e0b0a6; P1/P2/P3 not on origin |
| ROADMAP :127-156, :246-280, :292-361, :388-553 | stage table, lifecycle, closure rules, Path B |
| EQO `EQO_MASTER_COMPLETION_PLAN.md:1-31` | index only; points to Cursor plan `eqo_closure_master_7499b85e.plan.md` (not in repo, U10) |
| EQO `EQO_MASTER_CLOSURE_MATRIX.md:60,96,110,144,196,201-231` | C01-C25, terminal `EQO_NOT_CLOSED_EXACT_BLOCKERS` (:96) |
| EQO `EQO_MASTER_COMPLETION_WBS.json` (151 tasks; W7/W8/W9 at :4431-4669) | WBS distribution |
| EQO `EQO_MASTER_DEPENDENCY_DAG.json:4-22` | critical_path_eqo |
| EQO `EQO_A_REM_REMAINING_EXECUTION_ROADMAP.md:5-18` | ARCH-FREEZE RW train (EQO-W2-01..13), external |
| EQO `EC_ACCELERATION_02_OPERATOR_DECISION_PACKET.md:1-17` | OD-EC-02-01/02/03 |
| EQO `runs/ec_acceleration_04_delta_01/TERMINAL_REPORT.json:7-44`, `OPERATOR_DECISION_REGISTRATION.md`, `PACKAGE_AB_QUALIFICATION.json` | R01-R20 dispositions (R15-R19 NOT_RUN, R20 PASS, :22-27), binding decisions of 2026-11-29 |
| EQO `runs/ec_acceleration_04_delta_02/PACKAGE_C_QUALIFICATION.json:3-11`, `ARCHITECTURE_RECOVERY_PACKAGE_0.json`, `PACKAGE_D_W4_OWNER_DELIVERY_*` | package C, 0, D state |
| GT `T-IGX-098-A/B/C/D/E.md`, `T-IGX-097-B.md`, `T-IGX-100-A/101-A/102-A/103-A.md`, `GT/plans/PLAN_T-IGX-102-A.md` | ticket state, write sets |
| `coordination/enterprise-campaign/0001..0008` | published exchange record |
| T5 `EC_REQUIREMENT_REGISTER.md`, `E1_PUBLICATION_PACKAGE.md`, `T5_SCHED01_AUDIT_COMMISSION.md`, `T-IGX-102-A.draft.md`, `PLAN_T-IGX-102-A.draft.md` | orchestrator working state (P1/P3 material is superseded by D16/D17) |

### 1.4 Coverage statement
Legend: EC = in EC scope (has a task); DONE = done/closed (evidence cited, no task); EXT = external (owned elsewhere, tracked only); GATED = blocked until a named predecessor; HIST = rejected/superseded lineage (history, no action).

#### 1.4.1 Parent roadmap section 3 stages (ROADMAP :388-553)
| Stage / row | Line | Status in file | Class | Task |
|---|---|---|---|---|
| All rows with closed status not listed below | :388-553 | CLOSED variants | DONE | none (verified only by EC-P-22 sweep) |
| SCHED-01 | :441 | `[ ] SCOPED EVIDENCE - READY FOR AUDIT`, pin 433ff5fb9 | EC | EC-P-19 |
| TRACE-X residual row 1 | :451 | `OPEN RESIDUAL - READY FOR AUDIT` | EC (owner UNKNOWN U08) | EC-P-21 |
| TRACE-X residual row 2 | :460 | `OPEN RESIDUAL - READY FOR AUDIT` | EC (owner UNKNOWN U08) | EC-P-21 |
| REJECTED / superseded lineage rows | :477-:529 | history | HIST | none |
| PROD-Q | :534 | `CLOSED BY OPERATOR - SCOPED`; live qualification NOT QUALIFIED | EXT (Dimension B, ROADMAP :250-259, :278-280) | none; EC must not claim live slice |
| ARCH-FREEZE | :549 | `[ ] FINAL / MANDATORY` | EXT (Arch-Freeze roadmap) | EC-P-21 tracks the gate only |
| SCENARIO-FACTORY-X | :550 | `PLANNED / MANDATORY` | GATED (post ARCH-FREEZE, ROADMAP :268) | none (not planned) |
| SEF-X | :551 | `PLANNED / MANDATORY` | GATED | none |
| SCENARIO-READINESS-X | :552 | `PLANNED / MANDATORY` | GATED (ROADMAP :269) | none |
| SCENARIO-GATE | :553 | `BLOCKED` | GATED (ROADMAP :270) | none |

#### 1.4.2 EQO master-plan items
| EQO item | Source | Class | Task / rationale |
|---|---|---|---|
| C01-C25 closure matrix, terminal `EQO_NOT_CLOSED_EXACT_BLOCKERS` | CLOSURE_MATRIX :96, :201-231 | EC contributes inputs; closure itself Operator/certifier-only (`orchestration/EQO_ROADMAP_REMAINING.md:35`) | EC-P-23 evidence pack; no EQO_CLOSED claim |
| WBS W0 (5) | WBS.json | DONE/EQO-owned | not re-scoped (U10: Cursor plan missing) |
| WBS W2 (13) ARCH-FREEZE RW train EQO-W2-01..13 | A_REM_REMAINING :5-18 | EXT | tracked by EC-P-21 |
| WBS W3 (96) AUD workstreams | WBS.json | EQO-owned, GATED on EVOL-X/Arch-Freeze | not scoped by EC |
| WBS W4 (6) package D owner delivery | `PACKAGE_D_W4_OWNER_DELIVERY_*` | EC (R13) | EC-P-14 |
| WBS C (6), E (6) | WBS.json; `PACKAGE_AB_QUALIFICATION.json` | EC (packages A/B/C/E) | EC-P-07..16 |
| WBS X (8), CL (1), RV (1) | WBS.json; DAG :4-22 | EQO-owned, GATED | none |
| WBS W7 (4), W8 (3), W9 (2); FCS, M3 | WBS.json :4431-4669; DAG :4-22 | GATED (critical path via FCS and M3 to W9-02; CLOSURE_MATRIX :96 W9-01 waits W8-CLS) | none |
| `EC_ACCELERATION_02` OD-EC-02-01/02/03 | DECISION_PACKET :1-17 | DONE (registered 2026-11-29, OPERATOR_DECISION_REGISTRATION.md) | cited in 097-B :15 (scope approval disputed, see D09/D18) |
| R01-R20 packages 0, A, B, C, D, E | TERMINAL_REPORT.json:7-44 | EC | section 2 |

---------------------------------------------------------------------------------------------------
## 2. Requirement register R01-R20

Definitions below are reconstructed from ticket scope lines and TERMINAL_REPORT.json:7-44. Authority column: A = Operator decision (OD-EC-02-0x / registration of 2026-11-29); O = Operator-only action; AUD = formal G6/IIAC audit commissioned, never attested by agents.

| Req | Definition (cite) | Package / ticket | Write set (cite) | Current state (evidence) | Remaining work | Authority |
|---|---|---|---|---|---|---|
| R01 | Architecture recovery gate (package 0) (`GT/T-IGX-098-A.md:51`) | 0 / 098-A | `GT/T-IGX-098-A.md:17-30` | Recovery commit 5dff31b55 (:51); nexus import failure on `memory_provider_admission.py` (:54); in_progress (:42) | Nexus fix via NEW ticket NEW-NEXUS (D02); then 098-A closure | Operator approval of new ticket |
| R02 | Package A requirement (strict GCA startup scope) (`GT/T-IGX-098-C.md:17-25`) | A / 098-C | `GT/T-IGX-098-C.md:17-25` | validation_complete (:90-92); EC-0007 checkpoint :123-131 | Formal audit commission (EC-P-16) | AUD |
| R03 | Package A requirement (`GT/T-IGX-098-C.md:27-88`) | A / 098-C | same | validation_complete | Formal audit commission (EC-P-16) | AUD |
| R04 | Strict GCA startup lifecycle repair (`GT/T-IGX-098-C.md:94-122`, OD-EC-R04-LIFECYCLE-REPAIR-01) | A / 098-C | same | CP01 RED replayed on baseline; EC-0007 candidate 2fecb00 in RECOVERY (CI_FAILURE:Regression gate); EC-0009 REPORT COMPLETE on green development (c7bb093f1) | R04 acceptance evidence = EC-0009 (`0009-ec-0007-r04-repair-acceptance-on-green-development`, D16); confirm via EC-P-02; document CP01 deviation (D03, EC-P-08) | A + Coordinator |
| R05-R09 | Package B requirements (`GT/T-IGX-097-B.md:19-26`; lumped together at :90; ownership split OTLP/COMPAT/W4/EDER :28) | B / 097-B | tests only (:19-26); "Proposed residual scope" :49-80 (production proposal :53-59, tests/ticket :61-68) | line 15 lists only OD-EC-02 ids; heading :49 says "(not approved)"; in_progress (:94). P2 exists only on local branch `ec-orch/t6-mse` @ 457210625 (abe86bc79 tests, 457210625 fix + 097-B checkpoint); verifier EC-T6-V3 PASS-SCOPED (pytest 37 passed, 1 failed = documented GCA smoke residual) | EC-P-00b found 457210625 outside :21-26 (Operator decision OD-EC-P2-SCOPE); P2 publication (EC-P-03); heading text fix (D09) and consumer follow-up (EC-P-12); acceptance only when R05-R09 complete (EC-P-04) | A (scope of :49-70 disputed) |
| R10 | REPLAY-X red mechanical gates (`GT/T-IGX-098-B.md:44,52`) | C / 098-B | `GT/T-IGX-098-B.md:17-25` | in_progress; checkpoints :38-52; PACKAGE_C_QUALIFICATION.json:3-11 | Red gate diagnosis (D05, EC-P-10) | A |
| R11 | Package C: LKW replay disposition (`GT/T-IGX-098-B.md:38`; `coordination/enterprise-campaign/0004`, `0005`) | C / 098-B | same | Disposition published and verified (0004, 0005) | Close within 098-B after EC-P-10 | Coordinator |
| R12 | The 098-B test contract (`GT/T-IGX-098-B.md:29-32`) | C / 098-B | same | in_progress; TERMINAL_REPORT.json:19-20 records R12 PASS at delta-01 | Satisfy and verify the :29-32 contract (EC-P-10); no source ties durable stores to it (U17) | A |
| R13 | Package D: W4 owner delivery; histogram 30/57 (`GT/T-IGX-098-D.md:56`) | D / 098-D | `GT/T-IGX-098-D.md:15-23` | in_progress per ticket; `PACKAGE_D_W4_OWNER_DELIVERY_*`; TERMINAL_REPORT.json:19-20 records R13 PASS at delta-01; work is per finding id (186 ids, `W4_186_ACCOUNTING.jsonl`) | Batches under 098-D (D06, EC-P-14); batch scoping UNKNOWN U15 | A |
| R14 | Package E (`GT/T-IGX-098-E.md:29-53`) | E / 098-E | per ticket | Apply commit 9b456ca7c; validation_complete | Formal audit commission (EC-P-15) | AUD |
| R15 | CONFIRMED UNDEFINED IN REPO (U01). TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | UNKNOWN (NOT_RUN) | Definition task EC-P-17 | O (Operator confirms definition) |
| R16 | CONFIRMED UNDEFINED IN REPO (U02). TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | UNKNOWN (NOT_RUN) | EC-P-17 | O |
| R17 | CONFIRMED UNDEFINED IN REPO (U03). TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | UNKNOWN (NOT_RUN) | EC-P-17 | O |
| R18 | CONFIRMED UNDEFINED IN REPO (U04). TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | UNKNOWN (NOT_RUN) | EC-P-17 | O |
| R19 | Package 0 = EC04-R01 + EC04-R19 (`GT/T-IGX-098-A.md:5`; EQO `runs/ec_acceleration_04_delta_02/ARCHITECTURE_RECOVERY_PACKAGE_0.json:4`); likely content at 098-A:5 but not stated as the definition (U06 PARTIAL); G6/IIAC open (`GT/T-IGX-098-A.md:57`). TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | 0 / 098-A | `GT/T-IGX-098-A.md:17-30` | open (NOT_RUN) | Define from sources (EC-P-18) then audit commission | AUD |
| R20 | CONFIRMED UNDEFINED IN REPO (U05). TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | PASS recorded without a located definition | Definition still needed to substantiate PASS; confirm via EC-P-17 | O |

Note: R05-R09 and R10-R12 are grouped where the tickets do not split them; per-requirement split is UNKNOWN beyond the ticket scope lines (U15 covers the same gap for R13).

---------------------------------------------------------------------------------------------------
## 3. Decision log

Blanket authority for rows D01-D19, except where a row says otherwise, is the verbatim Operator statement of 2026-12-04: "Wykonaj wszystkie kroki autonomicznie. Wszystkie decyzje zaakceptuj jako domyślne". It authorizes the defaults below. It does NOT authorize agent attestation of G6/IIAC/FRZ, SDD mechanism changes, or any push/PR/merge. The blanket default also does not cure a factual mismatch in a source (D09, D18). The push that publishes this plan rests on a separate Operator chat instruction (quoted in D18).

| Id | Question | Default taken | Authority | Consequence |
|---|---|---|---|---|
| D01 | EVOL-X A-11 clearing | Tracked as an external gate (T-IGX-101-A); EC never edits EVOL-X | Operator statement | Any task needing A-11 cleared waits; EC-P-21 only records gate state |
| D02 | R01 nexus import in `intergrax/applications/_shared/memory_provider_admission.py` (098-A:54) | New dedicated ticket NEW-NEXUS (id allocated at creation, D19), not a wider 098-A write set | Operator statement | 098-A write set unchanged; one extra ticket (EC-P-07) |
| D03 | R04 CP01 RED replayed on baseline | Accepted as documented deviation | Operator statement | EC-P-08 records it; no code change; Coordinator acceptance still needed |
| D04 | R15-R18, R20 undefined | Reconstruct from EQO sources, else UNKNOWN plus definition task | Operator statement | EC-P-17; they cannot reach acceptance before definitions are approved |
| D05 | REPLAY-X red gates | Diagnosis task inside 098-B write set; if fix outside it, new ticket | Operator statement | EC-P-10; possible new ticket NEW-REPLAY (id allocated at creation, D19) |
| D06 | R13 granularity | Worked in batches under 098-D | Operator statement | EC-P-14 sub-batches; each batch has its own plan digest |
| D07 | SCHED-01 | Commission an independent SCHED-01 auditor | Operator statement | EC-P-19; auditor session distinct from implementer/verifier; agent never attests |
| D08 | Pre-LLM default-allow decision (working name "102-B", which never existed) | Ticket NEW-PRELLM that stamps bundle provenance (id allocated at creation, D19) | Operator statement | EC-P-13; id allocated at creation (D19) |
| D09 | 097-B approval state: line 15 lists only the OD ids, heading :49 says "(not approved)" | Heading text fix only after OD-EC-P2-SCOPE is decided (EC-P-00b result, section 0). Approval of :49-80 is never inferred from the line 15 wording | Operator statement (limited; does not cure the mismatch) | Edit confined to `GT/T-IGX-097-B.md`, done by the implementer in EC-P-12 after OD-EC-P2-SCOPE; EC-P-00b found paths outside :21-26, so the Operator decision is required |
| D10 | GCA host replay/metrics stores | In-memory store not acceptable in production; durable-store composition ticket NEW-STORE before any future GCA host wiring | Operator statement (Operator default only, U17) | EC-P-11 is its own task and a prerequisite only for future GCA host wiring; it is not a dependency of EC-P-10 or EC-P-12 |
| D11 | 4 pre-existing failures on development | Triage task; owner identified from git history | Operator statement | EC-P-20 triage task; owner candidates listed in section 0 (U11 PARTIAL), EC-P-20 confirms them; no code change until the owner is identified |
| D12 | R02, R03, R14 | Formal G6/IIAC audits commissioned; agents never attest | Operator statement | EC-P-15, EC-P-16 |
| D13 | R19 | Defined from the sources | Operator statement | EC-P-18 |
| D14 | Ticket gate | Every item needs a new ticket with plan digest and `Approved:` before implementation | Operator statement + `GT/README.md:1-56` | Ticket drafting is a gate task inside each implementation task |
| D15 | Operator-delegate approvals | Separate signing session (IIAC Amendment 01, process_enforced) | Operator statement + prior record | Plan approvals signed by a session distinct from author and implementer |
| D16 | Former N1: published EC-0008 collides with the orchestrator's P1 (`ec-orch/t2-ec0008`) | EC-0009 (`0009-ec-0007-r04-repair-acceptance-on-green-development`, c7bb093f1, REPORT COMPLETE, ticket T-IGX-104-A) supersedes the EC-0007 candidate 2fecb00 (RECOVERY, CI_FAILURE:Regression gate) for acceptance; EC-0008 (707e0b0a6) stays the earlier record. The P1 branch is withdrawn, never published. EC-P-01 is SUPERSEDED, no action. EC-P-02 = Coordinator acceptance confirmation of EC-0009 via `file_exchange_accept.py`, read-only. R04 evidence = EC-0009 | Operator statement | Next free File Exchange id is 0010. Resolves U14 |
| D17 | Former N2/N3/N4: P3 (production GovernanceService composition, branch `ec-orch/t7-102a-impl`) collides with existing T-IGX-102-A (EC-0008 verification, plan digest 1f9a82cc..., `GT/T-IGX-102-A.md`, `GT/plans/PLAN_T-IGX-102-A.md`); 103-A is taken; 102-B never existed; 104-A and 105-A are now taken by other work (section 0) | P3 is re-ticketed as NEW-P3 (formerly 102-A/104-A) with a fresh plan file and digest and a new `Approved:` line from a separate signing session (D15). The verified commits are rebased onto development with the ticket renamed to the id allocated at creation (D19); the product diff stays identical and is re-verified by a distinct verifier. Old local branches are not published. The plan pre-assigns no ticket numbers | Operator statement | EC-P-05/06; one extra approval cycle; names in section 0. Resolves U09 |
| D18 | P2 = branch `ec-orch/t6-mse` @ 457210625, ticket T-IGX-097-B, R05-R09 Package B partial (abe86bc79: tests for strict host authorization-boundary materialization, 2 new cases; 457210625: the strict GCA runtime materializer attaches the host `MeaningfulSideEffectAuthorizationBoundary` and fails closed when absent, plus 097-B checkpoint). Verifier EC-T6-V3: PASS-SCOPED | Push authority is the Operator's chat instruction, verbatim: "wszystkie zmiany zakomituj, wypchnij na development i wróć do mnie w momencie, kiedy pełna roadmapa w formie planu będzie gotowa". It covers publishing this plan only. P2 is NOT published with the plan. EC-P-00b result: 457210625 touches the production file `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py`, which is outside the approved 097-B write set (097-B:21-26) and appears only in the "Proposed OD-EC-02-01 residual scope (not approved)" (:49-80; production write set :53-59). Escalated as OD-EC-P2-SCOPE: either approve the 097-B proposed residual write set (:53-59), or drop 457210625 and keep only the test commit abe86bc79 | Operator chat instruction (plan push only); P2 scope = Operator decision OD-EC-P2-SCOPE | EC-P-03 = P2 publication, blocked on OD-EC-P2-SCOPE plus an Operator push. OD-EC-P2-SCOPE gates EC-P-03/04/12 only. EC-P-04 depends on EC-P-12. Resolves U07 |
| D19 | Ticket ids | Ticket ids are allocated at creation: every "new ticket" takes the next free `T-IGX-<NN>-A` id read from origin/development at creation time; the plan uses the names NEW-P3, NEW-PRELLM, NEW-NEXUS, NEW-STORE, NEW-DEF, NEW-TRIAGE, NEW-CLOSE, NEW-REPLAY (mapping in section 0) | Operator statement (104-A and 105-A were taken since plan v1) | K1 re-check immediately before each ticket file is written; next File Exchange id 0010 |

### 3.1 Open decisions
Zero open Operator decisions for starting. OD-EC-P2-SCOPE is DECIDED (2026-12-04, approve residual scope; section 0). U07, U09, U13, U14 and U16 are resolved.

---------------------------------------------------------------------------------------------------
## 4. Task catalogue

Type codes: IMPL implementation, VER verification, AUDC audit-commission, PUB publication, DEF definition. Every IMPL task on a new ticket carries an embedded "ticket gate": draft ticket (Scope, Plan digest, Test contract, Out of scope), then separate-session approval, state plan_approved, before any code. "Accept" for File Exchange tasks means Coordinator via `file_exchange_accept.py` plus a distinct-session verifier REPORT. New tickets carry names, not numbers (D19): each gets the next free `T-IGX-<NN>-A` read from origin/development at creation time. Mapping (section 0): NEW-P3 = EC-P-05; NEW-PRELLM = EC-P-13; NEW-NEXUS = EC-P-07; NEW-STORE = EC-P-11; NEW-DEF = EC-P-17; NEW-TRIAGE = EC-P-20; NEW-CLOSE = EC-P-23; NEW-REPLAY = EC-P-10 contingency.

| Id | Goal / reqs | Ticket | Write set | Depends / parallel | Type | Test / verification contract | Acceptance criterion | First concrete action |
|---|---|---|---|---|---|---|---|---|
| EC-P-00 | EXECUTED 2026-12-04 (section 0): baseline SHA, id allocation and line anchors re-verified on origin/development 7f562afd3 | none (read-only) | none | - | VER | Read-only inspection; zero pytest | DONE: ed7322dc8 is an ancestor of origin/development (PASS); T-IGX-104-A and 105-A taken, none above 105, next File Exchange id 0010; anchor fixes recorded in section 0 | Re-run `git ls-tree --name-only origin/development governance/tickets/ coordination/enterprise-campaign/` only immediately before drafting a new ticket (K1) |
| EC-P-00b | EXECUTED 2026-12-04 (section 0): P2 scope check (D09, D18). Result OUT OF APPROVED SCOPE; escalated as OD-EC-P2-SCOPE | T-IGX-097-B (existing) | none (read-only) | EC-P-00 | VER | Path table recorded in section 0; zero pytest | Table recorded: 457210625 touches `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py` (outside 097-B:21-26, listed only in :53-59) and `governance/tickets/T-IGX-097-B.md`; abe86bc79 touches `agents/external_contractor_adapter/tests/test_strict_host_dependency_injection.py`; OD-EC-P2-SCOPE open | Hand the Operator the OD-EC-P2-SCOPE request (section 0); no agent action |
| EC-P-01 | SUPERSEDED, no action (D16): the P1 branch is withdrawn and EC-0009 (`0009-ec-0007-r04-repair-acceptance-on-green-development`, c7bb093f1, REPORT COMPLETE) covers the R04 repair | none | none | - | PUB | none | Superseded; R04 evidence = EC-0009 | none |
| EC-P-02 | Coordinator acceptance confirmation of EC-0009 via `file_exchange_accept.py`, read-only (D16) | T-IGX-104-A (existing; EC-0009 verification and acceptance) | none (Coordinator acceptance only) | EC-P-00 (done) ; serial | VER | `file_exchange_accept.py` read-only on the 0009 record; required workflows green on `push` runs | exit 0 ACCEPTED; R04 evidence = EC-0009 | Read `scripts/governance/file_exchange_accept.py:1-45`, run it read-only on `0009-ec-0007-r04-repair-acceptance-on-green-development` |
| EC-P-03 | P2 publication (D18): `ec-orch/t6-mse` @ 457210625 (abe86bc79, 457210625), 097-B, R05-R09 partial | T-IGX-097-B (existing) | none (already committed on the P2 branch) | OD-EC-P2-SCOPE (DECIDED 2026-12-04, approve) + an Operator push ; serial | PUB | Content check; EC-T6-V3 PASS-SCOPED stands (37 passed, 1 failed = documented GCA smoke residual). If the Operator drops 457210625, only abe86bc79 is published | P2 content present on development after the Operator push (SHA reachable or equivalent diff) and OD-EC-P2-SCOPE recorded | OD-EC-P2-SCOPE decided (approve; 457210625 kept): hand the Operator the publication request (branch, SHAs, section 0 path table); no push by agents |
| EC-P-04 | Coordinator acceptance of R05-R09 (097-B) once complete (D18) | T-IGX-097-B | none | EC-P-12 ; serial | VER | `file_exchange_accept.py` exit 0 on the 097-B record | ACCEPTED | When released by EC-P-12: confirm 097-B is `quality_gate`, then run the accept script |
| EC-P-05 | P3 re-ticketed as NEW-P3: production GovernanceService composition; rebased verified commits (D17) | NEW-P3 (new) | `intergrax/runtime/governance/production_governance_composition.py`, `governance_policy_decision_evidence_recording.py`, `intergrax/applications/_shared/runtime_config_bridge.py`, two tests (from T5 draft) | EC-P-00, ticket gate ; implementer slot | IMPL | pytest over the two tests, then `ruff` on touched files as a separate verification step, never in parallel; import-boundary check; product diff identical to P3 | Tests green on exact SHA; product diff identical (`git patch-id` of product paths); distinct verifier REPORT | Draft the NEW-P3 ticket file (next free `T-IGX-<NN>-A`) and a fresh `GT/plans/PLAN_T-IGX-<NN>-A.md` from T5 `T-IGX-102-A.draft.md`, rename ticket id; request separate-session `Approved:` |
| EC-P-06 | NEW-P3 acceptance | NEW-P3 | none | EC-P-05 ; serial | VER | Independent verifier replay on exact SHA; accept script | ACCEPTED | Spawn a distinct verifier session; `git rev-parse HEAD` of the NEW-P3 branch, then one pytest over the two tests |
| EC-P-07 | R01 nexus import fix in `intergrax/applications/_shared/memory_provider_admission.py` (D02; 098-A:54) | NEW-NEXUS (new) | `intergrax/applications/_shared/memory_provider_admission.py` + tests TO BE SCOPED | EC-P-00, ticket gate ; implementer slot | IMPL | Targeted pytest for the module (one command), then `ruff` as a separate verification step, never in parallel; nexus import check | Import failure gone; no tier violation | Read `GT/T-IGX-098-A.md:51-57`; grep the import chain in `memory_provider_admission.py`; draft the NEW-NEXUS ticket file (next free `T-IGX-<NN>-A`) |
| EC-P-08 | R04 CP01 RED deviation record (D03) | 098-C (docs checkpoint) | `GT/T-IGX-098-C.md` only | EC-P-02 ; with EC-P-10 | PUB | Docs only | Deviation stated with evidence line; Coordinator acceptance | Read `GT/T-IGX-098-C.md:94-131`; draft the deviation paragraph citing the CP01 RED replay |
| EC-P-09 | 098-A closure: R01 recovery verified after EC-P-07; R19 handled by EC-P-18 | 098-A | none (verifier REPORT only); an implementer updates the 098-A lifecycle line | EC-P-07, EC-P-18 ; serial | VER | Independent verifier replay | 098-A lifecycle to quality_gate, not closed by agents | Grep open items in `GT/T-IGX-098-A.md:40-60` once NEW-NEXUS is accepted |
| EC-P-10 | R10 (REPLAY-X red mechanical gates, 098-B:44,52), R11 close-out and R12 (098-B test contract :29-32): red gate diagnosis within 098-B write set (D05); if fix outside, open new ticket NEW-REPLAY and stop | 098-B (existing) | `GT/T-IGX-098-B.md:17-25` | EC-P-00 only (diagnosis) ; implementer slot | IMPL | `GT/T-IGX-098-B.md:29-32` contract; one pytest | Diagnosis note + fix, or a drafted new ticket | Read `GT/T-IGX-098-B.md:29-52` and `PACKAGE_C_QUALIFICATION.json:3-11`; run one pytest to reproduce the red gate |
| EC-P-11 | Durable-store composition for GCA host replay/metrics stores (D10); prerequisite only for future GCA host wiring (U17) | NEW-STORE (new) | TO BE SCOPED (production composition only; no new vendor, no config) | EC-P-00, ticket gate ; lowest priority slot; "no dependents" superseded by section 13 | IMPL | Restart-survival test, one pytest command | Durable store verified; in-memory store not used in production composition | Grep GCA host for in-memory replay/metrics store construction (`intergrax/` and `agents/`); draft the NEW-STORE ticket file (next free `T-IGX-<NN>-A`) with write set |
| EC-P-12 | 097-B: heading text fix at `GT/T-IGX-097-B.md:49` (D09, only after OD-EC-P2-SCOPE) and consumer follow-up (R05-R09, proposal :53-68: production :53-59, tests/ticket :61-68) on top of published P2; production set only within scope settled by OD-EC-P2-SCOPE | T-IGX-097-B (existing) | `GT/T-IGX-097-B.md:19-26` tests; production set :53-59 per proposal if its scope is settled | EC-P-03 ; takes first free implementer slot | IMPL | Tests per ticket :40-47, :85-86, :90; one pytest | Heading fixed; consumer tests green; R05-R09 complete | Heading already fixed by the OD-EC-P2-SCOPE record commit (2026-12-04); verify with grep `not approved` in `GT/T-IGX-097-B.md`, then do the consumer follow-up within the merged write set |
| EC-P-13 | Stamp bundle provenance on the pre-LLM default-allow decision (D08) | NEW-PRELLM (new) | TO BE SCOPED | EC-P-00, ticket gate ; implementer slot | IMPL | Provenance assertions, one pytest | Provenance present in decision record | Grep the pre-LLM default-allow decision path under `intergrax/runtime/governance/`; draft the NEW-PRELLM ticket file (next free `T-IGX-<NN>-A`) |
| EC-P-14 | R13 batches under 098-D (D06); histogram 30/57 (`GT/T-IGX-098-D.md:56`) | 098-D (existing) | `GT/T-IGX-098-D.md:15-23`; per-batch set TO BE SCOPED (U15) | EC-P-00 ; max 2 implementers | IMPL | Per batch: batch plan digest; one pytest | Each batch verified; histogram reduced to target stated in batch plan | Read `GT/T-IGX-098-D.md:15-56` and `PACKAGE_D_W4_OWNER_DELIVERY_*`; write batch-1 plan digest |
| EC-P-15 | Commission formal G6/IIAC audit for R14 (098-E) (D12) | 098-E | none | EC-P-02 ; with EC-P-16 | AUDC | Commission text only; auditor session independent | Commission issued; verdict recorded by auditor, not by agents | Read `GT/T-IGX-098-E.md:29-53` and commit 9b456ca7c; draft commission from the T5 commission template |
| EC-P-16 | Commission formal G6/IIAC audits for R02, R03 (098-C) (D12) | 098-C | none | EC-P-02, EC-P-08 ; with EC-P-15 | AUDC | As above | Commission issued | Read `GT/T-IGX-098-C.md:17-92`; draft commission on the exact SHA |
| EC-P-17 | Define R15-R18 and R20 from EQO sources (D04); R20 is recorded PASS (TERMINAL_REPORT.json:22-27) without a located definition; the repo holds no definition (section 0), so the source author or the Operator must supply the text | NEW-DEF (new) | doc only (`.tmp/` draft then ticket) | EC-P-00 ; with any | DEF | Source citations per requirement | Operator-approved definitions | Grep `R15`..`R20` in `EQO/runs/` and `TERMINAL_REPORT.json:7-44` |
| EC-P-18 | Define R19 from the sources (D13) | 098-A (existing) | `GT/T-IGX-098-A.md:17-30` | EC-P-00 ; with EC-P-17 | DEF | Source citations | Definition approved; audit commissioned afterwards | Read `GT/T-IGX-098-A.md:5,57` (likely content at :5) and `ARCHITECTURE_RECOVERY_PACKAGE_0.json`; grep `R19` |
| EC-P-19 | Commission independent SCHED-01 auditor (D07) per T5 `T5_SCHED01_AUDIT_COMMISSION.md`; ROADMAP :441, pin 433ff5fb9 | none (commission) | none | EC-P-00 ; parallel | AUDC | Pin 433ff5fb9 is current (U13 resolved, section 0) | Commission issued on an exact SHA | `git merge-base --is-ancestor 433ff5fb9 origin/development`; read `T5_SCHED01_AUDIT_COMMISSION.md` |
| EC-P-20 | Triage the 4 pre-existing failures on development; owner from git history (D11) | NEW-TRIAGE (new, triage note only) | none (triage note) | EC-P-00 ; single test slot | VER | One pytest run to enumerate; blame by file | Owners confirmed against the section 0 candidates and cause stated per failure (U11); no code change until the owner is identified | One `uv run pytest` over the failing paths on a clean development worktree; then `git log -- <file>` per failure |
| EC-P-21 | Track external gates: EVOL-X A-11 (T-IGX-101-A, D01), ARCH-FREEZE (ROADMAP :549), TRACE-X residual owner (:451, :460, U08); no polling | none | none | - ; continuous, no polling | VER | State read from git/tickets when needed. EVOL-X A-11 is PROBABLY CLEARED (Regression gate green on push for 10db2bee6, 6ccbef3af; File Exchange green on 3334f1706, 6554751a6, 13801e268; section 0); re-confirm on the acceptance SHA | Gate states recorded in the closure pack | Read `GT/T-IGX-101-A.md` state field and ROADMAP :441-460, :549 |
| EC-P-22 | Sweep of closed section 3 rows used as predecessors (coverage 1.4.1 DONE class) | none | none | EC-P-00 ; parallel | VER | Read-only | No contradiction found, or finding escalated | Grep `CLOSED` status rows in ROADMAP :388-553; also read `EQO_WAVE*_MANIFEST.md` and `orchestration/EQO_EXECUTION_CHECKPOINT.json` for U10 detail |
| EC-P-23 | Final EC closure evidence pack and independent exact-SHA audit commission (ROADMAP :147-155, :352-361) | NEW-CLOSE (new) | docs only | all of EC-P-00..22 including 00b, and EC-P-26 ; last | PUB + AUDC | Pack lists every task's recorded acceptance artifact | Auditor verdict recorded; Operator decides closure | When released: list every task with its accept-script exit code or artifact path in a pack skeleton under `.tmp/session/ec-orch/` |
| EC-P-26 | AUDC R19 audit commission (commission only, no attestation) (D12, D13) | 098-A (existing) | none | EC-P-18 ; with EC-P-15, EC-P-16 | AUDC | Commission text only; auditor session independent | Commission issued on an exact SHA; verdict recorded by the auditor, not by agents | Read the EC-P-18 definition and `GT/T-IGX-098-A.md:5,57`; draft the commission on the exact SHA |

Task count: 26 (EC-P-00, EC-P-00b, EC-P-01 .. EC-P-23, EC-P-26; EC-P-24 and EC-P-25 are unused).

---------------------------------------------------------------------------------------------------
## 5. Waves and DAG

### 5.1 Wave 0 - start conditions (no task started)
1. Preconditions: EC-P-00 and EC-P-00b are executed (section 0); the pre-flight baseline is 7f562afd3; this revision (v2) is published to development under D18 and supersedes v1. OD-EC-P2-SCOPE is DECIDED (2026-12-04, approve residual scope); there are zero open Operator decisions for starting. EC-P-03 still needs an Operator push; every task can start when its dependencies are met.
2. Tickets to draft first (each needs a plan digest and a separate-session `Approved:` line, D14/D15), in this order, each with the next free `T-IGX-<NN>-A` read at creation (D19): NEW-P3 (P3 re-ticket, fresh plan file and digest, EC-P-05); NEW-NEXUS (R01 nexus, EC-P-07); NEW-PRELLM (pre-LLM stamp, EC-P-13); NEW-STORE (durable store, EC-P-11) last because it is off every dependency chain (U17).
3. First parallel batch (at most 2 implementers, one pytest at a time): slot A = EC-P-10 (existing 098-B ticket, no ticket gate, diagnosis only); slot B = EC-P-05 as soon as NEW-P3 is approved (its re-verification queues for the test slot). EC-P-12 takes the first free slot the moment EC-P-03 completes; EC-P-07 and EC-P-13 follow as slots free. Work needing no implementer or test slot starts at once: EC-P-02, EC-P-17, EC-P-18, EC-P-19, EC-P-22, EC-P-21 read.
4. Critical path (from the real dependencies): OD-EC-P2-SCOPE (DECIDED 2026-12-04) -> EC-P-03 (Operator push) -> EC-P-12 -> EC-P-04 -> EC-P-23. Secondary path: EC-P-02 -> EC-P-08 -> EC-P-16 -> EC-P-23. Third: ticket gate NEW-NEXUS -> EC-P-07 -> EC-P-09 -> EC-P-23. Every task outside the first path can start now.

### 5.2 Waves
- Wave 1 (docs and read-only, no implementer slot; EC-P-00 and EC-P-00b done, EC-P-01 superseded; OD-EC-P2-SCOPE decided 2026-12-04): EC-P-02, EC-P-03 (publication request; needs an Operator push of the P2 branch `ec-orch/t6-mse` @ 457210625, no agent push), EC-P-17, EC-P-18, EC-P-19, EC-P-22; ticket drafting and delegate approvals for waves 2-3.
- Wave 2: implementation: EC-P-10, EC-P-05, EC-P-12 (after EC-P-03), then EC-P-07 and EC-P-13 as slots free; EC-P-11 last (max 2 implementers concurrently; one test slot).
- Wave 3: EC-P-04 (after EC-P-12), EC-P-06, EC-P-08, EC-P-09, EC-P-14 (batches), EC-P-20.
- Wave 4: EC-P-15, EC-P-16, EC-P-26 (audit commissions after acceptances; EC-P-26 after EC-P-18).
- Wave 5: EC-P-21 final read, EC-P-23.

### 5.3 Text DAG
```
OD-EC-P2-SCOPE (DECIDED) --> EC-P-03 --> EC-P-12 --> EC-P-04      (critical path; Operator push gates EC-P-03)
EC-P-00 (done) --+--> EC-P-02 --+--> EC-P-08 --> EC-P-16
                 |              +--> EC-P-15
                 +--> EC-P-05 --> EC-P-06
                 +--> EC-P-07 --> EC-P-09 <-- EC-P-18
                 +--> EC-P-18, EC-P-17
                 +--> EC-P-10            (diagnosis; depends on EC-P-00 only)
                 +--> EC-P-11            (no dependents inside EC; prerequisite for future GCA host wiring only)
                 +--> EC-P-13, EC-P-14, EC-P-19, EC-P-20, EC-P-22
EC-P-00b (done) --> OD-EC-P2-SCOPE (DECIDED 2026-12-04: approve residual scope)
EC-P-01 superseded (no action)
EC-P-21 (external gates: EVOL-X A-11, ARCH-FREEZE, TRACE-X owner)  -- no predecessors
EC-P-18 --> EC-P-26 --> EC-P-23
All EC-P-00..22 (including EC-P-00b) --> EC-P-23
```
External gates (outside EC control): EVOL-X A-11 (T-IGX-101-A); ARCH-FREEZE (ROADMAP :549, Arch-Freeze roadmap); Operator live qualification (ROADMAP :250-259); TRACE-X residual owner (U08); Operator-only push/PR/merge for every published candidate (the plan push of D18 excepted); auditor verdicts (formal G6/IIAC).
EQO critical path (not EC): W0-01, W0-03, W2-01, W3-WB01, W3-WB03, X-01..03, FCS, W7-01..03, M3, W8-01, W8-CLS, W9-01, W9-02 (DAG :4-22). EC feeds inputs only.

---------------------------------------------------------------------------------------------------
## 6. Execution protocol

### 6.1 Lifecycle per task
plan (architect or orchestrator drafts ticket with Scope, Plan digest, Test contract, Out of scope) -> approve (`Approved:` Operator or operator-delegate with `Delegation:`, signed by a separate session; D15) -> implement (implementer, own worktree via `/igx-worktree`, `<parent>/_wt/<repo-name>/<slug>`, commit trailer `Ref: governance/tickets/T-IGX-<NN>-<L>.md`, English commit text) -> verify (distinct-session verifier, one pytest at a time, exact SHA) -> review (igx-reviewer, distinct) -> publish (File Exchange SPEC/REPORT; Operator pushes) -> accept (Coordinator, `file_exchange_accept.py` exit 0; required workflows "Regression gate" and "File Exchange" on `push` runs).
Ticket lifecycle states: draft, plan_pending, plan_approved, in_progress, quality_gate, ready_for_audit, closed (`GT/README.md:1-56`). Agents never set `closed` for G6/IIAC-relevant tickets.

### 6.2 Operating rules
- Orchestrator (`may_commit: false`) coordinates; executors use the Operator-selected model (roles are model-neutral); at most 2 implementers; implementer, verifier and reviewer sessions pairwise distinct.
- One test slot: a single `uv run pytest` or `uv run ruff` at a time, several paths per command (`intergrax-core.md` Test budget). Verification tasks queue for the slot.
- No polling: no Monitor, list_sessions, fetch loops, sleeps; status lives in plan checklist and git.
- Published SPEC/REPORT immutable; changed task = new id; one active implementation SPEC per roadmap (`coordination/README.md:1-63`).
- Pre-push quality: `uv run python -m scripts.governance.igx_gov ticket` (`AGENTS.md` Delivery DevOS).
- Temporary files only under `.tmp/` (`intergrax-core.md` Session artifacts); worktrees never inside the repo.
- No Docker, no new vendors, no production configuration, no secrets (core Environment rule).
- No SDD mechanism changes; no new enrollments; K6/K7 unchanged.
- Withdrawn local branches (`ec-orch/t2-ec0008`, `ec-orch/t7-102a-impl`) are source material only; they are never published (D16, D17). `ec-orch/t6-mse` is published only through EC-P-03.

### 6.3 Escalation triggers (stop with `ESCALATION: <type>` / `BLOCKED: <type>`)
1. Edit outside a task write set (including any EVOL-X or ARCH-FREEZE path).
2. A fix for REPLAY-X red gates outside the 098-B write set (opens a new ticket; do not widen silently; D05).
3. Any change that would make `intergrax/` import `agents/` or `applications/`, or `agents/` import `applications/`.
4. Id collision or published-record conflict (new collision after section 0; a File Exchange id already used, next free 0010).
5. Request to claim or imply G6, IIAC, FRZ, EQO_CLOSED, or any attestation.
6. Plan/rules/code contradiction, unplanned architecture, scope/cost/reversibility decision.
7. Need for push, PR, merge, GitHub setting changes, vendor, Docker, or production configuration (the plan-publication push of D18 excepted).
8. Missing definition for R15-R18, R19, R20 after EC-P-17/18 (Operator text needed).
9. In-memory store proposed for production composition (D10).
10. Verifier unable to be distinct from implementer (session independence failure).
11. Rebased P3 product diff differs from the verified P3 diff (D17), or a withdrawn branch is proposed for publication.
12. EC-P-00b finds paths touched by 457210625 outside 097-B:21-26: stop, do not infer approval from the line 15 wording, ask the Operator for an explicit scope decision (D09, D18); raised as OD-EC-P2-SCOPE.

---------------------------------------------------------------------------------------------------
## 7. Exit criteria for EC scope

When all of the following hold, the orchestrator prints `PLAN COMPLETE` with a short summary and "EC exit criteria evidenced". ROADMAP_COMPLETE is declared only by the Operator or an independent auditor; global stage closure stays with them.
1. Every task is complete by its own acceptance criterion in section 4. File Exchange/IMPL tasks need accept exit 0 or a recorded no-op. VER/DEF/AUDC tasks need a recorded artifact path or an Operator-approved record.
2. Every requirement R01-R20 has a definition approved by the Operator (R15-R20 gaps closed; U01-U06 resolved; R20 PASS substantiated), a ticket in `ready_for_audit` or `closed` per the ticket rules (`GT/README.md:1-56`), and for R02, R03, R14, R19 a recorded external auditor verdict (D12, D13; R19 via EC-P-26). R15-R18 and R20 have only the definition task EC-P-17: after the Operator approves the definitions, a re-plan creates a follow-up ticket set, and EC-P-23 cannot close until that set is `ready_for_audit` or `closed`. Agents never attest.
3. SCHED-01 (:441) has an independent exact-SHA audit verdict; TRACE-X residuals (:451, :460) have a named owner and disposition (U08).
4. Roadmap closure rules satisfied: status lifecycle (ROADMAP :292-302), independent exact-SHA audit (:352-361, :147-155), and an atomic update of section 3, section 5 and the freeze checklist at closure (:352-361, :127-156). The update is performed by the authorized role, not by EC agents.
5. Coverage statement (section 1.4) re-run with no row in "EC" class left open; external and gated rows unchanged and explicitly named (ARCH-FREEZE :549; SCENARIO-* :550-553; PROD-Q live slice :534, :250-259).
6. No EQO_CLOSED, G6, IIAC, or FRZ claim appears in any EC artifact (EQO terminal status stays `EQO_NOT_CLOSED_EXACT_BLOCKERS` unless the certifier changes it; CLOSURE_MATRIX :96).
7. The 4 pre-existing failures have a triaged owner (EC-P-20) and none was introduced by EC changes; the documented GCA smoke residual is explained in the pack.
8. The 097-B scope question (D09/D18) is closed by the Operator decision OD-EC-P2-SCOPE (EC-P-00b path table in section 0) before any P2 publication. MET 2026-12-04: approve residual scope.

---------------------------------------------------------------------------------------------------
## 8. Open risks and UNKNOWNs

### 8.1 Risks
| Id | Risk | Mitigation |
|---|---|---|
| K1 | A new id collision appears between the id read and ticket creation (File Exchange 0010, next free `T-IGX-<NN>-A`) | EC-P-00 re-check immediately before each ticket file is written; trigger 4 |
| K2 | Single test slot makes verification the bottleneck | Batch paths per pytest; docs tasks first |
| K3 | Durable-store ticket (D10) has no source tie to R05-R12 (U17); treating it as a dependency would lengthen the critical path for no evidenced reason | EC-P-11 stays a standalone, lowest-priority task with no dependents |
| K4 | R13 batches (D06) may not converge on histogram target | Batch plan states target; escalate if no progress |
| K5 | EVOL-X A-11 not cleared blocks dependent verifications | Tracked gate only (D01); no workaround edits |
| K6 | Delegate approvals depend on a separate signing session being available | Plan signing sessions in wave 1 |
| K7 | Published immutable records contain errors (e.g. garbled text at `GT/T-IGX-098-C.md:125-130`) | Repair in the ticket (mutable), not the published REPORT |
| K8 | Agents drifting toward attestation language | Reviewer check; escalation trigger 5 |
| K9 | The P3 rebase (D17) changes the product diff or conflicts with 7f562afd3 and later commits | Compare `git patch-id` of product paths; trigger 11; distinct verifier |
| K10 | CLOSED 2026-12-04: the P2 scope decision (D09/D18) was approved (OD-EC-P2-SCOPE, approve residual scope); residual risk is only the Operator push of EC-P-03 | Publication request for `ec-orch/t6-mse` @ 457210625 handed to the Operator (EC-P-03) |

### 8.2 UNKNOWN register (file checked noted)
Open Operator decisions for starting: zero (OD-EC-P2-SCOPE DECIDED 2026-12-04, section 0).
Resolved and removed: U07 (P2 identity, D18), U09 (ids, D17), U14 (EC-0008 vs P1, D16), U13 (pin 433ff5fb9 is an ancestor; no scheduling commit since; section 0), U16 (CI green on push; section 0).

| Id | UNKNOWN | File(s) checked |
|---|---|---|
| U01 | Definition of R15: CONFIRMED UNDEFINED IN REPO (TERMINAL_REPORT.json: NOT_RUN) | repo-wide grep `EC04-R15..R20`; TERMINAL_REPORT.json:22-27; `ARCHITECTURE_RECOVERY_PACKAGE_0.json` |
| U02 | Definition of R16: CONFIRMED UNDEFINED IN REPO (NOT_RUN) | same |
| U03 | Definition of R17: CONFIRMED UNDEFINED IN REPO (NOT_RUN) | same |
| U04 | Definition of R18: CONFIRMED UNDEFINED IN REPO (NOT_RUN) | same |
| U05 | Definition of R20: CONFIRMED UNDEFINED IN REPO; TERMINAL_REPORT.json records PASS (:22-27), so the PASS is unsubstantiated | same |
| U06 | Definition of R19: PARTIAL. Package 0 = EC04-R01 + EC04-R19 (`GT/T-IGX-098-A.md:5`; `ARCHITECTURE_RECOVERY_PACKAGE_0.json:4`); likely content at 098-A:5, not stated as the definition | 098-A; package 0 JSON |
| U08 | Closure owner of TRACE-X residual rows (ROADMAP :451, :460) | ROADMAP section 3 |
| U10 | EQO master Cursor plan `eqo_closure_master_7499b85e.plan.md` not in repo; W0/W3/X/CL/RV item detail not read. Candidate sources: `EQO_WAVE*_MANIFEST.md`, `orchestration/EQO_EXECUTION_CHECKPOINT.json` (EC-P-22 reads them) | `EQO_MASTER_COMPLETION_PLAN.md:1-31` |
| U11 | PARTIAL: owner candidates listed in section 0 (e4f2113f1, c5b012f55, 2d6a9d27a, 3306d7c1e, e79f17f8a, bee38a76b); EC-P-20 confirms the owners | git history; no test run in the planning session |
| U12 | Expected time of EVOL-X A-11 clearance: PROBABLY CLEARED (CI green, section 0); EC-P-21 re-confirms on the acceptance SHA | `GT/T-IGX-101-A.md` (plan_approved only) |
| U15 | PARTIAL: R11 = LKW replay disposition (098-B:38); R05-R09 lumped (097-B:90); R13 per finding id (186 ids, `W4_186_ACCOUNTING.jsonl`); R12 and R13 PASS at delta-01 (TERMINAL_REPORT.json:19-20); per-batch write set for R13 still open | `GT/T-IGX-097-B.md`, `098-B`, `098-D` scope lines |
| U17 | No source ties durable GCA replay/metrics stores to R05-R12; D10 is an Operator default only | `GT/T-IGX-097-B.md`, `GT/T-IGX-098-B.md`, EQO package files |

Unknown count: 12 (U01-U06, U08, U10, U11, U12, U15, U17).

### 8.3 Re-plan triggers
1. Operator approval of the R15-R18 and R20 definitions (EC-P-17): re-plan to create the follow-up ticket set for those requirements. EC-P-23 stays open until that set is `ready_for_audit` or `closed` (section 7, criterion 2).

---------------------------------------------------------------------------------------------------

## 9. Delivery correction register (2026-12-05)

Added under the Operator delivery correction of 2026-12-05. Sections 0-8 stay as written; where this section reports newer facts, it supersedes their "current state" text only. Snapshot: `origin/development @ e65436548`. This section signs nothing, edits no approval line and attests no gate.

State columns are independent: **Impl** (code or artifact exists), **Pub** (on `origin/development`), **Ver** (verified by a session distinct from the implementer, on an exact SHA, with a recorded verdict), **Acc** (formal acceptance record of the closing authority). Values: Y, P (partial), N, U (UNKNOWN: no proof located). A TERMINAL_REPORT.json disposition is an executor report and counts for neither Ver nor Acc.

"Local ref" means a commit on a branch that is not on `origin/development`; it is evidence of work, never of publication.

Extra aliases: DEF133 = `EQO/EC04_DEFINITIONS_AND_PROGRAM_HYGIENE_T-IGX-133-A.md` (local ref `igx/t-igx-122-b`, not published).

## 10. Requirement register R01-R20 (current)

| Req | Canonical source | Expected functional result | Impl / Pub / Ver / Acc and evidence | Missing functional scope; acceptance criteria | Technical dependency | Procedural dependency | Package; authorization; formal closure |
|---|---|---|---|---|---|---|---|
| R01 | `GT/T-IGX-098-A.md:5,51` | Architecture recovery gate passes: rejected GCA delta gone, Nexus encapsulation holds | Y / Y / N / N. 5dff31b55; fix 8eee4fa9d; replay 122 passed at 9d45d9894 (local ref `ec-s3/098-a-r19`) | No product scope found. Criteria: gate 8/8 on exact SHA by distinct session | none | publish `ec-s3/098-a-r19`; unpublished write-set expansion approval on `igx/ec-r01-memory-admission` | FP-A; AUD; G6/IIAC verdict on 098-A |
| R02 | `GT/T-IGX-098-C.md:17-25` | Strict GCA startup scope (Package A) | Y / Y / U / N. 33 passed; audit commissioned at 3f24b7bdb, no verdict recorded | Criteria: auditor verdict on the commissioned SHA | none | Operator-started auditor chat | FP-A; AUD; G6/IIAC verdict |
| R03 | `GT/T-IGX-098-C.md:27-88` | Package A behaviour | Y / Y / U / N. 7 passed; same commission | as R02 | none | as R02 | FP-A; AUD; G6/IIAC verdict |
| R04 | `GT/T-IGX-098-C.md:94-122` | Strict GCA startup lifecycle repaired | Y / Y / P / N. EC-0010 File Exchange ACCEPTED (candidate 73591e5d2, PR #848); EC-0009 OPEN (PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT); EC-0012 SPEC open (PR #918) | No product scope found. Criteria: File Exchange exit 0 on the current contract, then Coordinator record in ROADMAP section 2 (row PROD-Q, child PROD-Q-R1); no R04 record found by grep | none | EC-0012 freeze rule (no protected-path merge before REPORT merge) | FP-0; Coordinator; ROADMAP register row |
| R05-R09 | `GT/T-IGX-097-B.md:19-31,54` | Strict GCA host with host-owned authorization boundary and governance seam; GCA smoke 3/3 | P / P / N / N. PR #874 merged; smoke 3/3 not met; `ProductionRuntimeToolInvokerCompositionError` residual in TERMINAL_REPORT | Missing: production host composition of governance, replay and metrics authorities (FP-1). Criteria: `GT/T-IGX-097-B.md:35-37` | FP-1 (134-A, then 120-B); 119-A, 119-B, 120-A merged | approvals for 134-A and rebound 120-B | FP-1; OPERATOR/delegate; 097-B gate plus acceptance record. Per-requirement split UNKNOWN (U15) |
| R10 | `GT/T-IGX-098-B.md:44,52` | REPLAY-X mechanical gates green | P / N / N / N. Two gates fail on development; 121-A approved (local ref `ec-s5-replay`) | Missing: disposition of production delta (121-A write set). Criteria: 121-A test contract green | none (qualification code only) | publish approval and PR | FP-2; approval recorded; 098-B gate |
| R11 | `GT/T-IGX-098-B.md:38`; `coordination/enterprise-campaign/0004`, `0005` | LKW replay disposition | Y / Y / P / N. 0004/0005 published and verified; accepted/residual 21/5 | Residual 5 stay recorded. Criteria: closes with 098-B | R10 | none | FP-2; Coordinator; 098-B gate |
| R12 | `GT/T-IGX-098-B.md:29-32` | 098-B test contract passes | P / P / N / N. EC03 disposition test 8 passed; mechanical gates RED; delta-01 PASS is stale | as R10 | R10 | as R10 | FP-2; 098-B gate |
| R13 | `GT/T-IGX-098-D.md:15-23,56` | W4 owner delivery: findings dispositioned with evidence | P / P / N / N. Histogram 31/57 (PR #862); 26 residuals, non-convergence OD-S6-04; delta-01 PASS stale | Missing: product/test items A3-018, A4-018, A6-005, A6-008 (FP-5..FP-8); other residuals belong to stage owners, ARCH-FREEZE, Operator/IIAC. Criteria: every residual has a disposition or owner record | per finding | `verify_ticket_approvals --ticket 098-D` FAILS (section 13) | FP-4; OPERATOR; 098-D gate |
| R14 | `GT/T-IGX-098-E.md:29-61` | Package E: EDER register disposition applied | Y / Y / U / N. 9b456ca7c; audit commissioned (PR #863), no verdict | Criteria: auditor verdict | none | Operator-started auditor chat | FP-A; AUD; G6/IIAC verdict |
| R15 | DEF133 section 1 (unpublished) | Risk-based evidence reuse: every reused item classified REUSED/INVALIDATED/REEXECUTED/REVALIDATION_REQUIRED | N / N / N / N. NOT_RUN | Criteria: oracle in DEF133 | stable candidate SHA (R04-R13 product work) | publish definitions (FP-D) | FP-9; OPERATOR (O-1); report accepted |
| R16 | DEF133 section 1 | Campaign C: 18/18 certification layers accounted, targeted replays run | N / N / N / N. NOT_RUN | as DEF133 | R15 | formal PT-Q gates stay with owner | FP-9; OPERATOR; PT-Q owner |
| R17 | DEF133 section 1 | W2/W3 closure readiness: 13 W2 tasks, 12 W3 workstreams, 51 B-1 findings each with evidence or exact blocker | N / N / N / N. NOT_RUN | as DEF133 | R15 | none located | FP-9; OPERATOR; report accepted |
| R18 | DEF133 section 1 | Roadmap accounting: exactly 151 WBS tasks, C01-C25 matrix, no fictitious promotion | N / N / N / N. NOT_RUN. WBS today per TERMINAL_REPORT: EXECUTED_PENDING_AUDIT 27, PARTIAL 86, BLOCKED 38, ACCEPTED 0 | as DEF133 | R15-R17 results | none | FP-9; OPERATOR; report accepted |
| R19 | `GT/T-IGX-098-A.md` section "R19 definition" (local ref `ec-s3/098-a-r19`) | Governance recovery: corrective owner bindings registered; OTLP/P2C/R6 and historical evidence preserved | P / N / N / N. Definition is a reconstruction (inference), adopted by orchestrator decision D-S3-2; (a) 097-B, 098-B..E carry an `Approved:` line (098-D line fails the verifier) | Criteria: independent exact-SHA audit (EC-P-26) | none | publication; O-2 confirmation | FP-A; AUD; G6/IIAC |
| R20 | DEF133 section 1 | One consolidated report: all 20 results, real gate results, residuals, measurement sources, complete delivery_metrics | N / N / N / N. UNSUBSTANTIATED; delta-01 PASS invalidated (AUD-EC04-07) | as DEF133 | R01-R19 results | publish definitions | FP-9; OPERATOR; report accepted |

### Counts (R01-R20, R05-R09 counted as five)

| State | Count | Requirements |
|---|---|---|
| Total | 20 | |
| Implemented (Y) | 6 | R01-R04, R11, R14 (R05-R10, R12, R13, R19 partial: 9; R15-R18, R20 none: 5) |
| Published on development (Y) | 6 | R01-R04, R11, R14 (R05-R09, R12, R13 partial: 7) |
| Independently verified (Y) | 0 | partial: R04 (EC-0010 scoped), R11; UNKNOWN: R02, R03, R14 |
| Formally accepted | 0 | |

## 11. Open canonical roadmap rows outside R01-R20

State read from ROADMAP status text only; anything not stated there is UNKNOWN. Rows 440 and 544-548 show scoped or internal closures in their cells; their dimension-level limits were not re-read.

| Row (ROADMAP line) | State | What closes it | Owner / package |
|---|---|---|---|
| HARNESS-RESIDUAL / SCHED-01 (:441) | READY FOR AUDIT; product changed after pin 433ff5fb9 (+782/-422, DEF133 section 2) | independent audit at a current SHA, SCHED-Q1..Q15 | Operator-started auditor; FP-A |
| TRACE-X residual rows (:451, :460) | READY FOR AUDIT, no independent verdict | audit commission | Operator (D-S7-2, local ref); FP-A |
| PROD-Q-P0-R1 chain tip (:530) | READY FOR AUDIT | audit | PROD-Q owner |
| PROD-Q (:534) | CLOSED BY OPERATOR, SCOPED; live qualification deferred | live slice (Path B) | out of EC; needs real provider, forbidden under the environment freeze |
| EVOL-X (:545) | cell holds scoped closures; DEF133 section 4: A-11 (`GT/T-IGX-101-A.md`) open | green regression gate on acceptance SHA | EVOL-X owner |
| ARCH-FREEZE (:549) | OPEN / FINAL | all mandatory stages closed, all checklist OPEN = 0 | Arch-Freeze track |
| SCENARIO-FACTORY-X, SEF-X, SCENARIO-READINESS-X, SCENARIO-GATE (:550-553) | post-freeze | ARCH-FREEZE closed | out of EC |

EQO closure matrix (`EQO/EQO_MASTER_CLOSURE_MATRIX.md:13-37`): C07, C09, C10, C24, C25 NOT_MET; C13, C15, C16, C17, C22 NOT_VERIFIED; the other 15 PARTIALLY_MET; none MET.

## 12. EC-P task status (2026-12-05)

| Task | Status | Evidence / blocker |
|---|---|---|
| EC-P-00, 00b | done | section 0 |
| EC-P-01 | superseded | section 0 |
| EC-P-02 | partial | EC-0010 ACCEPTED, EC-0009 OPEN, Coordinator record missing, EC-0012 in PR #918 |
| EC-P-03 | done, published | PR #874 |
| EC-P-04 | not met | 097-B in_progress; smoke 3/3 blocked on FP-1 |
| EC-P-05, 13 | implemented, published | PR #916; 119-A/B tickets still plan_approved |
| EC-P-06 | partial / open | ticket records: 119-A verifier PASS-SCOPED (57 passed, 4 baseline failures); GREEN 57/4 and 119-B 100 passed. No final acceptance record of the merged SHA located; 4 baseline failures overlap EC-P-20. Real dependency: EC-P-05 and EC-P-13 only |
| EC-P-07 | no-op, unpublished | local ref `ec-s3/098-a-r19` (D-S3-1) |
| EC-P-08 | done, published | `GT/T-IGX-098-C.md` deviation record |
| EC-P-09 | in progress, unpublished | replay 122 passed, moved to quality_gate on local ref; verifier replay open |
| EC-P-10 | in progress, unpublished | 121-A approved; local ref `ec-s5-replay` @ 09e4ce35c; no remote branch |
| EC-P-11 | store done and published; composition open | 120-A merged (PR #910); see section 13 |
| EC-P-12 | partial | R13 batches B1, B3 published |
| EC-P-14 | partial, non-converging | 31/57, OD-S6-04; approval line fails verifier |
| EC-P-15, 16 | commissioned, published; verdicts absent | PR #863, SHA 3f24b7bdb |
| EC-P-17 | drafted, unpublished, unapproved | DEF133 section 1; 133-A plan_pending |
| EC-P-18 | drafted, unpublished | R19 reconstruction on `ec-s3/098-a-r19` |
| EC-P-19 | commission drafted, unpublished; audit not run | DEF133 section 2 |
| EC-P-20 | implemented, unpublished | 122-B approved; 2 of 4 failures fixed in tests (9 tests, 0 failures, no exit code: process hung); 2 owned by ARCH-FREEZE K1-F B3; `igx_gov ticket` not run |
| EC-P-21 | snapshot drafted, unpublished | DEF133 section 4 |
| EC-P-22 | sweep drafted, unpublished | DEF133 section 3: 129 CLOSED rows, 242 commit refs ancestors; 16 rows cite no commit |
| EC-P-23 | not started | needs FP-9 and verdicts |
| EC-P-26 | not done (no commission record located) | needs R19 definition published |

## 13. Dependency corrections

**EC-P-11 (supersedes K3 and the "no dependents" text in section 4).** The statement is false for the current design. PLAN_T-IGX-120-B (local ref `ec-s1/134a`, also `sign-t-igx-120b-r2`) section 2 requires T-IGX-119-A, T-IGX-120-A, T-IGX-134-A and the T-IGX-097-B seam, and its section 4 requires GCA host smoke 3/3, which is the 097-B test contract. So: 119-A + 120-A (merged) -> 134-A -> 120-B -> EC-P-04 -> R05-R09. U17 stays true only for R10-R12: no source ties durable stores to REPLAY-X. Real dependency. 134-A plan states UAEP post-run governance stays unarmed: a known product limit, not closed by this chain.

**EC-P-10 / P-S5.** Real: the 121-A write set (qualification code and two reports); no product dependency. Procedural: publishing the recorded approval, PR, then 098-B gate. A product merge after the disposition pin changes the delta and may require a new disposition; run FP-2 after FP-1 merges or accept re-running it.

**EC-P-14.** `uv run python -m scripts.governance.verify_ticket_approvals --ticket governance/tickets/T-IGX-098-D.md` at e65436548: exit 1, FAIL, "approval line does not match 'Approved: operator @ <ISO8601 with offset>' or 'Approved: operator-delegate @ ...'". The plan digest note in the ticket also says the batch plan has no separate digest sign-off. T-IGX-098-D approval does not pass. Further 098-D product writes need a valid line on the current digest (Operator, O-3).

**EC-P-04.** Real: FP-1. Procedural: approvals, 097-B lifecycle, acceptance record. 119-B is merged and is not a blocker. `harness_host_runtime.py` is written by 134-A and possibly 120-B (PLAN_T-IGX-119-B.md:45): one writer at a time.

**EC-P-06.** Real: merged code of EC-P-05/13. Procedural: acceptance record. It does not block FP-1 technically.

**Ticket id caveat.** `agent-env/plans/intelligence_x/IX_W0_W2.md:109` also mentions T-IGX-120-B (slug ii-w1-02): possible reuse, to be resolved before 120-B publishes.

## 14. Functional package queue

Order is priority. Packages are the delivery unit (no single-commit PRs). New ids are PROPOSED, not allocated: T-IGX-145..149 appear unused in `governance/tickets`, `git log --all` subjects and `agent-env/plans` at this snapshot; re-check before creating.

| Pkg | Does not work now -> will work | Closes | Independent proof | Progress effect | State | Write set |
|---|---|---|---|---|---|---|
| FP-0 R04 acceptance | R04 acceptance unrecorded -> one accepted contract and roadmap record | R04 Ver/Acc | File Exchange exit 0; Coordinator row | Acc +1 | IN FLIGHT: PR #918; REPORT merge pending; protected-path merge freeze applies to others | coordination/ (EC-0012), ROADMAP section 2 by Coordinator |
| FP-1 GCA production host governance (134-A + 120-B + 097-B close) | Strict GCA host cannot run post-run governance durably; smoke not 3/3 -> durable replay/metrics stores, fail-closed post-run verdict, tenant-bound host, smoke 3/3 | R05-R09, EC-P-04, EC-P-11 | verifier replay on exact SHA; 097-B contract; foreign-tenant negative test | Impl +5, Pub +5 | BLOCKED: 134-A "Approved: Pending", rebound 120-B digest ffc54d678... needs signature (signing session in progress per linked sessions); plus FP-0 freeze | `GT/plans/PLAN_T-IGX-134-A.md` write set (12 paths), then 120-B set; serialized |
| FP-2 REPLAY-X gates (121-A, close 098-B) | Two mechanical gates red on development -> green | R10, R12, R11 close | 121-A test contract by distinct session | Impl +2, Pub +2 | READY (approved on local ref); freeze rule may delay merge | 121-A write set (7 paths) |
| FP-D Publish drafted definitions and triage (122-B, 133-A, 098-A R19) | Definitions and 2 test fixes exist only locally -> canonical on development | EC-P-07/09/17/18/20/21/22; enables R15-R20 | `igx_gov ticket`; 122-B tests with exit code | enables FP-9 | 122-B, 098-A: READY; 133-A: BLOCKED on approval of digest b23319f2... | local refs `igx/t-igx-122-b`, `ec-s3/098-a-r19` |
| FP-A Audit verdict batch | Commissioned work has no verdict -> verdicts for R01-R03, R14, R19, SCHED-01, TRACE-X | EC-P-15/16/19/26 | auditor-owned records | Ver up to +5 requirements | BLOCKED: Operator must start auditor chat(s); R01/R19 wait for FP-D | auditor records only |
| FP-4 R13 closeout | 26 residuals unowned or unproven -> each has evidence or recorded owner | R13 | verifier recount of histogram | R13 Impl | BLOCKED: 098-D approval invalid (O-3) | 098-D write set |
| FP-5 STATE-X tests (A3-018), PROPOSED T-IGX-145-A | missing STATE-X test proof -> test coverage of the finding | part of R13 | targeted pytest | R13 residual -1 | BLOCKED: ticket and plan approval; scope to be cut from the finding | tests/qualification/state_x/ (TO BE SCOPED); serialize with 134-A classification file |
| FP-6 Multimedia vendor-import gate (A4-018), PROPOSED T-IGX-146-A | vendor imports not gated -> mechanical gate fails on violation | part of R13 | negative control | residual -1 | BLOCKED: ticket and plan approval | TO BE SCOPED |
| FP-7 FRZ coverage data (A6-005), PROPOSED T-IGX-147-A | coverage data gap -> data complete and checked | part of R13, C06 input | data gate | residual -1 | BLOCKED: ticket and plan approval; no FRZ promotion | TO BE SCOPED |
| FP-8 Enterprise audit runner (A6-008), PROPOSED T-IGX-148-A | no executable runner for the finding -> repeatable audit run | part of R13 | run on exact SHA | residual -1 | BLOCKED: ticket and plan approval; check ENT-AUDIT-X mechanisms first to avoid a duplicate | TO BE SCOPED |
| FP-9 Requalification and accounting (R15-R18, R20, EC-P-23), PROPOSED T-IGX-149-A | no requalification, no 151-task accounting, no valid consolidated report -> all produced | R15-R18, R20 | oracles of DEF133 section 1; independent exact-SHA audit | Impl +5 | BLOCKED: FP-D published, O-1, stable SHA after FP-1/FP-2 | docs/qualification evidence under EQO/ (TO BE SCOPED) |

READY now: FP-2; the 122-B and 098-A parts of FP-D (both subject to the FP-0 merge freeze). FP-0 is in flight.

## 15. Operator decision block (one batch)

| Id | Decision | Options | Recommendation | Consequence / cost |
|---|---|---|---|---|
| O-1 | R15-R18, R20 definitions. Recovered text exists but only in a local transcript outside the repository, translated from Polish (DEF133 section 1). No further definitions are invented here; status of the recovered set as canonical is PROPOSED | A adopt DEF133 as canonical; B supply original prompt text; C redefine | A, and publish via 133-A | without it R15-R18, R20 cannot close; B costs Operator time, strongest provenance |
| O-2 | R19: no quoted source definition exists. PROPOSED: the (a)/(b) text of 098-A "R19 definition" (reconstruction) | A confirm; B amend | A | without confirmation R19 audit tests an inference |
| O-3 | 098-D approval fails the verifier | A new conforming Operator or delegate line on current digest; B legacy exception | A | one signature; B weakens the check |
| O-4 | Sign 134-A (digest 04294d22...) and rebound 120-B (ffc54d678...) | A signing session; B Operator signs; C reject | A | blocks R05-R09 until done. Skip if the running signing session has recorded it |
| O-5 | Approve 133-A | A signing session; B hold | A | documentation only |
| O-6 | Start independent auditor chat(s) for R01-R03, R14, R19, SCHED-01, TRACE-X | A one auditor per subject; B one batched | B where roles allow independence | no Ver/Acc progress without it |
| O-7 | Residual product items A3-018, A4-018, A6-005, A6-008 | A approve four tickets as proposed; B one bundled ticket; C defer to stage owners | B (functional package, no single-commit PRs) | A/B add scope; C leaves R13 open |

## 16. Queue rules

Keep this section as the single ready queue: a package moves to READY only with a valid approval line, a stated write set that no running writer holds, and merged technical dependencies. Report progress as the four counts of section 10; update them in the PR that changes them.
