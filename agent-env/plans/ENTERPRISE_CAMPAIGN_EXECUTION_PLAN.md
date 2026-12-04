# Enterprise Campaign (EC) Execution Plan

Status: READY FOR EXECUTION (no task started), 2026-12-04
Baseline: `development @ ed7322dc8`
Author role: igx-architect (planning only). Nothing in this plan grants G6, IIAC or FRZ. Every new ticket needs a plan digest and an `Approved:` line (Operator, or operator-delegate with `Delegation:`) BEFORE implementation (`governance/tickets/README.md:1-57`). An implementer never writes its own `Approved:` line.
Conventions: citations are `path:line` (paths relative to repo root unless prefixed). Line anchors were taken at base 6554751a6 and may have shifted at ed7322dc8; EC-P-00 re-locates every anchor by grep before first use. `UNKNOWN(Uxx)` = not verifiable from files read; see section 8. No agent claims G6, IIAC or FRZ anywhere in this plan.

Path aliases:
- ROADMAP = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- EQO = `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/`
- T5 = `.tmp/session/ec-orch/` (orchestrator session state)
- GT = `governance/tickets/`

---------------------------------------------------------------------------------------------------
## 1. Scope and sources

### 1.1 Scope
In scope: delivering EC04 requirement packages R01-R20 (tickets 098-A, 098-B, 098-C, 098-D, 098-E, 097-B), accepting the EC-0007 candidate verification chain, checking and then publishing the P2 work (097-B) once its scope is settled, re-ticketing and re-verifying the P3 work (T-IGX-104-A), commissioning independent audits, and the closure evidence pack for the EC portion of the parent roadmap.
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
| Orchestrator-verified git facts, `origin/development @ ed7322dc8`, 2026-12-04 | existing tickets (100-A, 101-A, 102-A, 103-A); no 102-B, no 104+; `coordination/enterprise-campaign/` 0001..0008; 0008 published by 707e0b0a6; P1/P2/P3 not on origin |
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
| `agent-env/plans/dazzling-hatching-minsky-of-4dcb07ad-...md:6-85` | earlier orchestration plan (operating model :31-47, escalations :76-80) |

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
| R01 | Architecture recovery gate (package 0) (`GT/T-IGX-098-A.md:51`) | 0 / 098-A | `GT/T-IGX-098-A.md:17-30` | Recovery commit 5dff31b55 (:51); nexus import failure on `memory_provider_admission.py` (:54); in_progress (:42) | Nexus fix via NEW ticket T-IGX-106-A (D02); then 098-A closure | Operator approval of new ticket |
| R02 | Package A requirement (strict GCA startup scope) (`GT/T-IGX-098-C.md:17-25`) | A / 098-C | `GT/T-IGX-098-C.md:17-25` | validation_complete (:90-92); EC-0007 checkpoint :123-131 | Formal audit commission (EC-P-16) | AUD |
| R03 | Package A requirement (`GT/T-IGX-098-C.md:27-88`) | A / 098-C | same | validation_complete | Formal audit commission (EC-P-16) | AUD |
| R04 | Strict GCA startup lifecycle repair (`GT/T-IGX-098-C.md:94-122`, OD-EC-R04-LIFECYCLE-REPAIR-01) | A / 098-C | same | CP01 RED replayed on baseline; EC-0007 REPORT PARTIAL, CP03 BLOCKED (`coordination/enterprise-campaign/0007-*`); EC-0008 published (707e0b0a6): "EC-0007 candidate verified and accepted by an independent replay" (`0008-ec-0007-candidate-acceptance-verification`); Coordinator acceptance record to be confirmed from the 0008 receipt | R04 acceptance evidence = EC-0008 (D16); confirm receipt (EC-P-01); document CP01 deviation (D03, EC-P-08) | A + Coordinator |
| R05-R09 | Package B requirements (`GT/T-IGX-097-B.md:19-26`; ownership split OTLP/COMPAT/W4/EDER :28) | B / 097-B | tests only (:19-26); "Proposed residual scope" :49-70 (production proposal :53-59, tests/ticket :61-68) | line 15 lists only OD-EC-02 ids; heading :49 says "(not approved)"; in_progress (:94). P2 exists only on local branch `ec-orch/t6-mse` @ 457210625 (abe86bc79 tests, 457210625 fix + 097-B checkpoint); verifier EC-T6-V3 PASS-SCOPED (pytest 37 passed, 1 failed = documented GCA smoke residual) | EC-P-00b scope check of the paths 457210625 touches; Operator scope decision if outside :21-26; P2 publication (EC-P-03); heading text fix (D09) and consumer follow-up (EC-P-12); acceptance only when R05-R09 complete (EC-P-04) | A (scope of :49-70 disputed) |
| R10 | REPLAY-X red mechanical gates (`GT/T-IGX-098-B.md:44,52`) | C / 098-B | `GT/T-IGX-098-B.md:17-25` | in_progress; checkpoints :38-52; PACKAGE_C_QUALIFICATION.json:3-11 | Red gate diagnosis (D05, EC-P-10) | A |
| R11 | Package C: LKW replay disposition (`coordination/enterprise-campaign/0004`, `0005`) | C / 098-B | same | Disposition published and verified (0004, 0005) | Close within 098-B after EC-P-10 | Coordinator |
| R12 | The 098-B test contract (`GT/T-IGX-098-B.md:29-32`) | C / 098-B | same | in_progress | Satisfy and verify the :29-32 contract (EC-P-10); no source ties durable stores to it (U17) | A |
| R13 | Package D: W4 owner delivery; histogram 30/57 (`GT/T-IGX-098-D.md:56`) | D / 098-D | `GT/T-IGX-098-D.md:15-23` | in_progress per ticket; `PACKAGE_D_W4_OWNER_DELIVERY_*` | Batches under 098-D (D06, EC-P-14); batch scoping UNKNOWN U15 | A |
| R14 | Package E (`GT/T-IGX-098-E.md:29-53`) | E / 098-E | per ticket | Apply commit 9b456ca7c; validation_complete | Formal audit commission (EC-P-15) | AUD |
| R15 | UNKNOWN U01 (no definition in any file read). TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | UNKNOWN (NOT_RUN) | Definition task EC-P-17 | O (Operator confirms definition) |
| R16 | UNKNOWN U02. TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | UNKNOWN (NOT_RUN) | EC-P-17 | O |
| R17 | UNKNOWN U03. TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | UNKNOWN (NOT_RUN) | EC-P-17 | O |
| R18 | UNKNOWN U04. TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | UNKNOWN (NOT_RUN) | EC-P-17 | O |
| R19 | Package-0 requirement; only a package label found; G6/IIAC open (`GT/T-IGX-098-A.md:57`). TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | 0 / 098-A | `GT/T-IGX-098-A.md:17-30` | open (NOT_RUN) | Define from sources (EC-P-18) then audit commission | AUD |
| R20 | UNKNOWN U05. TERMINAL_REPORT.json disposition: R15-R19 NOT_RUN, R20 PASS (:22-27) | UNKNOWN | UNKNOWN | PASS recorded without a located definition | Definition still needed to substantiate PASS; confirm via EC-P-17 | O |

Note: R05-R09 and R10-R12 are grouped where the tickets do not split them; per-requirement split is UNKNOWN beyond the ticket scope lines (U15 covers the same gap for R13).

---------------------------------------------------------------------------------------------------
## 3. Decision log

Blanket authority for rows D01-D18, except where a row says otherwise, is the verbatim Operator statement of 2026-12-04: "Wykonaj wszystkie kroki autonomicznie. Wszystkie decyzje zaakceptuj jako domyślne". It authorizes the defaults below. It does NOT authorize agent attestation of G6/IIAC/FRZ, SDD mechanism changes, or any push/PR/merge. The blanket default also does not cure a factual mismatch in a source (D09, D18). The push that publishes this plan rests on a separate Operator chat instruction (quoted in D18).

| Id | Question | Default taken | Authority | Consequence |
|---|---|---|---|---|
| D01 | EVOL-X A-11 clearing | Tracked as an external gate (T-IGX-101-A); EC never edits EVOL-X | Operator statement | Any task needing A-11 cleared waits; EC-P-21 only records gate state |
| D02 | R01 nexus import in `intergrax/applications/_shared/memory_provider_admission.py` (098-A:54) | New dedicated ticket T-IGX-106-A (provisional id), not a wider 098-A write set | Operator statement | 098-A write set unchanged; one extra ticket (EC-P-07) |
| D03 | R04 CP01 RED replayed on baseline | Accepted as documented deviation | Operator statement | EC-P-08 records it; no code change; Coordinator acceptance still needed |
| D04 | R15-R18, R20 undefined | Reconstruct from EQO sources, else UNKNOWN plus definition task | Operator statement | EC-P-17; they cannot reach acceptance before definitions are approved |
| D05 | REPLAY-X red gates | Diagnosis task inside 098-B write set; if fix outside it, new ticket | Operator statement | EC-P-10; possible new ticket from T-IGX-111-A upward |
| D06 | R13 granularity | Worked in batches under 098-D | Operator statement | EC-P-14 sub-batches; each batch has its own plan digest |
| D07 | SCHED-01 | Commission an independent SCHED-01 auditor | Operator statement | EC-P-19; auditor session distinct from implementer/verifier; agent never attests |
| D08 | Pre-LLM default-allow decision (working name "102-B", which never existed) | Ticket that stamps bundle provenance, named T-IGX-105-A or the next free id | Operator statement | EC-P-13; id confirmed in EC-P-00 |
| D09 | 097-B approval state: line 15 lists only the OD ids, heading :49 says "(not approved)" | Heading text fix only after EC-P-00b. Approval of :49-70 is never inferred from the line 15 wording | Operator statement (limited; does not cure the mismatch) | Edit confined to `GT/T-IGX-097-B.md`, done by the implementer in EC-P-12 after EC-P-00b; Operator scope decision if EC-P-00b finds paths outside :21-26 |
| D10 | GCA host replay/metrics stores | In-memory store not acceptable in production; durable-store composition ticket T-IGX-107-A before any future GCA host wiring | Operator statement (Operator default only, U17) | EC-P-11 is its own task and a prerequisite only for future GCA host wiring; it is not a dependency of EC-P-10 or EC-P-12 |
| D11 | 4 pre-existing failures on development | Triage task; owner identified from git history | Operator statement | EC-P-20 triage task; no code change until the owner is identified |
| D12 | R02, R03, R14 | Formal G6/IIAC audits commissioned; agents never attest | Operator statement | EC-P-15, EC-P-16 |
| D13 | R19 | Defined from the sources | Operator statement | EC-P-18 |
| D14 | Ticket gate | Every item needs a new ticket with plan digest and `Approved:` before implementation | Operator statement + `GT/README.md:1-57` | Ticket drafting is a gate task inside each implementation task |
| D15 | Operator-delegate approvals | Separate signing session (IIAC Amendment 01, process_enforced) | Operator statement + prior record | Plan approvals signed by a session distinct from author and implementer |
| D16 | Former N1: published EC-0008 collides with the orchestrator's P1 (`ec-orch/t2-ec0008`) | The published EC-0008 (SDD route, 707e0b0a6) is authoritative; P1 branch withdrawn, never published. EC-P-01 diffs the P1 098-C ticket repair (commit bf1a81265) against the 098-C ticket on development. Residual repair needed: publish as EC-0009 (next free File Exchange id) with its own SPEC, REPORT and a distinct verifier. Otherwise record "superseded, no-op". EC-P-02 accepts that record; if R04 is already accepted by EC-0008, R04 acceptance evidence = EC-0008 and EC-P-02 = no-op confirmation | Operator statement | EC-P-01 must also read the 0008 receipt to confirm the Coordinator acceptance record (the title says "accepted"; the record itself is not yet read). Resolves U14 |
| D17 | Former N2/N3/N4: P3 (production GovernanceService composition, branch `ec-orch/t7-102a-impl`) collides with existing T-IGX-102-A (EC-0008 verification, plan digest 1f9a82cc..., `GT/T-IGX-102-A.md`, `GT/plans/PLAN_T-IGX-102-A.md`); 103-A is taken; 102-B never existed | P3 is re-ticketed as T-IGX-104-A with a fresh plan file and digest and a new `Approved:` line from a separate signing session (D15). The verified commits are rebased onto development with the ticket renamed; the product diff stays identical and is re-verified by a distinct verifier. Old local branches are not published. All other new tickets are numbered from T-IGX-105-A upward | Operator statement | EC-P-05/06; one extra approval cycle; provisional ids in section 4. Resolves U09 |
| D18 | P2 = branch `ec-orch/t6-mse` @ 457210625, ticket T-IGX-097-B, R05-R09 Package B partial (abe86bc79: tests for strict host authorization-boundary materialization, 2 new cases; 457210625: the strict GCA runtime materializer attaches the host `MeaningfulSideEffectAuthorizationBoundary` and fails closed when absent, plus 097-B checkpoint). Verifier EC-T6-V3: PASS-SCOPED | Push authority is the Operator's chat instruction, verbatim: "wszystkie zmiany zakomituj, wypchnij na development i wróć do mnie w momencie, kiedy pełna roadmapa w formie planu będzie gotowa". It covers publishing this plan only. P2 is NOT published with the plan: its production edits (457210625) fall under the 097-B "Proposed residual scope" (:49-70), whose approval is disputed (D09). EC-P-00b confirms the touched paths against 097-B:21-26; if outside, escalate to the Operator for an explicit scope decision | Operator chat instruction (plan push only); P2 scope = Operator decision if needed | EC-P-03 = P2 publication, depends on EC-P-00b plus an Operator push. EC-P-04 depends on EC-P-12. Resolves U07 |

### 3.1 Open decisions
None open at plan publication. Former N1-N4 are resolved by D16-D17; D18 leaves one conditional Operator decision (P2 scope), which EC-P-00b raises only if the check fails. U07, U09 and U14 are resolved.

---------------------------------------------------------------------------------------------------
## 4. Task catalogue

Type codes: IMPL implementation, VER verification, AUDC audit-commission, PUB publication, DEF definition. Every IMPL task on a new ticket carries an embedded "ticket gate": draft ticket (Scope, Plan digest, Test contract, Out of scope), then separate-session approval, state plan_approved, before any code. "Accept" for File Exchange tasks means Coordinator via `file_exchange_accept.py` plus a distinct-session verifier REPORT. New ticket ids are provisional, assigned from T-IGX-105-A (T-IGX-104-A is reserved for P3, D17) and confirmed by EC-P-00. Provisional allocation: 104-A = EC-P-05; 105-A = EC-P-13; 106-A = EC-P-07; 107-A = EC-P-11; 108-A = EC-P-17; 109-A = EC-P-20; 110-A = EC-P-23; 111-A and up = reserve (EC-P-10 contingency).

| Id | Goal / reqs | Ticket | Write set | Depends / parallel | Type | Test / verification contract | Acceptance criterion | First concrete action |
|---|---|---|---|---|---|---|---|---|
| EC-P-00 | Re-verify baseline SHA and id allocation (D16-D18 facts) on current origin/development; re-locate every line anchor of this plan by grep before first use | none (read-only; result in T5 note) | none | - ; blocks new-ticket drafting | VER | Read-only inspection; zero pytest | `ed7322dc8` confirmed ancestor of origin/development; used/free id table matches the provisional allocation; anchor table (old line -> current line) signed off by orchestrator | `git merge-base --is-ancestor ed7322dc8 origin/development`, then `git ls-tree --name-only origin/development governance/tickets/ coordination/enterprise-campaign/`; write tables to `.tmp/session/ec-orch/id_allocation.md` |
| EC-P-00b | Scope check of P2 (D09, D18): confirm the paths 457210625 touches against 097-B:21-26; if outside, escalate to the Operator for an explicit scope decision; never infer approval from line 15 | T-IGX-097-B (existing) | none (read-only) | EC-P-00 ; no implementer slot | VER | Path table: each path touched by abe86bc79 and 457210625 marked inside/outside :21-26 and :49-70; zero pytest | Table recorded; either all paths inside :21-26, or an Operator scope decision is recorded (ESCALATION raised) | `git show --name-only abe86bc79 457210625` and `git show origin/development:governance/tickets/T-IGX-097-B.md` lines 15-70 (read with offset/limit) |
| EC-P-01 | R04 / P1 residue (D16): compare P1 ticket repair with development; confirm 0008 acceptance receipt | existing 098-C (checkpoint edit only if residual) | `GT/T-IGX-098-C.md`; `coordination/enterprise-campaign/0009-*` only if a residual is published | EC-P-00 ; with EC-P-05 drafting | PUB | Diff of bf1a81265 vs development 098-C (garbled chars at :125-130); read 0008 receipt; docs gate pair if anything is published | Either "superseded, no-op" recorded, or EC-0009 REPORT published with distinct verifier | `git diff origin/development bf1a81265 -- governance/tickets/T-IGX-098-C.md`; then read the 0008 REPORT/receipt under `coordination/enterprise-campaign/0008-ec-0007-candidate-acceptance-verification/` |
| EC-P-02 | Acceptance of the EC-P-01 record (D16); if R04 already accepted by EC-0008, no-op confirmation | `GT/T-IGX-102-A.md` (existing; EC-0008 verification record, R04 evidence on 098-C) | none (Coordinator acceptance only) | EC-P-01 ; serial | VER | `file_exchange_accept.py` read-only on 0008 (or 0009); required workflows green on `push` runs | exit 0 ACCEPTED, or recorded no-op with EC-0008 as R04 evidence | Read `scripts/governance/file_exchange_accept.py:1-45`, run it read-only on the 0008 record |
| EC-P-03 | P2 publication (D18): `ec-orch/t6-mse` @ 457210625 (abe86bc79, 457210625), 097-B, R05-R09 partial | T-IGX-097-B (existing) | none (already committed on the P2 branch) | EC-P-00b + an Operator push ; serial | PUB | Content check; EC-T6-V3 PASS-SCOPED stands (37 passed, 1 failed = documented GCA smoke residual) | P2 content present on development after the Operator push (SHA reachable or equivalent diff) and the 097-B scope question closed by EC-P-00b | Only after EC-P-00b passes or the Operator scope decision is recorded: hand the Operator the publication request (branch, SHAs, EC-P-00b path table); no push by agents |
| EC-P-04 | Coordinator acceptance of R05-R09 (097-B) once complete (D18) | T-IGX-097-B | none | EC-P-12 ; serial | VER | `file_exchange_accept.py` exit 0 on the 097-B record | ACCEPTED | When released by EC-P-12: confirm 097-B is `quality_gate`, then run the accept script |
| EC-P-05 | P3 re-ticketed as T-IGX-104-A: production GovernanceService composition; rebased verified commits (D17) | T-IGX-104-A (new) | `intergrax/runtime/governance/production_governance_composition.py`, `governance_policy_decision_evidence_recording.py`, `intergrax/applications/_shared/runtime_config_bridge.py`, two tests (from T5 draft) | EC-P-00, ticket gate ; implementer slot | IMPL | One pytest over the two tests plus `ruff` on touched files; import-boundary check; product diff identical to P3 | Tests green on exact SHA; product diff identical (`git patch-id` of product paths); distinct verifier REPORT | Draft `GT/T-IGX-104-A.md` and a fresh `GT/plans/PLAN_T-IGX-104-A.md` from T5 `T-IGX-102-A.draft.md`, rename ticket id; request separate-session `Approved:` |
| EC-P-06 | T-IGX-104-A acceptance | T-IGX-104-A | none | EC-P-05 ; serial | VER | Independent verifier replay on exact SHA; accept script | ACCEPTED | Spawn a distinct verifier session; `git rev-parse HEAD` of the 104-A branch, then one pytest over the two tests |
| EC-P-07 | R01 nexus import fix in `intergrax/applications/_shared/memory_provider_admission.py` (D02; 098-A:54) | T-IGX-106-A (new) | `intergrax/applications/_shared/memory_provider_admission.py` + tests TO BE SCOPED | EC-P-00, ticket gate ; implementer slot | IMPL | Targeted pytest for the module (one command); nexus import check; `ruff` | Import failure gone; no tier violation | Read `GT/T-IGX-098-A.md:51-57`; grep the import chain in `memory_provider_admission.py`; draft `GT/T-IGX-106-A.md` |
| EC-P-08 | R04 CP01 RED deviation record (D03) | 098-C (docs checkpoint) | `GT/T-IGX-098-C.md` only | EC-P-02 ; with EC-P-10 | PUB | Docs only | Deviation stated with evidence line; Coordinator acceptance | Read `GT/T-IGX-098-C.md:94-131`; draft the deviation paragraph citing the CP01 RED replay |
| EC-P-09 | 098-A closure: R01 recovery verified after EC-P-07; R19 handled by EC-P-18 | 098-A | none (verifier REPORT only); an implementer updates the 098-A lifecycle line | EC-P-07, EC-P-18 ; serial | VER | Independent verifier replay | 098-A lifecycle to quality_gate, not closed by agents | Grep open items in `GT/T-IGX-098-A.md:40-60` once 106-A is accepted |
| EC-P-10 | R10 (REPLAY-X red mechanical gates, 098-B:44,52), R11 close-out and R12 (098-B test contract :29-32): red gate diagnosis within 098-B write set (D05); if fix outside, open new ticket from T-IGX-111-A and stop | 098-B (existing) | `GT/T-IGX-098-B.md:17-25` | EC-P-00 only (diagnosis) ; implementer slot | IMPL | `GT/T-IGX-098-B.md:29-32` contract; one pytest | Diagnosis note + fix, or a drafted new ticket | Read `GT/T-IGX-098-B.md:29-52` and `PACKAGE_C_QUALIFICATION.json:3-11`; run one pytest to reproduce the red gate |
| EC-P-11 | Durable-store composition for GCA host replay/metrics stores (D10); prerequisite only for future GCA host wiring (U17) | T-IGX-107-A (new) | TO BE SCOPED (production composition only; no new vendor, no config) | EC-P-00, ticket gate ; lowest priority slot; no dependents in EC | IMPL | Restart-survival test, one pytest command | Durable store verified; in-memory store not used in production composition | Grep GCA host for in-memory replay/metrics store construction (`intergrax/` and `agents/`); draft `GT/T-IGX-107-A.md` with write set |
| EC-P-12 | 097-B: heading text fix at `GT/T-IGX-097-B.md:49` (D09, only after EC-P-00b) and consumer follow-up (R05-R09, proposal :53-68) on top of published P2; production set only within scope settled by EC-P-00b | T-IGX-097-B (existing) | `GT/T-IGX-097-B.md:19-26` tests; production set :53-59 per proposal if its scope is settled | EC-P-03 ; takes first free implementer slot | IMPL | Tests per ticket :40-47, :85-86, :90; one pytest | Heading fixed; consumer tests green; R05-R09 complete | Grep `not approved` in `GT/T-IGX-097-B.md`; fix heading in the first commit after P2 is on development |
| EC-P-13 | Stamp bundle provenance on the pre-LLM default-allow decision (D08) | T-IGX-105-A (new) | TO BE SCOPED | EC-P-00, ticket gate ; implementer slot | IMPL | Provenance assertions, one pytest | Provenance present in decision record | Grep the pre-LLM default-allow decision path under `intergrax/runtime/governance/`; draft `GT/T-IGX-105-A.md` |
| EC-P-14 | R13 batches under 098-D (D06); histogram 30/57 (`GT/T-IGX-098-D.md:56`) | 098-D (existing) | `GT/T-IGX-098-D.md:15-23`; per-batch set TO BE SCOPED (U15) | EC-P-00 ; max 2 implementers | IMPL | Per batch: batch plan digest; one pytest | Each batch verified; histogram reduced to target stated in batch plan | Read `GT/T-IGX-098-D.md:15-56` and `PACKAGE_D_W4_OWNER_DELIVERY_*`; write batch-1 plan digest |
| EC-P-15 | Commission formal G6/IIAC audit for R14 (098-E) (D12) | 098-E | none | EC-P-02 ; with EC-P-16 | AUDC | Commission text only; auditor session independent | Commission issued; verdict recorded by auditor, not by agents | Read `GT/T-IGX-098-E.md:29-53` and commit 9b456ca7c; draft commission from the T5 commission template |
| EC-P-16 | Commission formal G6/IIAC audits for R02, R03 (098-C) (D12) | 098-C | none | EC-P-02, EC-P-08 ; with EC-P-15 | AUDC | As above | Commission issued | Read `GT/T-IGX-098-C.md:17-92`; draft commission on the exact SHA |
| EC-P-17 | Define R15-R18 and R20 from EQO sources (D04); R20 is recorded PASS (TERMINAL_REPORT.json:22-27) without a located definition; else mark UNKNOWN and escalate for Operator text | T-IGX-108-A (new) | doc only (`.tmp/` draft then ticket) | EC-P-00 ; with any | DEF | Source citations per requirement | Operator-approved definitions | Grep `R15`..`R20` in `EQO/runs/` and `TERMINAL_REPORT.json:7-44` |
| EC-P-18 | Define R19 from the sources (D13) | 098-A (existing) | `GT/T-IGX-098-A.md:17-30` | EC-P-00 ; with EC-P-17 | DEF | Source citations | Definition approved; audit commissioned afterwards | Read `GT/T-IGX-098-A.md:57` and `ARCHITECTURE_RECOVERY_PACKAGE_0.json`; grep `R19` |
| EC-P-19 | Commission independent SCHED-01 auditor (D07) per T5 `T5_SCHED01_AUDIT_COMMISSION.md`; ROADMAP :441, pin 433ff5fb9 | none (commission) | none | EC-P-00 ; parallel | AUDC | Pin currency check vs development HEAD (U13) | Commission issued on an exact SHA | `git merge-base --is-ancestor 433ff5fb9 origin/development`; read `T5_SCHED01_AUDIT_COMMISSION.md` |
| EC-P-20 | Triage the 4 pre-existing failures on development; owner from git history (D11) | T-IGX-109-A (new, triage note only) | none (triage note) | EC-P-00 ; single test slot | VER | One pytest run to enumerate; blame by file | Owner and cause stated per failure (U11); no code change until the owner is identified | One `uv run pytest` over the failing paths on a clean development worktree; then `git log -- <file>` per failure |
| EC-P-21 | Track external gates: EVOL-X A-11 (T-IGX-101-A, D01), ARCH-FREEZE (ROADMAP :549), TRACE-X residual owner (:451, :460, U08); no polling | none | none | - ; continuous, no polling | VER | State read from git/tickets when needed | Gate states recorded in the closure pack | Read `GT/T-IGX-101-A.md` state field and ROADMAP :441-460, :549 |
| EC-P-22 | Sweep of closed section 3 rows used as predecessors (coverage 1.4.1 DONE class) | none | none | EC-P-00 ; parallel | VER | Read-only | No contradiction found, or finding escalated | Grep `CLOSED` status rows in ROADMAP :388-553 |
| EC-P-23 | Final EC closure evidence pack and independent exact-SHA audit commission (ROADMAP :147-155, :352-361) | T-IGX-110-A (new) | docs only | all of EC-P-00..22 including 00b ; last | PUB + AUDC | Pack lists every task's recorded acceptance artifact | Auditor verdict recorded; Operator decides closure | When released: list every task with its accept-script exit code or artifact path in a pack skeleton under `.tmp/session/ec-orch/` |

Task count: 25 (EC-P-00, EC-P-00b, EC-P-01 .. EC-P-23).

---------------------------------------------------------------------------------------------------
## 5. Waves and DAG

### 5.1 Wave 0 - start conditions (no task started)
1. Preconditions: this plan is pushed by the Operator-authorized push (D18); the plan commit is made by an implementer-role session at the Operator's request (orchestrator `may_commit: false`), and EC-P-00 confirms that commit is on origin/development. EC-P-00 re-verifies the baseline SHA, the id allocation and the line anchors. EC-P-00b runs the read-only P2 scope check; its outcome (all paths inside 097-B:21-26, or an Operator scope decision) gates EC-P-03.
2. Tickets to draft first (each needs a plan digest and a separate-session `Approved:` line, D14/D15), in this order: T-IGX-104-A (P3 re-ticket, fresh plan file and digest, EC-P-05); T-IGX-106-A (R01 nexus, EC-P-07); T-IGX-105-A (pre-LLM stamp, EC-P-13); T-IGX-107-A (durable store, EC-P-11) last because it is off every dependency chain (U17).
3. First parallel batch (at most 2 implementers, one pytest at a time): slot A = EC-P-10 (existing 098-B ticket, no ticket gate, diagnosis only); slot B = EC-P-05 as soon as T-IGX-104-A is approved (its re-verification queues for the test slot). EC-P-12 takes the first free slot the moment EC-P-03 completes; EC-P-07 and EC-P-13 follow as slots free. Work needing no implementer or test slot starts at once: EC-P-00, EC-P-00b, EC-P-01, EC-P-17, EC-P-18, EC-P-19, EC-P-22, EC-P-21 read.
4. Critical path (from the real dependencies): EC-P-00 -> EC-P-00b -> [Operator scope decision if needed] -> EC-P-03 (Operator push) -> EC-P-12 -> EC-P-04 -> EC-P-23. Secondary path: EC-P-00 -> EC-P-01 -> EC-P-02 -> EC-P-08 -> EC-P-16 -> EC-P-23 (shrinks if EC-P-01 is a no-op). Third: EC-P-00 -> ticket gate T-IGX-106-A -> EC-P-07 -> EC-P-09 -> EC-P-23.

### 5.2 Waves
- Wave 1 (docs and read-only, no implementer slot): EC-P-00, EC-P-00b, EC-P-01, EC-P-17, EC-P-18, EC-P-19, EC-P-22; ticket drafting and delegate approvals for waves 2-3; EC-P-03 as soon as its conditions are met.
- Wave 2: EC-P-02 (acceptance); implementation: EC-P-10, EC-P-05, EC-P-12 (when released), then EC-P-07 and EC-P-13 as slots free; EC-P-11 last (max 2 implementers concurrently; one test slot).
- Wave 3: EC-P-06, EC-P-08, EC-P-09, EC-P-14 (batches), EC-P-20.
- Wave 4: EC-P-04 (after EC-P-12), EC-P-15, EC-P-16 (audit commissions after acceptances).
- Wave 5: EC-P-21 final read, EC-P-23.

### 5.3 Text DAG
```
EC-P-00 --+--> EC-P-00b --> EC-P-03 --> EC-P-12 --> EC-P-04      (critical path; Operator push gates EC-P-03)
          +--> EC-P-01 --> EC-P-02 --+--> EC-P-08 --> EC-P-16
          |                          +--> EC-P-15
          +--> EC-P-05 --> EC-P-06
          +--> EC-P-07 --> EC-P-09 <-- EC-P-18
          +--> EC-P-18, EC-P-17
          +--> EC-P-10            (diagnosis; depends on EC-P-00 only)
          +--> EC-P-11            (no dependents inside EC; prerequisite for future GCA host wiring only)
          +--> EC-P-13, EC-P-14, EC-P-19, EC-P-20, EC-P-22
EC-P-21 (external gates: EVOL-X A-11, ARCH-FREEZE, TRACE-X owner)  -- no predecessors
All EC-P-00..22 (including EC-P-00b) --> EC-P-23
```
External gates (outside EC control): EVOL-X A-11 (T-IGX-101-A); ARCH-FREEZE (ROADMAP :549, Arch-Freeze roadmap); Operator live qualification (ROADMAP :250-259); TRACE-X residual owner (U08); Operator-only push/PR/merge for every published candidate (the plan push of D18 excepted); a possible Operator scope decision on P2 (D09/D18); auditor verdicts (formal G6/IIAC).
EQO critical path (not EC): W0-01, W0-03, W2-01, W3-WB01, W3-WB03, X-01..03, FCS, W7-01..03, M3, W8-01, W8-CLS, W9-01, W9-02 (DAG :4-22). EC feeds inputs only.

---------------------------------------------------------------------------------------------------
## 6. Execution protocol

### 6.1 Lifecycle per task
plan (architect or orchestrator drafts ticket with Scope, Plan digest, Test contract, Out of scope) -> approve (`Approved:` Operator or operator-delegate with `Delegation:`, signed by a separate session; D15) -> implement (implementer, own worktree via `/igx-worktree`, `<parent>/_wt/<repo-name>/<slug>`, commit trailer `Ref: governance/tickets/T-IGX-<NN>-<L>.md`, English commit text) -> verify (distinct-session verifier, one pytest at a time, exact SHA) -> review (igx-reviewer, distinct) -> publish (File Exchange SPEC/REPORT; Operator pushes) -> accept (Coordinator, `file_exchange_accept.py` exit 0; required workflows "Regression gate" and "File Exchange" on `push` runs).
Ticket lifecycle states: draft, plan_pending, plan_approved, in_progress, quality_gate, ready_for_audit, closed (`GT/README.md:1-57`). Agents never set `closed` for G6/IIAC-relevant tickets.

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
4. Id collision or published-record conflict (new collision after EC-P-00; an EC-0009 id already used).
5. Request to claim or imply G6, IIAC, FRZ, EQO_CLOSED, or any attestation.
6. Plan/rules/code contradiction, unplanned architecture, scope/cost/reversibility decision.
7. Need for push, PR, merge, GitHub setting changes, vendor, Docker, or production configuration (the plan-publication push of D18 excepted).
8. Missing definition for R15-R18, R19, R20 after EC-P-17/18 (Operator text needed).
9. In-memory store proposed for production composition (D10).
10. Verifier unable to be distinct from implementer (session independence failure).
11. Rebased P3 product diff differs from the verified P3 diff (D17), or a withdrawn branch is proposed for publication.
12. EC-P-00b finds paths touched by 457210625 outside 097-B:21-26: stop, do not infer approval from the line 15 wording, ask the Operator for an explicit scope decision (D09, D18).

---------------------------------------------------------------------------------------------------
## 7. Exit criteria for EC scope

When all of the following hold, the orchestrator prints `PLAN COMPLETE` with a short summary and "EC exit criteria evidenced". ROADMAP_COMPLETE is declared only by the Operator or an independent auditor; global stage closure stays with them.
1. Every task is complete by its own acceptance criterion in section 4. File Exchange/IMPL tasks need accept exit 0 or a recorded no-op. VER/DEF/AUDC tasks need a recorded artifact path or an Operator-approved record.
2. Every requirement R01-R20 has a definition approved by the Operator (R15-R20 gaps closed; U01-U06 resolved; R20 PASS substantiated), a ticket in `ready_for_audit` or `closed` per the ticket rules (`GT/README.md:1-57`), and for R02, R03, R14, R19 a recorded external auditor verdict (D12, D13). Agents never attest.
3. SCHED-01 (:441) has an independent exact-SHA audit verdict; TRACE-X residuals (:451, :460) have a named owner and disposition (U08).
4. Roadmap closure rules satisfied: status lifecycle (ROADMAP :292-302), independent exact-SHA audit (:352-361, :147-155), and an atomic update of section 3, section 5 and the freeze checklist at closure (:352-361, :127-156). The update is performed by the authorized role, not by EC agents.
5. Coverage statement (section 1.4) re-run with no row in "EC" class left open; external and gated rows unchanged and explicitly named (ARCH-FREEZE :549; SCENARIO-* :550-553; PROD-Q live slice :534, :250-259).
6. No EQO_CLOSED, G6, IIAC, or FRZ claim appears in any EC artifact (EQO terminal status stays `EQO_NOT_CLOSED_EXACT_BLOCKERS` unless the certifier changes it; CLOSURE_MATRIX :96).
7. The 4 pre-existing failures have a triaged owner (EC-P-20) and none was introduced by EC changes; the documented GCA smoke residual is explained in the pack.
8. The 097-B scope question (D09/D18) is closed by a recorded EC-P-00b table or Operator decision before any P2 publication.

---------------------------------------------------------------------------------------------------
## 8. Open risks and UNKNOWNs

### 8.1 Risks
| Id | Risk | Mitigation |
|---|---|---|
| K1 | A new id collision appears between plan publication and ticket drafting (EC-0009, T-IGX-104-A..110-A) | EC-P-00 re-check immediately before each ticket file is written; trigger 4 |
| K2 | Single test slot makes verification the bottleneck | Batch paths per pytest; docs tasks first |
| K3 | Durable-store ticket (D10) has no source tie to R05-R12 (U17); treating it as a dependency would lengthen the critical path for no evidenced reason | EC-P-11 stays a standalone, lowest-priority task with no dependents |
| K4 | R13 batches (D06) may not converge on histogram target | Batch plan states target; escalate if no progress |
| K5 | EVOL-X A-11 not cleared blocks dependent verifications | Tracked gate only (D01); no workaround edits |
| K6 | Delegate approvals depend on a separate signing session being available | Plan signing sessions in wave 1 |
| K7 | Published immutable records contain errors (e.g. garbled text at `GT/T-IGX-098-C.md:125-130`) | Repair in the ticket (mutable), not the published REPORT |
| K8 | Agents drifting toward attestation language | Reviewer check; escalation trigger 5 |
| K9 | The P3 rebase (D17) changes the product diff or conflicts with ed7322dc8 and later commits | Compare `git patch-id` of product paths; trigger 11; distinct verifier |
| K10 | The P2 scope decision (D09/D18) is slow or negative, stalling EC-P-03, EC-P-12, EC-P-04 and so the critical path | Run EC-P-00b first in Wave 1; escalate immediately with the path table (trigger 12) |

### 8.2 UNKNOWN register (file checked noted)
Resolved and removed: U07 (P2 identity, D18), U09 (ids, D17), U14 (EC-0008 vs P1, D16).

| Id | UNKNOWN | File(s) checked |
|---|---|---|
| U01 | Definition of R15 (TERMINAL_REPORT.json: NOT_RUN) | TERMINAL_REPORT.json:7-44; tickets 098-A..E |
| U02 | Definition of R16 (NOT_RUN) | same |
| U03 | Definition of R17 (NOT_RUN) | same |
| U04 | Definition of R18 (NOT_RUN) | same |
| U05 | Definition of R20; TERMINAL_REPORT.json records PASS (:22-27) but no definition was found, so the PASS is unsubstantiated | same |
| U06 | Definition of R19 beyond package label (`GT/T-IGX-098-A.md:57`) (NOT_RUN) | 098-A |
| U08 | Closure owner of TRACE-X residual rows (ROADMAP :451, :460) | ROADMAP section 3 |
| U10 | EQO master Cursor plan `eqo_closure_master_7499b85e.plan.md` not in repo; W0/W3/X/CL/RV item detail not read | `EQO_MASTER_COMPLETION_PLAN.md:1-31` |
| U11 | Identity and owners of the 4 pre-existing failures | no test run possible in the planning session |
| U12 | Expected time of EVOL-X A-11 clearance | `GT/T-IGX-101-A.md` (plan_approved only) |
| U13 | Whether SCHED-01 pin 433ff5fb9 is still current vs development HEAD | ROADMAP :441 |
| U15 | Per-requirement split R05-R09, R10-R12 and per-batch write set for R13 | `GT/T-IGX-097-B.md`, `098-B`, `098-D` scope lines |
| U16 | Current CI status ("Regression gate", "File Exchange" on `push`) for merge 6554751a6 and ed7322dc8 | no network/gh access |
| U17 | No source ties durable GCA replay/metrics stores to R05-R12; D10 is an Operator default only | `GT/T-IGX-097-B.md`, `GT/T-IGX-098-B.md`, EQO package files |

Unknown count: 14 (U01-U06, U08, U10-U13, U15, U16, U17).
