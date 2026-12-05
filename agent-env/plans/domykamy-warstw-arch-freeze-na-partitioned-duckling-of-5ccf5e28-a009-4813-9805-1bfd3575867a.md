# AF-CLOSE — ARCH-FREEZE closure master orchestration plan

Date: 2026-11-26. Read pin: local `development` `bea81c492` (origin `1c0b12035`, diverged 5/4).
Owner: this session = **AF-CLOSE orchestrator**. Sub-sessions (model `sonnet`) plan first, implement only on `GO`.

## 1. Context

The Operator asked to finish the ARCH-FREEZE layer against the canonical roadmap
(`docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, row ARCH-FREEZE R:499, Path B §2.0.3)
and the enterprise quality canon (FRZ checklist/matrix, MEP-AF2 v2.1 N1–N13, ECAP §2.C/§15/§16, IIAC).
Earlier sessions delivered a lot (R0 re-entry, REV-MASTER, PT-FRZ-RR, DS-4, red-first V5, packages A–F of
T-IGX-076-A), but several of them ran in parallel under different plans, so the state is fragmented and the
MEP ladder no longer matches git reality. This plan audits where we are and lays out every remaining step
to `ARCH-FREEZE — CLOSED — CERTIFIED`, cut into categories and tasks that can run as parallel waves.

## 2. Audit summary (2026-11-26)

**Closure definition (R:499 + MEP N1–N13).** Predecessors CLOSED; architecture-scoped FRZ OPEN/BLOCKED = 0
(Path B live slice FRZ-PRD-*, live FRZ-SEC-04, PROD-Q excluded); zero unresolved debt/gate failures/doc-code
drift; SHA ladder complete (G2 → R → FCS → M3 = FREEZE_CERTIFICATION = TEST_EXECUTION + publication rungs);
IIAC IN_FORCE bound to the certified tree; EBH-7 B6, ECAP §2.C (distinct auditor), 7 VBN verdicts, frozen
EDER/manifests at M3; W8 closure (PFP-VERIFY, POST-BASELINE, FRZ-FRZ admission, DS-ADM, roadmap §5, ECAP §16, N13);
Operator signatures OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b.

**Where we are.**

| Area | State |
|---|---|
| FRZ rows | 225 total: 116 PASS(+scoped/compensating), **109 OPEN**; 97 OPEN excluding Path B FRZ-PRD-01..12; 92 close in W7 via 13 PROMOTE families, 5 (FRZ-FRZ-01/02/09/10/13) in W8 |
| Node ledger | 149 rows; W0 bookkeeping rows still REQ though done in fact; SCOPE/RW-PLAN-AUDIT PARTIAL; W3–W8 essentially all open |
| Ladder | G2, R, FCS, M3, IMPLEMENTATION, FREEZE_CERT, TEST_EXEC, EVIDENCE_PUB, FORMAL_CLOSURE: NOT SET; AUDIT_EXECUTION / CERTIFICATION_PUBLICATION rungs missing |
| Product | T-IGX-076-A packages A–F merged; package G (green/dispositioned full gate) open. RW plan: 39 CODE_FIX rows, none implemented-qualified. Gap register FIND-AF2-01..18/20/22/23 OPEN (runtime→applications imports, agents→integrations, PDC residuals tenant/supply/trust/runtime/recovery, dormant contracts, DEBT-04/05). Known-red FIX rows KR-04/07/13–20/23/24/26–28 |
| Gate / CI | Local unit gate @ `bea81c492`: **545 failed / 25 errors / 13560 passed**. ≥140 from package F regression (`intergrax/runtime/nexus/tools/invoker.py:1149-1163`, duplicated `@staticmethod`, lost on `_requires_idempotency_coordination`) — already on origin. GitHub `development`: last 10 runs red (governance-fast ACT-N11, ci-smoke invoker, evol-x-b4 preflight). 13/15 package A–F test files not gate-marked |
| IIAC | Last RB-2 rebind bound to product tree `9d3a042fc` (11-23); 87 product files drift since → ACT-N11 red until a new rebind |
| Operator queue | OPEN: OD-ARCH-FREEZE-01, OD-AF-10, -12, -14, -15, -16b, -17, -23, DS-ADM; OD-AF-16a delegation file unpublished; GitHub ruleset S01–S07, AR-51 not granted |
| Parallel work | EC-V7-A residuals (schedule-store ports, enqueue sites), T-IGX-077-A/B/C (seam ledger, CW-12, trace gate) on origin only, EC campaign F packet still assumes the dead train |

**Contradictions to repair (blocking honest bookkeeping).** (1) RW train already merged into development
(`11787a7e1`) and product keeps landing on development → MEP FCS/G2 definitions unreachable. (2) SCOPE / red-first
status differs across ledger, disposition, decision record and register. (3) RW-PLAN-AUDIT has three statuses.
(4) DAG (92 nodes) lacks MEP late nodes (ECAP-2C, PROMOTE-*, COORD, W8, ECAP-EXEC) and DS-ADM wave differs.
(5) Ladder lacks N1 rungs; stale header. (6) P1–P9 cited but undefined. (7) Stale pins (`ea923cf03`, 11-21 dossiers).
(8) Tickets 053-I, 065-A, 073-E have no owning orchestrator.

## 3. Operator decisions taken in this planning session (to be recorded in wave 0)

- **D-1 Ladder = development-as-train.** New MEP-AF2 Appendix V6 / AD-AF-DEVTRAIN: remaining product work lands
  on `development`; **G2** = the development commit after the last product change; then a hard held-path freeze
  (product paths, `pyproject.toml`, `uv.lock`, `scripts/`, `.github/`, IIAC paths) enforced by a CI guard;
  **R** = RB-2 phase-2 docs commit; **FCS** = redefined as the "product freeze confirmation" docs commit
  (tree ≡ G2); **M3** = EBH-7 pin, product tree ≡ G2. `11787a7e1` recorded as historical train absorption.
- **D-2** EC-V7-A residuals, T-IGX-077-*, EC campaign F and the ownerless PT tickets are absorbed as AF-CLOSE tasks;
  no other session merges product into development until G2.
- **D-3** The orchestrator merges reviewed worktree branches into local `development` (merge commit, `Ref:` trailer);
  the Operator pushes in batches from `.tmp/session/arch-freeze/close/queue/`. Needs an explicit role-registry
  override record (orchestrator `may_commit` = merge-only) — task K0.3.
- **D-4** Max 6 live sub-sessions, max 2 writing (disjoint write sets), one `uv run pytest` at a time
  (`D:/Projekty/_wt/_locks/pytest.lock`).

## 4. Orchestration model

**Sessions.** Each task (or task bundle) runs in its own sub-session started with `start_session`
(model `sonnet`, worktree for writers per `/igx-worktree`: `D:\Projekty\_wt\intergrax\<slug>`, slug ≤ 24 chars).
Harness constraint: sub-sessions can be started only in a turn begun by the Operator's own message — so each wave
starts with an Operator line `GO WAVE <n>`; between waves the orchestrator proposes cards.

**Life-cycle of a sub-session.**
1. Starts in **plan mode**: reads its brief, writes `agent-env/plans/af-close/<task-id>.md` (read scope, write set,
   tests, acceptance, ticket draft, risks), sends `PLAN READY <task-id>` to the orchestrator, then stops.
2. Orchestrator checks the plan (scope vs this plan, write-set disjointness, rule fit; `igx-reviewer` subagent for
   product tasks), resolves questions from plan/ADR/rules, sends `GO <task-id>` or `AMEND <task-id>: …` (≤ 2 rounds).
3. Implementation: ticket `T-IGX-<NN>-<L>` (series **078+** reserved for AF-CLOSE; verify free on origin first),
   plan digest + `Approved:` line (Operator or delegate within standing scope), worktree commits with `Ref:`,
   one pytest, `igx_gov ticket` (+`--profile smoke` for runtime/agents).
4. End line to orchestrator: `DONE: <id> sha=<sha> branch=<b> evidence=<path> scope_ok=yes` or
   `BLOCKED: <type>: <what, options, recommendation>`. Status file `.tmp/session/arch-freeze/close/status/<id>.json`.
5. Independent review session/subagent (≠ implementer, ≠ delegate) → `REVIEW_PASS` → orchestrator merges into local
   development → queue entry for Operator push.

**Independence.** Implementer ≠ reviewer ≠ auditor ≠ signing delegate. G6/IIAC/FRZ verdicts only from dedicated
auditor sessions (A0–A6 matrix, MEP §13); ECAP §2.C auditor ≠ PT-Q02 auditor.

**Scheduling rule.** Planning, research, review and audit sessions are read-only and may fill the 6 slots;
writers are capped at 2 and must have disjoint write sets; any task needing a full gate waits for the pytest lock.
The orchestrator keeps `sessions.md`, the AF-CLOSE task board (`.tmp/session/arch-freeze/close/BOARD.md`) and
refreshes the ARCH-FREEZE dashboard artifact at wave boundaries only (no polling).

## 5. Categories and tasks

Kind: PC product code · TL tooling (scripts/.github) · DOC docs/registers · QR qualification run · IA independent
audit · OS Operator signature/human step. All PC/TL must land **before G2** (N2: `git diff G2 R` docs-only).

### K0 — Stabilise and re-baseline (wave 0)
- **K0.1 Invoker hotfix (PC).** Fix the package F decorator regression in `invoker.py`; add `pytest.mark.gate`
  to the 13 A–F package test files; run the affected package tests + ci-smoke subset. Ticket under 076-A (package G).
- **K0.2 Integration baseline (OS + merge).** Orchestrator merges `origin/development` (T-IGX-077-A/B/C) into local
  development, re-runs collection; Operator pushes. Check T-IGX-077 CW-12 rules against A–F imports.
- **K0.3 Ladder amendment + bookkeeping repair (DOC).** MEP-AF2 Appendix V6 (D-1), decision-register rows for
  D-1..D-4 (incl. role-registry merge-only override for the orchestrator), SHA-ladder missing rungs + header,
  P1–P9 definition or removal, ledger recount (W0 rows, SCOPE/RW-PLAN-AUDIT, RED-CLASSES DECIDED), DAG regen
  adding late MEP nodes, retire `TRAIN_DEV_GAP`/`TRAIN_CHERRY_PICK_STATUS`, fix EC-F packet train reference,
  assign owners to 053-I/065-A/073-E. Operator signs the AD (OP-A).
- **K0.4 Absorption inventory (research).** Turn EC-V7-A residuals, T-IGX-077 remainder, EC-F Group B, KR FIX rows,
  39 RW CODE_FIX rows, FIND-AF2-* and the 545-failure clusters into one de-duplicated work list with write sets,
  mapped to lanes K1-A..F below. Output: `.tmp/session/arch-freeze/close/WORKLIST.md`.

### Gate GA — SCOPE (wave 1)
- **GA.1 (QR)** phase-check 3 rerun on the V5 inventory with RED-CLASSES decision applied.
- **GA.2 (IA)** fresh independent RW-PLAN-AUDIT (new auditor session) on `RW_PLAN.md`/`rw_plan.v1.json` at the
  new read pin.
- **GA.3 (DOC+OS)** SCOPE record; withdraw stale `READY_TO_RECORD` lines. K1 implementation starts only after GA.3.

### K1 — Product remediation (waves 2–3), lanes by write-set ownership
Each lane = one planning session in wave 1 (parallel), then implementation sub-tasks, ≤ 2 lanes writing at once.
- **K1-A Runtime execution / effects / queue / recovery** (`intergrax/runtime/nexus/**`, queueing, recovery):
  076-A package G clusters (creation-reservation owner kw, `NexusLoop._finish_task` metric scope,
  `REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION`, governance identity KR-04), EC-V7-A schedule-store ports and
  enqueue sites, RW rows of 051-D (runtime) / 051-E (recovery), FIND-AF2-11/12.
- **K1-B Boundaries and contracts** (import graph, contracts, typing): FIND-AF2-01 (12 runtime→applications imports),
  FIND-AF2-02 (agents→integrations/tools), KR-17/KR-18 cycles, FIND-AF2-13 dormant contracts, T-IGX-077 seam ledger
  residue, 051-G TYP (OD-AF-11 ratchet + TYP-05 target); feeds FRZ BND/CTR/TYP/OWN/REG.
- **K1-C Tenant / supply chain / trust / gates / deps**: 051-A, 051-B/N, 051-C, 051-F, 051-H, FIND-AF2-09/10,
  architecture part of FRZ-SEC.
- **K1-D Storage / integrations / MCP / plugins**: KR-07 Mongo conditional store, KR-16 pymongo import, KR-23/24 MCP
  STRICT scaffold, KR-27 ollama registration (respect: Ollama fix merges only after MCP P8), FRZ-PLG rows incl.
  FRZ-PLG-08 DP-30 exception, vector `inmemory` beta test updates (package A intent).
- **K1-E EQO-A product nodes** (043-* PT-WA → PT-WB → FC1–FC4, WD, WF E2–E4, D08, E05, T01, G01, G02): run in the
  lane that owns each row's write set (assignment comes from K0.4); PT-WA first (lane 0 rule).
- **K1-F Test-suite hygiene and debt**: KR-13/14/15 order-dependent registry cleanup, KR-19/20 trace_x/LKW,
  KR-26 `verify_b5_publication_tree`, KR-28, DEBT-04/05 (FIND-AF2-15), ENV proof for L3 PostgreSQL rows
  (ENV only with evidence; no skip/xfail; expected-red set may only shrink).

### K3 — Governance tooling (waves 2–3, before G2; needs one-time Operator authorization for scripts/.github)
- **K3.1** T-B7-PFP-ACTIVATE: post-freeze change policy (FRZ-FRZ-10), incl. the held-path CI guard used after G2.
- **K3.2** ECAP executable (DP-54) for §2.C C1–C5 and §15 confirmations.
- **K3.3** Validators/ladder tooling: phase-check, plan-digest, ladder rung checks for D-1 definitions,
  `verify_b5_publication_tree` if not in K1-F.
- **K3.4** IIAC RB-2 rebind tooling readiness for the G2 tree (no rebind before G2).

### Gate G2 — Product freeze cut (wave 4)
- **G2.1 (QR)** full unit gate (`-m "gate and not no_ci"`) green or 100 % dispositioned ENV/OUT; 8 leaf proofs;
  package tests; GitHub CI green on pushed head (governance-fast after rebind is W5).
- **G2.2 (DOC+OS)** record G2 SHA; activate held-path guard; Operator confirms the cut (OP-D).

### K2 — Qualification and audit (waves 5–6)
- **W4/5:** PT-Q02 independent audit at G2 (two distinct auditors) → PT-Q03 RB-2 IIAC rebind, OD-AF-12 activation
  line (Operator/delegate) → **R** → **FCS** confirmation (D-1) → PT-S04 (053-I).
- **W5 docs/audits:** PT-Q04, PT-PB (Operator), PT-D09/D10 (Operator-only files), PT-AUD-DOC, PT-D11, PT-S05/S06,
  PT-AUD-ENFA; 052-A ENT baseline pre-freeze, 052-B manifests, 052-C VBN dossier, 052-D ECAP revision, 052-E ECAP exec.
- **W6 qualification:** PT-B1W, B2W, BA, D13, Q05–Q09, C01, Q12 (052-F/G) → **PT-Q11 = M3** (EBH-7 independent B6;
  OD-AF-14, OD-AF-17 before pin).

### K5 — Certification (wave 7)
T-B7-LOCK-FREEZE-SHA → PT-Q13 (L3-ENT-FREEZE @ FREEZE_SHA) → T-B7-ECAP-2C (auditor A3 ≠ A2) → PT-VBN (7 verdicts)
→ REQUAL-HIST-PASS, TEN-REVAL, CMP-REVAL → 13× T-B7-PROMOTE-* (92 FRZ rows; RPL only after VBN accept) →
COORD-ARCH-FRZ → **ENTRY** (Operator, OD-ARCH-FREEZE-01 admission). Promotion packets prepared by docs sessions,
promotions signed only per register.

### K6 — Closure (wave 8)
T-B7-PFP-VERIFY (CHANGED-SINCE smoke @ FREEZE_SHA) → T-AF2-POST-BASELINE (OD-AF-17 location) →
T-AF2-W8-INDEP-CONFIRM → T-B7-FRZ-FRZ (ECAP §15 admission, FRZ-FRZ-01/02/09/10/13) → DS-ADM (EDER-D-0170/0172/0173)
→ T-B8-ROADMAP (§5 `ARCH-FREEZE — CLOSED — CERTIFIED`, OD-AF-15) → T-B8-ECAP-16 handoff (OD-AF-16b) → N13 →
FORMAL_CLOSURE_PUBLICATION rung.

### K4 — Docs and registers (continuous, OD-AF-20 standing scope)
Per wave: ledger recount, FRZ matrix/checklist evidence prep, closed-world gap register, KR register, RM499 entry map,
EDER freeze prep, dashboard refresh. Docs-only PRs follow OD-AF-20/21a.

## 6. Waves (parallel layout)

| Wave | Runs in parallel (≤ 6 sessions, ≤ 2 writers) | Exit |
|---|---|---|
| 0 | K0.1 (writer), K0.3 (writer, docs), K0.4 (research), planning sessions K1-A, K1-B, K1-C | hotfix merged, AD V6 signed, WORKLIST ready |
| 1 | GA.1, GA.2 (auditor), planning K1-D, K1-E, K1-F, K3 | SCOPE recorded; all lane plans PLAN READY + GO-able |
| 2 | 2 writer lanes (start K1-A + K1-B), reviewers, K3 planning→impl queue, K4 docs | lane batches merged, gate delta not worse |
| 3 | remaining writer lanes in dependency order (K1-C/D/E/F, K3.1–3.4), reviewers | all PC/TL rows done; WORKLIST empty |
| 4 | G2.1 gate (single pytest), K4 recount, auditor prep | G2 recorded, held-path guard live |
| 5 | PT-Q02 (2 auditors), PT-Q03, W5 docs/audits | R, FCS, W5 rows closed |
| 6 | W6 qualification runs (serialised pytest), EBH-7 B6 auditor | M3 set |
| 7 | LOCK, Q13, ECAP-2C, VBN, PROMOTE packets (docs sessions in parallel) | ENTRY signed |
| 8 | W8 chain | roadmap §5 CLOSED — CERTIFIED, ECAP §16 handoff, N13 |

## 7. Operator sittings (human-only steps, batched)

- **OP-A (wave 0):** push integrated development; sign AD-AF-DEVTRAIN (D-1) and D-3 registry override; one-time
  authorization for scripts/.github tickets (K3, K0.1 gate marks); OD-AF-23; publish OD-AF-16a delegation file.
- **OP-B (wave 1):** SCOPE confirmation.
- **OP-C (waves 2–3):** batched pushes; OD-AF-10 residuals.
- **OP-D (wave 4):** G2 cut; ruleset stages as needed (AR-51 stays ungranted unless decided).
- **OP-E (wave 5):** OD-AF-12 RB-2 activation, FCS confirmation, PT-PB, D09/D10.
- **OP-F (wave 6):** OD-AF-14, OD-AF-17, M3.
- **OP-G (wave 7):** ENTRY, promotions per register.
- **OP-H (wave 8):** DS-ADM, OD-AF-15 closure text, OD-AF-16b, OD-ARCH-FREEZE-01, roadmap §5 publication.

## 8. Stop conditions

`ESCALATION:` on unplanned architecture, plan/rules/code contradiction, any product change after G2, a third loop
on one finding, gate regression not explained by the WORKLIST, missing auditor independence, or a step needing
push/PR/merge-to-origin/GitHub settings (human).

## 9. Verification

- Per task: ticket + digest + `Approved:` (`verify_plan_approval.py`), one `uv run pytest` on listed paths,
  `uv run python -m scripts.governance.igx_gov ticket` (+ `--profile smoke`), independent REVIEW_PASS.
- Per wave: ledger recount and FRZ counts (OPEN must only fall), gate delta vs previous wave, held-path diff check.
- G2: full unit gate green/dispositioned; GitHub CI green on the pushed head.
- R/FCS/M3: `git diff G2 <rung> -- <held paths>` empty; IIAC governance-fast green after RB-2.
- Final: R:499 mechanical check — predecessors CLOSED, FRZ architecture-scoped OPEN = 0 (Path B only), ladder
  fully set, all N1–N13 satisfied, Operator signatures recorded; independent W8 confirmation PASS.

## 10. First actions after approval

1. Create `.tmp/session/arch-freeze/close/` (BOARD, status/, queue/) and `agent-env/plans/af-close/`.
2. Ask the Operator for `GO WAVE 0`, then start the six wave-0 sessions (bold title line each) with briefs from §5.
