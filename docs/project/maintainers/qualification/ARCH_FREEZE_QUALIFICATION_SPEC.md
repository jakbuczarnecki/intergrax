# ARCH-FREEZE qualification specification

Status: canonical product specification for the qualification, certification and admission half of ARCH-FREEZE: the SHA ladder, G2 entry, audits, requalification, certification at M3, admission, the evidence per stage and the final conditions N1-N13. The delivery half is [`ARCH_FREEZE_DELIVERY_SPEC.md`](ARCH_FREEZE_DELIVERY_SPEC.md); the entry is [`ARCH_FREEZE_ROADMAP.md`](ARCH_FREEZE_ROADMAP.md). It states outcomes, dependencies, evidence and acceptance, no execution procedure. Nothing here promotes an FRZ row, sets a ladder SHA or claims certification. Section numbers are those of the former single roadmap [`ARCH_FREEZE_ROADMAP.md`](ARCH_FREEZE_ROADMAP.md), so existing references stay valid.

## 3. Ladder (section 3 item 2)

2. **Ladder** `G2 -> R -> FCS -> M3 -> ENTRY -> CLOSED`. `G2` = the `development` commit after the last product change (wave-audited SHA). `R` = RB-2 phase-2 docs commit; `git diff G2 R` is docs only. `FCS` = product-freeze confirmation docs commit; held paths equal `G2`. `M3` = EBH-7 pin = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA; product tree equals `G2`. All are NOT SET at consolidation ([`ARCH_FREEZE_SHA_LADDER.md`](ARCH_FREEZE_SHA_LADDER.md)).

## 5. Tasks (qualification and admission)

### 5.4 G2

Result: the last product change merged; G2 SHA recorded. Entry conditions (RW_PLAN section 15): SCOPE predecessors satisfied (M1, DS-1..4, DS-EXC, PT-V04, PT-B01/B02, REV-MASTER, T-AF2-RW-PLAN, RW-PLAN-AUDIT); the pre-G2 phase check passes 12/12; every W3 ticket landed; every section 17 item merged; CI green except the exact expected-red set (ACT-N11 red until RB-2); S1.6 dispositions recorded; absorbed scope landed or dispositioned.

### 5.5 W4 audit, RB-2, R, FCS

| Task | Result | Dependencies | Acceptance |
|---|---|---|---|
| PT-Q02 | Independent wave + IIAC delta audit of `a73d15ab3..G2` | G2 | verdict exactly PASS; any finding returns to 5.1 and a new G2 |
| PT-Q03 / RB-2 | IIAC-GOV-1 manifest; separate certifier and activation delegate | PT-Q02 PASS; OD-AF-12 (Operator) | IIAC IN_FORCE bound to G2 |
| R | RB-2 phase-2 docs commit | PT-Q03 | `git diff G2 R` docs only |
| FCS | product-freeze confirmation docs commit | R; Operator confirmation | IIAC activation validator reports IN_FORCE (exit 0); governance-fast green; held paths equal G2 |

### 5.5b Enforcement activation (settings; after FCS)

These are repository-setting changes that need no repository change under held paths; Part A of each (5.3) is already merged.

| Task | Result | Dependencies | Acceptance |
|---|---|---|---|
| PT-S04 (Stage 3) | `governance-fast` required on `development` | FCS (PT-Q03), PT-S03, PT-AUD-ENF12 PASS, >= 20 green runs; Operator ruleset decision | required check live; negative trial blocked |
| PT-S05 (T-IGX-053-H Part B) | `ticket-governance` required; optional pull_request rule | PT-S04, PT-E02 | required check live; a docs-only change under `qualification/` without ticket reference is still accepted (negative and positive trial recorded) |
| PT-S06 (T-IGX-053-I Part B) | boundary gates required on `development` | PT-S04, PT-G01 gates green at FCS, DP-10 fixes landed | the five tier-boundary scripts run as required checks; seeded violation blocked; evidence record published |
| PT-AUD-ENFA | independent audit of Stages 3-5 and boundary checks | PT-S03..S06 (PT-S07 only if enabled), PT-AUD-ENF12 | PASS; FRZ-AUD-10 may be called LIVE; N10 |

### 5.6 W5 pre-pin preparation (docs, tests, governance; no product, script or workflow change)

| Task | Result | Dependencies | Acceptance |
|---|---|---|---|
| PT-Q04 (T-IGX-053-A) | Test-only preparation: ROADMAP-REPLAY-X dispositions or re-pin, TENANT-X delta gate and carrier reclassification, DUP-X gate, COMPAT/STATE classification | FCS | gates green at FCS; dispositions recorded per row |
| PT-PB (053-C) | Path-B flags on the 20 architecture rows re-flagged or ratified (gate-meaning change; Operator-reserved) | FCS | every flag recorded per row; no tenant, fail-closed, contract or execution-protection row on Path B |
| PT-D09 (053-D) | Roadmap statements rewritten to match evidence (36 hunks, 27 certification statements; Operator-only file) | FCS, PT-D03, PT-D04 | no statement exceeds evidence; reviewed by PT-AUD-DOC |
| PT-D10 (053-E) | Checklist A/B split incl. SEC-05/06 text (20 hunks; Operator-only file) | FCS, PT-FRZ-RR | A/B split matches matrix Appendix B and OD-AF-18; reviewed by PT-AUD-DOC |
| PT-AUD-DOC (053-F) | Independent review of statement-changing hunks of PT-D09 and PT-D10 (88 hunks) | PT-D09, PT-D10 | verdict recorded; findings fixed before PT-D11 |
| PT-D11 (053-G) | F10 matrix re-render and attestation (generated) | PT-D09, PT-D10, PT-AUD-DOC | rendering reproducible |
| T-B7-PFP-ACTIVATE | Post-freeze governance and architecture-guard matrix rebaselined: contract versioning, deprecation, migration, requalification triggers, escalation | before LOCK | N11 inputs complete |
| T-AF2-MANIFESTS (final, 052-B result) | contract, layer, ownership and composition manifests generated from the G2 tree under `arch_freeze_program/manifests/` | 052-B drift gate (5.3) | drift gate green; N8 |
| T-AF2-ECAP-REVISION (final, 052-D) | ECAP section 16 revised for new contracts and regression classes; FRZ recount | MANIFESTS | recount = 225/26 |
| T-AF2-VBN-DOSSIER (final) | VBN sections 2.1-2.6 + SQLite annex complete at G2 tree | 050-H, 052-C | N5 inputs complete |
| T-AF2-ENT-BASELINE-PREFREEZE | pre-freeze ENT baseline (MEP section I) | PT-S06 Part B, T-AF2-RED-CLASSES, 052-A | baseline recorded |

Decisions: OD-AF-06, OD-AF-16a, OD-AF-18 (see the decision register). Acceptance for the class: `git diff G2 <pre-pin tip>` is empty on product paths and on `scripts/`, `.github/`.

### 5.7 W6 requalification -> M3

| Task | Result | Dependencies | Acceptance |
|---|---|---|---|
| PT-B1W / PT-B2W (052-F) | Campaign B-1/B-2 omega certifying evidence on the frozen tree incl. tracked negative tests (B-1 W00..W19; B-2 W20..W35 incl. A6-006 semantic run and family sweeps) | FCS, PT-B01/B02, PT-T01; PT-B2W also PT-Q04 | run set complete and reproducible at the pinned SHA |
| PT-BA | Independent auditor for Campaign B: PREREG check, full replay of the 11 cheap B-1 runs, sampled replay of heavy runs, red-first check of NT-01..16 | PT-B1W, PT-B2W | verdict recorded; auditor distinct from planner, implementer, executor, signer |
| PT-Q08 / PT-Q09 (052-F) | TOOL-LIFE-X RA-1 independent re-audit at a pinned SHA (+C-4 addendum, F-03/F-04); DIST-SCALE-X independent audit at scoped ceiling (no 14400 s soak) | FCS, DS-4, PT-V02 | verdicts CLOSED per N3 |
| PT-Q05 / PT-Q06 / PT-Q07 (052-G) | ROADMAP-REPLAY-X counters (counter 0) + DUP-X; STATE-X/TRACE-X requalification; TENANT-X + TEN-REVAL, PROD-Q architecture scope, MCP-SERVER-X delta | PT-Q04 (Q05 also PT-PB) | verdicts published |
| PT-Q12 (052-G) | Family verification suites at FCS: FRZ rows, ENT-AUDIT-X Population E (REG/PRD/TEN), L3 families | FCS, PT-Q04 | suites green; verifies T-IGX-041-P (EX-L-12) |
| PT-C01 runs (052-G) | independent re-judging sample of HIST-85 dispositions (A3-004); the ENT-AUDIT engine part landed pre-G2 | FCS, DS-3 | sample verdict recorded |
| Identity probe | docs-only change under `qualification/` passes required checks and the tree identity check at the pre-pin tip | W5 complete | probe recorded |
| PT-D13 -> PT-Q11 (052-H) | Campaign B digest-only manifest, charter and B-1 results; EBH-7 final pin with replay dispatch and independent B6 = **M3** | PT-Q05, PT-Q04, PT-D09, PT-D10, PT-D11, PT-D01, PT-D05, PT-D07, PT-BA; soft: PT-Q06, PT-Q07, PT-B1W | M3 pinned; product tree equals G2 |
| OD-AF-14 | Operator M3 confirmation | PT-Q11 | recorded |

Class acceptance: verdicts published; known-red set at M3 contains only ENV/OUT rows (no FIX row).

### 5.8 W7 freeze certification at M3 -> ENTRY (docs only under `qualification/`)

Dependency chain: T-B7-LOCK-FREEZE-SHA (= M3) -> PT-Q13 (L1-L3, FULL, FREEZE certifying run, clean checkout, FRZ-AUD-10 LIVE check, EDER populated) -> T-B7-ECAP-2C (independent, distinct from PT-Q02) -> PT-VBN (independent, 7 per-artefact verdicts) -> certifier: T-AF2-REQUAL-HIST-PASS (EXE, GOV, TRC, STA, REC, CFG, CTL, HRN, CMP, TEN, EVOL-01..10, FRZ-11, AUD-01..10; OD-AF-08 label normalization), T-B7-TEN-REVAL, T-B7-CMP-REVAL, 13x T-B7-PROMOTE-* (BND, CTR, DEBT, DOC, OBS, OWN, PLG, PRD, REG, REL, RPL, SEC, TYP; RPL after VBN acceptance; DEBT/BND/TYP blockers resolved by 5.1) -> T-B7-COORD-ARCH-FRZ -> ENTRY (Operator L499 check). Acceptance: architecture-scoped OPEN = 0 except the W8 set {FRZ-FRZ-01, -02, -09, -10, -13}.

### 5.9 W8 admission and closure

T-B7-PFP-VERIFY (CHANGED-SINCE M3) -> T-AF2-POST-BASELINE (FREEZE evidence bundle at M3; OD-AF-16b; OD-AF-17 file location) -> T-AF2-W8-INDEP-CONFIRM (independent; row verdicts for the W8 set + ECAP section 15 12-item confirmation) -> T-B7-FRZ-FRZ (section 15 admission dossier) -> DS-ADM / OD-ARCH-FREEZE-01 (Operator; EDER-D-0170/0172/0173) -> T-B8-ROADMAP (closure text, ledger, ladder, validator at the closure SHA) -> T-B8-ECAP-16 (section 16 handoff to SFX / SEF-X / SCENARIO-READINESS-X) -> terminal consistency check (N13). Acceptance: section 10 all true; `executable_identity_violations(M3, HEAD)` empty at every W8 commit.

## 8. Tests and evidence required

| Stage | Required evidence |
|---|---|
| OP-B rows | RED_AT_PREFIX logs `continuation/RED_FIRST_EXECUTION_FRZ-<row>_*.log` + GREEN; pre-G2 phase check passes 12/12 |
| G2 | expected-red set (CI-HEAD-RUN, EXPECTED-RED-PROBE), ledger dispositions |
| PT-Q02 | independent audit report, verdict PASS |
| FCS | IIAC activation record, IIAC activation validator reports IN_FORCE (exit 0) |
| M3 | PT-Q05..Q12 verdicts, EBH-7 final pin + independent B6, tree identity to G2 |
| W7 | PT-Q13 FREEZE run (L1-L3, FULL, clean checkout), ECAP section 2.C PASS (BLOCKER = 0, unclassified = 0, expired debt = 0), VBN 7 verdicts, per-row promotion records, REQUAL-HIST-PASS |
| W8 | PFP-VERIFY, FREEZE evidence bundle, W8-INDEP-CONFIRM, FRZ-FRZ dossier, OD records |

## 9. Acceptance criteria per task class (qualification)

- Audit: independent party, exact SHA, verdict recorded; FAIL returns the affected rows to 5.1.
- Promotion: row PASS only per section 3 item 5; N/A WITH EVIDENCE needs an evidence file.
- Operator decision: recorded verbatim in the decision register.

## 10. Final conditions (ARCH-FREEZE CLOSED iff all true; MEP section N)

- **N1** Ladder records exist: AUDIT_BASELINE_2, G2, R, FCS, M3 (= FREEZE_CERTIFICATION = TEST_EXECUTION), AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION, the RB-2 phases, pre- and post-freeze ENT baselines, FORMAL_CLOSURE_PUBLICATION.
- **N2** Every ladder SHA is an ancestor of `development`; `git diff G2 R` docs only; held paths at FCS and product tree at M3 equal G2; after M3 only the EBH-7 allowlist applies, `executable_identity_violations(M3, HEAD)` empty; baseline JSON only through OD-AF-17 A.
- **N3** Predecessors CLOSED with RM@499 independence: SKILL-X, TOOL-LIFE-X, DIST-SCALE-X (scoped envelope), EBH-7 (independent B6 at M3), ROADMAP-REPLAY-X (counter 0, independent), DUP-X, EVOL-X, ENT-AUDIT-X, MCP-SERVER-X, PDC-X.
- **N4** FRZ architecture-scoped OPEN = 0 and BLOCKED = 0; all TEN rows PASS; only Path B rows OPEN; counters 225/26.
- **N5** VBN sections 2.1-2.7 plus the SQLite annex accepted independently at M3 (7 verdicts).
- **N6** ECAP section 2.C PASS at M3; FREEZE exit 0; BLOCKER = 0, unclassified = 0, expired debt = 0.
- **N7** EDER frozen: PARTIAL = 0, DEFERRED disposed, every N/A evidenced; residual qualification accepted.
- **N8** Manifests frozen and drift-gated.
- **N9** IIAC IN_FORCE bound to G2 (IIAC-GOV-1 PASS); validators exit 0; `_CLOSURE` lint clean.
- **N10** Required checks LIVE (PT-AUD-ENFA PASS); negative trial blocked.
- **N11** Post-freeze policy active and verified (PFP-VERIFY).
- **N12** OD-ARCH-FREEZE-01, OD-AF-15 and OD-AF-16b recorded.
- **N13** Post-publication consistency check at FORMAL_CLOSURE_PUBLICATION (`continuation/w8/W8_N13_TERMINAL_PREP.md`).
