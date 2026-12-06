# ARCH-FREEZE product roadmap (canonical entry)

Status: canonical product specification for ARCH-FREEZE. It states outcomes, scope, dependencies, tests, evidence and acceptance. It states no execution procedure: how work is packaged, parallelised, authorised or published belongs to the shared Execution Environment and the Layer-A mandate. Procedural history stays in the archived plan [`agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md`](../../../../agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md) and in MEP-AF2 Appendix V7 (superseded text, kept as history, not followed).

Consolidated 2026-12-06. No requirement was added, removed or weakened. Nothing here promotes an FRZ row, sets a ladder SHA or claims certification.

## 1. Final goal

**ARCH-FREEZE CLOSED**: the architecture-scoped freeze of the Intergrax platform is certified at one exact product SHA (`M3`), independently qualified, admitted by the Operator, and every condition N1-N13 (section 10) is true. CLOSED is not production admission of real vendor or provider integrations; those keep their own admission (C10/C15 operator freeze, `/intergrax-env-vendor-qualification`, `docs/project/architecture/satellites/PLATFORM_PLUGINS_provider_qualification.md`).

## 2. Scope and exclusions

In scope:
- **225 FRZ requirements in 26 families**, per [`ARCH_FREEZE_REQUIREMENT_TRACE.md`](ARCH_FREEZE_REQUIREMENT_TRACE.md) (each requirement to its task) and [`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`](ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md) (17-field planning record, Appendix C plans for the 35 BLOCKS/CODE_FIX rows, Appendix B A/B split). The checklist [`PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`](PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md) is the deciding authority for row status.
- The product remainder (W3 tickets), the pre-G2 gate and script work, the W4-W8 qualification, certification and admission chain, and the predecessor closures of N3.

Excluded (documented):
- Path B live-qualification parts: PRD-01, PRD-02, PRD-03 (live profile), PRD-08 (live environment), SEC-04 (live identity provider). They stay OPEN under PROD-Q with a no-production-authorisation note (matrix Appendix B; DP-34/35, OD-AF-18). Path B never holds a tenant, fail-closed, contract or execution-protection obligation.
- SEC-05 and SEC-06 are not Path B. Their `NOT_CLAIMED` part (physical egress and live isolation strength of E2B/Modal/Daytona; live provider qualification) is a frozen-scope exclusion recorded under OD-AF-18, N/A WITH EVIDENCE for that part only. The admission and isolation gates remain PASS obligations at M3.
- PLG-02: N/A WITH EVIDENCE under SCOPE-03.
- VOID nodes: PT-Q10, PT-WE, T-AF2-MAIN-SYNC / T-IGX-050-K (FIND-AF2-19 false); PT-S07 (auto-merge) is optional and void unless enabled by Operator decision.
- Real production integrations, new vendors, Docker migration, production configuration.

## 3. Architectural invariants

1. Tier boundaries: `intergrax/` does not import `agents/` or `applications/`; `agents/` does not import `applications/` (FRZ-BND; reverse dependencies = 0).
2. **Ladder** `G2 -> R -> FCS -> M3 -> ENTRY -> CLOSED`. `G2` = the `development` commit after the last product change (wave-audited SHA). `R` = RB-2 phase-2 docs commit; `git diff G2 R` is docs only. `FCS` = product-freeze confirmation docs commit; held paths equal `G2`. `M3` = EBH-7 pin = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA; product tree equals `G2`. All are NOT SET at consolidation ([`ARCH_FREEZE_SHA_LADDER.md`](ARCH_FREEZE_SHA_LADDER.md)).
3. **Held-path freeze from G2**: no change under `intergrax/`, `agents/`, `applications/`, `pyproject.toml`, `uv.lock`, `scripts/`, `.github/` and the IIAC paths (MEP Appendix V6.3; [`held_path_freeze.v1.json`](arch_freeze_program/held_path_freeze.v1.json)). Every `scripts/` or `.github/` deliverable therefore lands before G2. A product change after G2 returns the programme to W3/W4 (new RB); a test or gate change after M3 returns it to W6/W7.
4. Evidence SHAs are ancestors of `development`; history is preserved (Q1).
5. FRZ rows reach PASS only at `M3`, with code or contract evidence, gate or test evidence executed at M3 (including a negative test for prohibitions), and an independent audit row. PARTIAL, SCOPED and COMPENSATING are never final statuses.
6. Independence of verification, audit and certification (Q2): each independent result below is produced by a party distinct from the implementer; the four independent audit results (PT-Q02, T-B7-ECAP-2C, PT-VBN, T-AF2-W8-INDEP-CONFIRM) are distinct from each other, and the certifier and activation delegate are distinct.
7. Red-first (Q3): every changed obligation has RED evidence before GREEN; a non-reproducible RED is an Operator case, never RED_AT_PREFIX.
8. Certifying runs are reproducible at the pinned SHA (Q4); one consolidated verification at one SHA (Q6).
9. After `M3` only the EBH-7 post-pin allowlist applies; `executable_identity_violations(M3, HEAD)` is empty at every later commit.
10. Invalidating outcomes (MEP section O causes 1-15, restated in Appendix V7.3) invalidate the affected stage result: unresolved BLOCKER in frozen scope; tenant/security residual without allowed disposition; VBN not credible; FRZ inconsistency or counters different from 225/26; wrong exact SHA; independence breach; IIAC not IN_FORCE; ECAP section 2.C not PASS; required CI not green beyond the expected-red set; post-freeze enforcement inactive; missing mandatory decision.

## 4. Registers (single sources, not duplicated here)

| Need | Source |
|---|---|
| Requirement -> task, per FRZ row | [`ARCH_FREEZE_REQUIREMENT_TRACE.md`](ARCH_FREEZE_REQUIREMENT_TRACE.md) |
| Row status (authority) | checklist; matrix is a snapshot, reconciled at 21 rows by T-IGX-050-D |
| Node status (V5 + updates) and node coverage | [`arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`](arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md), [`agent-env/plans/ARCH_FREEZE_COVERAGE_MATRIX.md`](../../../../agent-env/plans/ARCH_FREEZE_COVERAGE_MATRIX.md) (218 node IDs, 0 unmapped) |
| W3 tickets, lifecycle, serialization data | [`arch_freeze_program/RW_PLAN.md`](arch_freeze_program/RW_PLAN.md), `rw_plan.v1.json`, `governance/tickets/T-IGX-*.md` and their plans |
| Ladder | [`ARCH_FREEZE_SHA_LADDER.md`](ARCH_FREEZE_SHA_LADDER.md) |
| Known-red set | [`arch_freeze_program/KNOWN_RED_REGISTER.md`](arch_freeze_program/KNOWN_RED_REGISTER.md) (`known_red_register.v1.json`; FIX rows block M3) |
| Decisions | [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md), [`arch_freeze_program/WP12_OPEN_QUESTIONS.md`](arch_freeze_program/WP12_OPEN_QUESTIONS.md), `OPERATOR_DECISIONS_2026-12-04.md` |
| Full DAG and per-node detail | [`arch_freeze_program/WP12_DAG.md`](arch_freeze_program/WP12_DAG.md), MEP-AF2 sections C-J, N, Appendix Z |
| Evidence / gaps / dossiers | `ARCH_FREEZE_*` files in this folder, `coordination/arch-freeze/*` reports |
| Machine checks | `scripts/governance/verify_rw_plan_phase_check3.py` (`--pre-g2`), `verify_arch_freeze_plan_traceability.py`, `verify_iiac_policy_activation.py` |

State snapshot at 2026-12-04 (`development` @ `3334f1706`; refresh from the registers before relying on it): ladder rungs G2/R/FCS/M3/ENTRY NOT SET; OP-B rows 6 RED_AT_PREFIX (BND-05, DEBT-02, EXE-02, SEC-06, TYP-01, TYP-03) and 6 EVIDENCE_MISSING (BND-06, DEBT-03, DEBT-04, PLG-05, TEN-02, TYP-05); `--pre-g2` exit 1; checklist 109 OPEN, 116 PASS-labelled (108 PASS, 8 off-vocabulary) at consolidation; known-red 28 rows (FIX 20, ENV 8). Landed: 043-A/B/G/H, 051-B/D/E/H. Detail per ticket is in the archived plan section 1.

## 5. Tasks

Each task: goal -> result -> functional dependencies -> acceptance. Requirement coverage is in the trace file. Test contract for every product task: RED test fails for the real reason at the prefix, GREEN after the change, plus the ticket's regression scope and a negative test where the criterion is a prohibition. Where a task says "ticket", the ticket and its plan under `governance/tickets/` carry the exact write set and test list.

### 5.1 Product remainder before G2 (W3)

OP-B evidence (12 rows must settle to RED_AT_PREFIX with complete red-first evidence; `--pre-g2` exit 0, 12/12):

| Task | Goal / result | Rows | Functional dependencies | Acceptance |
|---|---|---|---|---|
| T-IGX-043-A (amendment) | `installed_digest_resolver` wired into `PluginProvenanceAdmission` through the real product composition; also fixes 6 STRICT-with-discovery tests | PLG-05 | 051-B (landed) | RED fails for the real reason; GREEN on composition path |
| T-IGX-051-H (amendment) | Compatibility-seam inventory gate (script + test) with seeded red case | DEBT-03 | landed Part OP-B | seeded red case fails; gate green on clean tree |
| T-IGX-043-J | Harness/runtime boundary completion, part 2 | BND-06 | 043-N | OP-B evidence complete |
| T-IGX-051-G (amendment) | TYP-05 string-dispatch reduction with ratchet baseline; TYP-MEASURE count is the baseline | TYP-05 | Operator baseline (Any/object) and reduction target; lands before 078-C | ratchet tests green; new Any/object fails |
| T-IGX-051-F | Debt and registry rows | DEBT-04, REG-09 | 051-N | OP-B evidence complete |
| T-IGX-078-D | Tenant propagation events | TEN-02, TEN-07 | 051-A landed | evidence on candidate branch re-verified and integrated |

Trust, supply, gates, tenant, typing:

| Task | Goal / result | Functional dependencies | Acceptance |
|---|---|---|---|
| T-IGX-043-C closure | FC-3 wiring posture and environment wiring landed | 043-B | ticket acceptance + independent review |
| T-IGX-043-D, 043-E, 043-I, 044-F, 046-D, 051-I closure | quality_gate tickets verified against scope; residuals (incl. 043-I and the 8 Embedding-config failures) classified FIX/ENV in the known-red register | — | independent review per ticket; no unclassified red |
| T-IGX-043-N, 043-M closure | runtime/tool wiring and wave diff landed | 043-C -> 043-N; 043-I -> 043-M; 043-C -> 043-M | ticket acceptance |
| T-IGX-043-F | Draft lifecycle implemented | 043-C | ticket acceptance |
| T-IGX-051-C (TRUST) | Trust boundary | 043-C, 043-H | ticket acceptance |
| T-IGX-051-N (SUPPLY) | Supply chain; Q-AB-02/GM-AB-1 answered before Part B; Q-AB-04/06/07 are Operator obligations | 051-B | ticket acceptance |
| T-IGX-078-C | TYP-01/03 landed evidence; ratchet-baseline refresh (WL-K1-B-02); RPL-04 | 051-F -> 051-G -> 078-C | ticket acceptance |
| T-IGX-051-A (TENANT) | Tenant isolation | 043-A, 043-B, 043-C, 043-J, 043-N, 051-C, 051-N, 078-C | ticket acceptance |
| T-IGX-078-E, 046-G (PT-G02), 065-A | tenant/regression/FRZ-evidence-surface follow-ups | 078-E after 051-F | ticket acceptance |
| KR-FIX tickets (KR-15..19, KR-24) | product fixes for known-red rows without owner | — | known-red rows resolved or reclassified ENV/OUT before G2 |
| T-IGX-053-I-linked and ownerless PT-*, EC-V7-A residuals, T-IGX-077-* | absorbed scope landed or dispositioned | — | recorded disposition |

W3 order skeleton (RW_PLAN section 17, 18): PT-WA (043-G) -> PT-WB (043-H) -> remaining W3 tickets.

### 5.2 W1/W2 residual nodes

Disposition of every W1/W2 node still UNK/REQ/PARTIAL in the ledger (68 coverage rows): classify LANDED / RESIDUAL / VOID / SUPERSEDED with evidence, then close residuals. Result: ledger dispositions recorded, stale ticket lifecycle fields corrected (042-A..D, 044-A/B/C/E, 046-A/B/C/E, 047-A, 050-D/F/L). Residuals: PT-G01 (046-H, G2-only gate), PT-G02, PT-E04, PT-E05, T-AF2-CLOSED-WORLD, BND-CLOSURE, TYP-MEASURE, PT-WA, 078-A, VALIDATOR-INDEP-REVIEW, docs batches (PT-D01..D08, D12, PT-R01..R03, PT-E00..E03, FRZ-MATRIX, SSOT-RECONCILE-B, RM499-ENTRY), CI-HEAD-RUN and EXPECTED-RED-PROBE re-run at the G2 candidate (defines the expected-red set), diagnostic runs PT-V02..V06 where no recorded run exists, PT-B01/B02 recorded. Enforcement: PT-S01 (trial), PT-S02/S03 (required checks Stage 1/2) change GitHub rulesets and are Operator-only; PT-AUD-ENF1 and PT-AUD-ENF12 are independent audits. Dependencies: PT-D01/05/07/12 -> PROMOTE-DOC; PT-D02, PT-R01..R03 -> PROMOTE-DEBT, N7; PT-S01..S03, ENF1, ENF12 -> AUD-10, N10; PT-E04, PT-D08, PT-E05 -> PT-Q02. Acceptance: no node without disposition; docs residuals before T-B7-LOCK-FREEZE-SHA; EDER before the M3 pin.

### 5.3 Pre-G2 script, CI and gate deliverables (frozen from G2)

| Task | Result | Dependencies |
|---|---|---|
| T-IGX-052-I | FRZ-FRZ-10 held-path guard technical prep | — |
| T-IGX-053-H (PT-S05) | + a ticket-less docs-only PR trial (MEP:482) | 052-I |
| T-IGX-053-I (PT-S06) | gate | 053-H |
| T-IGX-052-B | manifest drift gate | — |
| K3 CI held-path guard | CI enforcement of the held-path freeze | 052-I |
| T-IGX-052-E (ECAP-EXEC, DP-54 = YES) | scripts/.github part | — |
| OD-AF-17 allowlist edit (`verify_ebh7_p03_immutable_evidence.py`) + independent DP-60 review | baseline JSON on identity allowlist (option A recommended) | Operator answer before G2 |
| PT-C01 ENT manifest/engine part (`intergrax/platform/enterprise_audit/`) | product part; 052-G keeps only the runs | — |
| T-IGX-046-H (PT-G01) | G2-only gate | plan approval |
| PT-S04 (Stage 3) | after >= 20 green runs; needs ENF12 PASS and Operator ruleset decision | FCS |

Acceptance: all merged before G2; CI green except the expected-red set; Appendix V6.3 guard active.

### 5.4 G2

Result: the last product change merged; G2 SHA recorded. Entry conditions (RW_PLAN section 15): SCOPE predecessors satisfied (M1, DS-1..4, DS-EXC, PT-V04, PT-B01/B02, REV-MASTER, T-AF2-RW-PLAN, RW-PLAN-AUDIT); `--pre-g2` exit 0 with 12/12; every W3 ticket landed; every section 17 item merged; CI green except the exact expected-red set (ACT-N11 red until RB-2); S1.6 dispositions recorded; absorbed scope landed or dispositioned.

### 5.5 W4 audit, RB-2, R, FCS

| Task | Result | Dependencies | Acceptance |
|---|---|---|---|
| PT-Q02 | Independent wave + IIAC delta audit `a73d15ab3..G2` | G2 | verdict exactly PASS; any finding returns to 5.1 with new G2 |
| PT-Q03 / RB-2 | IIAC-GOV-1 manifest; certifier and activation delegate | PT-Q02 PASS; OD-AF-12 (Operator) | IIAC IN_FORCE bound to G2 |
| R | RB-2 phase-2 docs commit | PT-Q03 | `git diff G2 R` docs only |
| FCS | product-freeze confirmation docs commit | R; Operator confirmation | `verify_iiac_policy_activation.py --require-in-force` exit 0; governance-fast green; held paths equal G2 |

### 5.6 W5 pre-pin preparation (docs, tests, governance; no product path changes)

PT-Q04 (053-A), PT-PB (053-C, Path-B flags per row), PT-D09 roadmap (053-D), PT-D10 checklist A/B (053-E; also rewrites SEC-06 text), PT-AUD-DOC (053-F), PT-D11 (053-G), PT-AUD-ENFA (053-J, N10), T-B7-PFP-ACTIVATE (before LOCK), T-AF2-MANIFESTS final (052-B, drift-gated), T-AF2-ECAP-REVISION final (052-D, FRZ recount), T-AF2-VBN-DOSSIER final, T-AF2-ENT-BASELINE-PREFREEZE (after PT-S06). Operator: OD-AF-06, OD-AF-16a (decided A), OD-AF-18. Acceptance: all merged and reviewed before the pin; `git diff G2 <tip>` empty on product paths.

### 5.7 W6 requalification -> M3

| Task | Content |
|---|---|
| 052-F | PT-B1W, PT-B2W, PT-BA (Campaign B omega), PT-Q08 TOOL-LIFE-X (RA-1), PT-Q09 DIST-SCALE-X (scoped envelope) |
| 052-G | PT-C01 runs, PT-Q05 ROADMAP-REPLAY-X (counter 0), PT-Q06 STATE-X/TRACE-X, PT-Q07 TENANT-X/TEN-REVAL, PT-Q12 family suites |
| identity probe on pre-pin tip | MEP:480 |
| 052-H | PT-D13 -> PT-Q11 EBH-7 final pin + independent B6 = **M3**; verifies T-IGX-041-P (EX-L-12) with PT-Q11/Q12 |
| OD-AF-14 | Operator M3 confirmation |

Acceptance: verdicts published; known-red set at M3 contains only ENV/OUT rows (no FIX row).

### 5.8 W7 freeze certification at M3 -> ENTRY (docs only under `qualification/`)

Mandatory order: T-B7-LOCK-FREEZE-SHA (= M3) -> PT-Q13 (L1-L3, FULL, FREEZE certifying run, clean checkout, FRZ-AUD-10 LIVE check, EDER populated) -> T-B7-ECAP-2C (independent, distinct from PT-Q02) -> PT-VBN (independent, 7 per-artefact verdicts) -> certifier: T-AF2-REQUAL-HIST-PASS (EXE, GOV, TRC, STA, REC, CFG, CTL, HRN, CMP, TEN, EVOL-01..10, FRZ-11, AUD-01..10; OD-AF-08 label normalization), T-B7-TEN-REVAL, T-B7-CMP-REVAL, 13x T-B7-PROMOTE-* (BND, CTR, DEBT, DOC, OBS, OWN, PLG, PRD, REG, REL, RPL, SEC, TYP; RPL after VBN acceptance; DEBT/BND/TYP blockers resolved by 5.1) -> T-B7-COORD-ARCH-FRZ -> ENTRY (Operator L499 check). Acceptance: architecture-scoped OPEN = 0 except the W8 set {FRZ-FRZ-01, -02, -09, -10, -13}.

### 5.9 W8 admission and closure

T-B7-PFP-VERIFY (CHANGED-SINCE M3) -> T-AF2-POST-BASELINE (FREEZE evidence bundle at M3; OD-AF-16b; OD-AF-17 file location) -> T-AF2-W8-INDEP-CONFIRM (independent; row verdicts for the W8 set + ECAP section 15 12-item confirmation) -> T-B7-FRZ-FRZ (section 15 admission dossier) -> DS-ADM / OD-ARCH-FREEZE-01 (Operator; EDER-D-0170/0172/0173) -> T-B8-ROADMAP (closure text, ledger, ladder, validator at the closure SHA) -> T-B8-ECAP-16 (section 16 handoff to SFX / SEF-X / SCENARIO-READINESS-X) -> terminal consistency check (N13). Acceptance: section 10 all true; `executable_identity_violations(M3, HEAD)` empty at every W8 commit.

## 6. Real dependencies (summary)

Product: tier boundaries and landing orders in 5.1 (043-B->043-C->043-N/043-F; 043-I->043-M; 051-N->051-F->051-G->078-C; 051-A after its listed predecessors; 078-D after 051-A). Gate: all script/CI deliverables (5.3) before G2. Qualification: G2 -> PT-Q02 PASS -> PT-Q03 -> R -> FCS -> W5 -> W6 -> M3 -> W7 chain (5.8) -> ENTRY -> W8 -> CLOSED. Security: PT-S01..S03 ruleset changes are human-only; PT-S04 after ENF12 PASS. Qualification identity: M3 equals the product tree of G2; every certifying run is bound to the M3 SHA. Critical path: W3 PT-WA -> W3 train -> PT-Q02 -> PT-Q03 -> FCS -> W5 PT-D09/D10/AUD-DOC -> PT-Q11 (M3) -> PT-Q13 -> T-B7-ECAP-2C -> COORD -> ENTRY -> W8 -> CLOSED.

Only the dependencies above are binding; packaging of the tasks is derived from sections 5-6.

## 7. Technical and quality requirements

- Red-first and phase-check 3 evidence per OP-B row (MEP V5.2); prefix recovery path without waiver by default (V5.3); Campaign B alpha baseline (V5.4).
- Functional, integration and regression tests per ticket plan; EX-L family suites at PT-Q12; REG family requirements: known-red classes, determinism, clean checkout, gates in CI, false-green guard.
- Quality kept verbatim: Q1-Q6 (section 3).

## 8. Tests and evidence required

| Stage | Required evidence |
|---|---|
| OP-B rows | RED_AT_PREFIX logs `continuation/RED_FIRST_EXECUTION_FRZ-<row>_*.log` + GREEN; `--pre-g2` exit 0 |
| G2 | expected-red set (CI-HEAD-RUN, EXPECTED-RED-PROBE), ledger dispositions |
| PT-Q02 | independent audit report, verdict PASS |
| FCS | IIAC activation record, `--require-in-force` exit 0 |
| M3 | PT-Q05..Q12 verdicts, EBH-7 final pin + independent B6, tree identity to G2 |
| W7 | PT-Q13 FREEZE run (L1-L3, FULL, clean checkout), ECAP section 2.C PASS (BLOCKER = 0, unclassified = 0, expired debt = 0), VBN 7 verdicts, per-row promotion records, REQUAL-HIST-PASS |
| W8 | PFP-VERIFY, FREEZE evidence bundle, W8-INDEP-CONFIRM, FRZ-FRZ dossier, OD records |

## 9. Acceptance criteria per task class

- Product ticket: ticket acceptance + RED/GREEN + regression scope + negative test + independent review against scope + known-red register updated.
- Gate/script ticket: merged before G2, green in CI, negative trial blocked.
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

## 11. Decisions reserved to the Operator (product/qualification, unchanged)

OD-AF-12 (RB-2 line), FCS confirmation, OD-AF-14 (M3), ENTRY (L499 check), OD-AF-15 (closure text), OD-AF-16b, OD-ARCH-FREEZE-01 / DS-ADM, OD-AF-10, OD-AF-11, OD-AF-17 (before G2), OD-AF-18 (SEC-05/06 exclusion; recorded A), DP-54 (decided YES), 051-G baseline and reduction target, 051-N questions Q-AB-02/04/06/07, WP12 open questions Q15 per row, GitHub ruleset changes PT-S01..S03 (human-only), START of the independent audits. This roadmap grants no authority and does not extend any; authorization comes from the Layer-A mandate and the decision register.
