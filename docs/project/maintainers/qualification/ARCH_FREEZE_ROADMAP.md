# ARCH-FREEZE product roadmap (canonical entry)

Status: canonical product specification for ARCH-FREEZE. It states outcomes, scope, dependencies, tests, evidence and acceptance. It states no execution procedure; the shared Execution Environment and the Layer-A mandate govern how work is carried out. The archived plan [`agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md`](../../../../agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md) and MEP-AF2 Appendix V7 are history only; no current task is read from them.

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
10. Invalidating outcomes (MEP section O causes 1-15) invalidate the affected stage result: unresolved BLOCKER in frozen scope; tenant/security residual without allowed disposition; VBN not credible; FRZ inconsistency or counters different from 225/26; wrong exact SHA; independence breach; IIAC not IN_FORCE; ECAP section 2.C not PASS; required CI not green beyond the expected-red set; post-freeze enforcement inactive; missing mandatory decision.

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

Trust, supply, gates, tenant, typing (each ticket's plan carries its exact write set and test list):

| Task | Result | Functional dependencies | Acceptance |
|---|---|---|---|
| T-IGX-043-C closure | FC-3 wiring posture and environment wiring landed | 043-B | RED/GREEN on the wiring tests; independent review |
| T-IGX-043-D, 043-E, 043-I, 044-F, 046-D, 051-I closure | quality_gate tickets verified against scope; residuals (incl. 043-I and the 8 Embedding-config failures) classified FIX/ENV in the known-red register | — | independent review per item; no unclassified red |
| T-IGX-043-N, 043-M closure | runtime/tool wiring and wave diff landed | 043-C -> 043-N; 043-I -> 043-M; 043-C -> 043-M | regression scope green |
| T-IGX-043-F | CONFIG-X semantic production scan extended so silent vendor/backend slug defaults become visible for FRZ-CFG-02/06/08, scoped to the eight FC-3 paths with a recorded finding per hit outside them; LAB exemption is syntactic (`lab_opt_in` argument only). Gate-meaning change, Operator-personal. Tests only, outside the EBH-7 identity allowlist | 043-C (repo-level test green only after its fixes) | the 12 negative tests in `tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py` red at baseline and green after; whole `config_x` directory green; expected-residual list explicit |
| T-IGX-051-C (TRUST) | Untrusted content cannot reach `role=system` (trust classes for model messages); most-restrictive egress default; orphan `tool_call_id` fails closed in STRICT; planner ledger sizing fidelity. Residuals EX-D2-01/02/05/07, EX-L-05, PDC-D2-R004 | 043-C, 043-H | NT-TRUST tests rewritten to assert isolation (injection fixtures, STRICT negatives) red at prefix, green after; regression nodes green |
| T-IGX-051-N (SUPPLY) | Supply-chain controls (provenance and digest admission of plugins/dependencies) | 051-B; Q-AB-02/GM-AB-1 answered before Part B; Q-AB-04/06/07 Operator obligations | RED/GREEN on supply tests; negative test for unadmitted artefact |
| T-IGX-051-F (RW-GATES) | Gate bound to stage plus ticket; one canonical scenario `get_steps(context)` signature; runtime event payload schema reconciled; digest enforcement where advisory; NOT_COMPOSED reachability gates that raise when a gated capability is composed without its contract (`deploy_activate_pipeline.py` no longer pass-through); preserves existing promotion gates, `RuntimeEvent` schema and eval digest contracts. Owns EX-D5-03, EX-L-01/11/13, EX-D3-04, D1-R015, D5-R002, D6-R015; also DEBT-04, REG-09 | 051-N | RED/GREEN per owned finding; composing a gated capability without contract raises; existing PRESENT gates still green |
| T-IGX-051-G | TYP-05 string-dispatch reduction with ratchet baseline (TYP-MEASURE count is the baseline) | Operator baseline and reduction target; 051-F | ratchet tests green; new Any/object fails |
| T-IGX-078-C | TYP-01/03 landed evidence; ratchet-baseline refresh (WL-K1-B-02); RPL-04 | 051-F -> 051-G -> 078-C | ratchet green at refreshed baseline; RPL-04 test green |
| T-IGX-051-A (TENANT) | Tenant isolation | 043-A, 043-B, 043-C, 043-J, 043-N, 051-C, 051-N, 078-C | tenant negative tests red at prefix, green after |
| T-IGX-078-E, 046-G (PT-G02), 065-A | tenant/regression/FRZ-evidence-surface follow-ups | 078-E after 051-F | regression scope green |
| Known-red fixes (KR-15..19, KR-24) | product fixes for known-red rows without owner | — | rows resolved or reclassified ENV/OUT before G2 |
| Absorbed scope (ownerless PT-*, EC-V7-A residuals, T-IGX-077-*) | landed or dispositioned | — | recorded disposition |

W3 order skeleton (RW_PLAN section 17, 18): PT-WA (043-G) -> PT-WB (043-H) -> remaining W3 tasks.

### 5.2 W1/W2 residual nodes

Disposition of every W1/W2 node still UNK/REQ/PARTIAL in the ledger (68 coverage rows): classify LANDED / RESIDUAL / VOID / SUPERSEDED with evidence, then close residuals. Result: every node carries a recorded disposition backed by evidence. Residuals: PT-G01 (046-H, G2-only gate), PT-G02, PT-E04, PT-E05, T-AF2-CLOSED-WORLD, BND-CLOSURE, TYP-MEASURE, PT-WA, 078-A, VALIDATOR-INDEP-REVIEW, docs batches (PT-D01..D08, D12, PT-R01..R03, PT-E00..E03, FRZ-MATRIX, SSOT-RECONCILE-B, RM499-ENTRY), CI-HEAD-RUN and EXPECTED-RED-PROBE re-run at the G2 candidate (defines the expected-red set), diagnostic runs PT-V02..V06 where no recorded run exists, PT-B01/B02 recorded. Enforcement: PT-S01 (trial), PT-S02/S03 (required checks Stage 1/2) change GitHub rulesets and are Operator-only; PT-AUD-ENF1 and PT-AUD-ENF12 are independent audits. Dependencies: PT-D01/05/07/12 -> PROMOTE-DOC; PT-D02, PT-R01..R03 -> PROMOTE-DEBT, N7; PT-S01..S03, ENF1, ENF12 -> AUD-10, N10; PT-E04, PT-D08, PT-E05 -> PT-Q02. Acceptance: no node without disposition; docs residuals before T-B7-LOCK-FREEZE-SHA; EDER before the M3 pin.

### 5.3 Pre-G2 repository deliverables (Part A; frozen from G2)

Everything below changes `scripts/`, `.github/`, `tests/` or a product path, so it merges before G2. Each task has a settings activation (Part B, 5.5b) only where stated; Part B is not a predecessor of G2.

| Task | Result | Dependencies | Acceptance |
|---|---|---|---|
| T-IGX-052-I | Technical preparation of the FRZ-FRZ-10 held-path guard (script + test on `held_path_freeze.v1.json`) | — | negative test: a change under a held path after a recorded G2 is rejected |
| K3 CI held-path guard | CI enforcement of the held-path freeze | 052-I | CI job fails on held-path change after G2; green on docs-only |
| T-IGX-053-H Part A (PT-S05) | `ticket-governance` workflow header and contract test | 052-I (serialized `.github/` edit) | contract test green; Part B in 5.5b |
| T-IGX-053-I Part A (PT-S06) | New `boundary-gates` workflow running the five tier-boundary scripts on every pull request, plus contract test; the known `redis` import violation in `check_integration_vendor_imports.py` fixed or recorded | 046-H, 053-H Part A, 052-I | workflow green on clean tree, seeded violation red; Part B in 5.5b |
| T-IGX-052-B | Manifest drift gate: reads manifests under `arch_freeze_program/manifests/` and fails on drift from the tree; not an ENT manifest check | — | seeded drift fails; clean tree green; manifests final in 5.6 |
| T-IGX-052-E (ECAP-EXEC, DP-54 = YES) | Standalone ECAP executable (`scripts/` + tests) that evaluates ECAP section 2.C and returns exit 0 only for PASS (BLOCKER = 0, unclassified = 0, expired debt = 0); consumes the existing ECAP section 2.C contract and the draft revision, so it does not wait for 5.6 final text | draft ECAP revision (W2); Operator-authorised executable surface | FREEZE-mode run exits 0 on a conforming fixture, non-zero on seeded BLOCKER, unclassified and expired-debt fixtures |
| OD-AF-17 allowlist edit (`verify_ebh7_p03_immutable_evidence.py`) | Baseline JSON placed on the identity allowlist (option A recommended) with independent DP-60 review | Operator answer before G2 | post-pin identity check accepts only the allowlisted baseline file |
| PT-C01 ENT manifest/engine part (`intergrax/platform/enterprise_audit/`) | New mapped ENT-AUDIT checks for the six previously unmapped FRZ families | — | checks run in ENT audit; runs stay in 5.7 |
| T-IGX-046-H (PT-G01) | Non-product gate set: seam ledger and closed-world gate, EBH-3 scan extension, construction gate, profile parity test, direct-serving gate, AST check | — | each gate has a seeded red case and is green at the G2 candidate |

Class acceptance: all merged before G2; CI green except the expected-red set; held-path guard active.

### 5.4 G2

Result: the last product change merged; G2 SHA recorded. Entry conditions (RW_PLAN section 15): SCOPE predecessors satisfied (M1, DS-1..4, DS-EXC, PT-V04, PT-B01/B02, REV-MASTER, T-AF2-RW-PLAN, RW-PLAN-AUDIT); `--pre-g2` exit 0 with 12/12; every W3 ticket landed; every section 17 item merged; CI green except the exact expected-red set (ACT-N11 red until RB-2); S1.6 dispositions recorded; absorbed scope landed or dispositioned.

### 5.5 W4 audit, RB-2, R, FCS

| Task | Result | Dependencies | Acceptance |
|---|---|---|---|
| PT-Q02 | Independent wave + IIAC delta audit of `a73d15ab3..G2` | G2 | verdict exactly PASS; any finding returns to 5.1 and a new G2 |
| PT-Q03 / RB-2 | IIAC-GOV-1 manifest; separate certifier and activation delegate | PT-Q02 PASS; OD-AF-12 (Operator) | IIAC IN_FORCE bound to G2 |
| R | RB-2 phase-2 docs commit | PT-Q03 | `git diff G2 R` docs only |
| FCS | product-freeze confirmation docs commit | R; Operator confirmation | `verify_iiac_policy_activation.py --require-in-force` exit 0; governance-fast green; held paths equal G2 |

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

Operator: OD-AF-06, OD-AF-16a (decided A), OD-AF-18. Acceptance for the class: `git diff G2 <pre-pin tip>` is empty on product paths and on `scripts/`, `.github/`.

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

Mandatory order: T-B7-LOCK-FREEZE-SHA (= M3) -> PT-Q13 (L1-L3, FULL, FREEZE certifying run, clean checkout, FRZ-AUD-10 LIVE check, EDER populated) -> T-B7-ECAP-2C (independent, distinct from PT-Q02) -> PT-VBN (independent, 7 per-artefact verdicts) -> certifier: T-AF2-REQUAL-HIST-PASS (EXE, GOV, TRC, STA, REC, CFG, CTL, HRN, CMP, TEN, EVOL-01..10, FRZ-11, AUD-01..10; OD-AF-08 label normalization), T-B7-TEN-REVAL, T-B7-CMP-REVAL, 13x T-B7-PROMOTE-* (BND, CTR, DEBT, DOC, OBS, OWN, PLG, PRD, REG, REL, RPL, SEC, TYP; RPL after VBN acceptance; DEBT/BND/TYP blockers resolved by 5.1) -> T-B7-COORD-ARCH-FRZ -> ENTRY (Operator L499 check). Acceptance: architecture-scoped OPEN = 0 except the W8 set {FRZ-FRZ-01, -02, -09, -10, -13}.

### 5.9 W8 admission and closure

T-B7-PFP-VERIFY (CHANGED-SINCE M3) -> T-AF2-POST-BASELINE (FREEZE evidence bundle at M3; OD-AF-16b; OD-AF-17 file location) -> T-AF2-W8-INDEP-CONFIRM (independent; row verdicts for the W8 set + ECAP section 15 12-item confirmation) -> T-B7-FRZ-FRZ (section 15 admission dossier) -> DS-ADM / OD-ARCH-FREEZE-01 (Operator; EDER-D-0170/0172/0173) -> T-B8-ROADMAP (closure text, ledger, ladder, validator at the closure SHA) -> T-B8-ECAP-16 (section 16 handoff to SFX / SEF-X / SCENARIO-READINESS-X) -> terminal consistency check (N13). Acceptance: section 10 all true; `executable_identity_violations(M3, HEAD)` empty at every W8 commit.

## 6. Real dependencies (summary)

Product: tier boundaries and landing orders in 5.1 (043-B->043-C->043-N/043-F/051-C; 043-I->043-M; 051-N->051-F->051-G->078-C; 051-A after its listed predecessors; 078-D after 051-A). Gate: every repository deliverable of 5.3 (Part A) merges before G2; the settings activations of 5.5b (Part B) happen after FCS and are not predecessors of G2. Qualification: G2 -> PT-Q02 PASS -> PT-Q03 -> R -> FCS -> {5.5b activations, W5} -> W6 -> M3 -> W7 chain (5.8) -> ENTRY -> W8 -> CLOSED. Security: PT-S01..S03 ruleset changes are human-only and precede G2 (they have no repository predecessor after it); PT-S04 needs PT-Q03 and PT-AUD-ENF12 PASS; PT-S05/S06 settings need PT-S04; PT-AUD-ENFA needs PT-S03..S06. Qualification identity: M3 equals the product tree of G2; every certifying run is bound to the M3 SHA. Critical path: W3 PT-WA -> W3 -> G2 -> PT-Q02 -> PT-Q03 -> R -> FCS -> PT-S04 -> PT-S05/S06 settings -> PT-AUD-ENFA -> W6 -> PT-Q11 (M3) -> PT-Q13 -> T-B7-ECAP-2C -> COORD -> ENTRY -> W8 -> CLOSED. The dependency graph is acyclic and every node reaches CLOSED; only the dependencies above are binding.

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

- Product task: RED/GREEN + regression scope + negative test + independent review against scope + known-red register updated.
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

OD-AF-12 (RB-2 line), FCS confirmation, OD-AF-14 (M3), ENTRY (L499 check), OD-AF-15 (closure text), OD-AF-16b, OD-ARCH-FREEZE-01 / DS-ADM, OD-AF-10, OD-AF-11, OD-AF-17 (before G2), OD-AF-18 (SEC-05/06 exclusion; recorded A), DP-54 (decided YES), 051-G baseline and reduction target, 051-N questions Q-AB-02/04/06/07, WP12 open questions Q15 per row, GitHub ruleset changes PT-S01..S03 (human-only). This roadmap grants no authority and does not extend any; authorization comes from the Layer-A mandate and the decision register.
