# ARCH-FREEZE delivery specification

Status: canonical product specification for the delivery half of ARCH-FREEZE: goal, scope, invariants, the product, gate and script work that lands before G2, residual nodes and dependencies. The qualification, certification and admission half is [`ARCH_FREEZE_QUALIFICATION_SPEC.md`](ARCH_FREEZE_QUALIFICATION_SPEC.md); the entry is [`ARCH_FREEZE_ROADMAP.md`](ARCH_FREEZE_ROADMAP.md). It states outcomes, scope, dependencies, tests and acceptance, no execution procedure. Section numbers are those of the former single roadmap [`ARCH_FREEZE_ROADMAP.md`](ARCH_FREEZE_ROADMAP.md), so existing references stay valid.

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
2. **Ladder** `G2 -> R -> FCS -> M3 -> ENTRY -> CLOSED`: defined in section 3 item 2 of the [qualification specification](ARCH_FREEZE_QUALIFICATION_SPEC.md). Product delivery ends at G2 (section 5.4 there).
3. **Held-path freeze from G2**: no change under `intergrax/`, `agents/`, `applications/`, `pyproject.toml`, `uv.lock`, `scripts/`, `.github/` and the IIAC paths (MEP Appendix V6.3; [`held_path_freeze.v1.json`](arch_freeze_program/held_path_freeze.v1.json)). Every `scripts/` or `.github/` deliverable therefore lands before G2. A product change after G2 returns the programme to W3/W4 (new RB); a test or gate change after M3 returns it to W6/W7.
4. Evidence SHAs are ancestors of `development`; history is preserved (Q1).
5. FRZ rows reach PASS only at `M3`, with code or contract evidence, gate or test evidence executed at M3 (including a negative test for prohibitions), and an independent audit row. PARTIAL, SCOPED and COMPENSATING are never final statuses.
6. Independence of verification, audit and certification (Q2): each independent result below is produced by a party distinct from the implementer; the four independent audit results (PT-Q02, T-B7-ECAP-2C, PT-VBN, T-AF2-W8-INDEP-CONFIRM) are distinct from each other, and the certifier and activation delegate are distinct.
7. Red-first (Q3): every changed obligation has RED evidence before GREEN; a non-reproducible RED is an Operator case, never RED_AT_PREFIX.
8. Certifying runs are reproducible at the pinned SHA (Q4); one consolidated verification at one SHA (Q6).
9. After `M3` only the EBH-7 post-pin allowlist applies; `executable_identity_violations(M3, HEAD)` is empty at every later commit.
10. Invalidating outcomes (MEP section O causes 1-15) invalidate the affected stage result: unresolved BLOCKER in frozen scope; tenant/security residual without allowed disposition; VBN not credible; FRZ inconsistency or counters different from 225/26; wrong exact SHA; independence breach; IIAC not IN_FORCE; ECAP section 2.C not PASS; required CI not green beyond the expected-red set; post-freeze enforcement inactive; missing mandatory decision.

## 5. Tasks (delivery)

Each task: goal -> result -> functional dependencies -> acceptance. Requirement coverage is in the trace file. Test contract for every product task: RED test fails for the real reason at the prefix, GREEN after the change, plus the task's regression scope and a negative test where the criterion is a prohibition.

### 5.1 Product remainder before G2 (W3)

OP-B evidence (12 rows must settle to RED_AT_PREFIX with complete red-first evidence; the pre-G2 phase check passes 12/12):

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

Dependencies of the W3 start: PT-WA (043-G) before PT-WB (043-H) before the remaining W3 tasks (RW_PLAN sections 17, 18).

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
| T-IGX-052-E (ECAP-EXEC, DP-54) | Standalone ECAP executable (`scripts/` + tests) that evaluates ECAP section 2.C and returns exit 0 only for PASS (BLOCKER = 0, unclassified = 0, expired debt = 0); consumes the existing ECAP section 2.C contract and the draft revision, so it does not wait for 5.6 final text | draft ECAP revision (W2); Operator-authorised executable surface | FREEZE-mode run exits 0 on a conforming fixture, non-zero on seeded BLOCKER, unclassified and expired-debt fixtures |
| OD-AF-17 allowlist edit (`verify_ebh7_p03_immutable_evidence.py`) | Baseline JSON placed on the identity allowlist (option A recommended) with independent DP-60 review | Operator answer before G2 | post-pin identity check accepts only the allowlisted baseline file |
| PT-C01 ENT manifest/engine part (`intergrax/platform/enterprise_audit/`) | New mapped ENT-AUDIT checks for the six previously unmapped FRZ families | — | checks run in ENT audit; runs stay in 5.7 |
| T-IGX-046-H (PT-G01) | Non-product gate set: seam ledger and closed-world gate, EBH-3 scan extension, construction gate, profile parity test, direct-serving gate, AST check | — | each gate has a seeded red case and is green at the G2 candidate |

Class acceptance: all merged before G2; CI green except the expected-red set; held-path guard active.

## 6. Real dependencies (summary)

Product: tier boundaries and landing orders in 5.1 (043-B->043-C->043-N/043-F/051-C; 043-I->043-M; 051-N->051-F->051-G->078-C; 051-A after its listed predecessors; 078-D after 051-A). Gate: every repository deliverable of 5.3 (Part A) merges before G2; the settings activations of 5.5b (Part B) happen after FCS and are not predecessors of G2. Qualification: G2 -> PT-Q02 PASS -> PT-Q03 -> R -> FCS -> {5.5b activations, W5} -> W6 -> M3 -> W7 chain (5.8) -> ENTRY -> W8 -> CLOSED. Security: PT-S01..S03 ruleset changes are human-only and precede G2 (they have no repository predecessor after it); PT-S04 needs PT-Q03 and PT-AUD-ENF12 PASS; PT-S05/S06 settings need PT-S04; PT-AUD-ENFA needs PT-S03..S06. Qualification identity: M3 equals the product tree of G2; every certifying run is bound to the M3 SHA. Critical path: W3 PT-WA -> W3 -> G2 -> PT-Q02 -> PT-Q03 -> R -> FCS -> PT-S04 -> PT-S05/S06 settings -> PT-AUD-ENFA -> W6 -> PT-Q11 (M3) -> PT-Q13 -> T-B7-ECAP-2C -> COORD -> ENTRY -> W8 -> CLOSED. The dependency graph is acyclic and every node reaches CLOSED; only the dependencies above are binding.

## 7. Technical and quality requirements

- Red-first and phase-check 3 evidence per OP-B row (MEP V5.2); prefix recovery path without waiver by default (V5.3); Campaign B alpha baseline (V5.4).
- Functional, integration and regression tests per ticket plan; EX-L family suites at PT-Q12; REG family requirements: known-red classes, determinism, clean checkout, gates in CI, false-green guard.
- Quality kept verbatim: Q1-Q6 (section 3).

## 9. Acceptance criteria per task class (delivery)

- Product task: RED/GREEN + regression scope + negative test + independent review against scope + known-red register updated.
- Gate/script ticket: merged before G2, green in CI, negative trial blocked.

Evidence stages, audits, promotion and the final conditions: [`ARCH_FREEZE_QUALIFICATION_SPEC.md`](ARCH_FREEZE_QUALIFICATION_SPEC.md) sections 8-10. Decisions reserved to the Operator: [decision register](ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md), section "Operator-reserved material decisions".
