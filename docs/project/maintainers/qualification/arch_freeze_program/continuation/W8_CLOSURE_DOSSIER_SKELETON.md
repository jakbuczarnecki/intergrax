# W8 closure dossier skeleton (PREPARED)

> **SUPERSEDED** (predates M3 `af686cd4`): use [`w8/W8_FRZ_FRZ_PREP.md`](w8/W8_FRZ_FRZ_PREP.md). Text below is history.

Status: PREPARED, not started. Every result cell is empty or "not measured"; this file records no PASS, signature or verdict. Prepared on `development` @ `1725ee5aa` (2026-12-14). Scope: stage W8 (AFS-W8-01..08) and closure criteria N1..N13 of the [ARCH-FREEZE specification](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) (W8 ~L1235-1315, Part IV table L1339-1351). Stage entry: ENTRY (W7-22). Stage-wide invariant: `executable_identity_violations(M3, HEAD)` is empty at every W8 commit (`tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py:816`). Exit: N1..N13 true; ARCH-FREEZE = CLOSED.

Supersedes (history, pinned at `d043a21c6`, Polish, DRAFT): [W8_PREP_DOSSIER](W8_PREP_DOSSIER.md) and `continuation/w8/` (PFP_VERIFY, POST_BASELINE, INDEP_CONFIRM, FRZ_FRZ, DS_ADM, ROADMAP, ECAP16, N13_TERMINAL). Its exit gates W8-J1..J9 map onto section 3 below. Decisions are prepared by another item (AFS-PREP-D, `LATER_GATE_DECISION_PACKET.md`); this file only names them.

## 1. Closure criteria N1..N13

Columns: predicate (short; full text in the spec), proof source, delivering tasks, state today from existing records. "Final result" is empty until W8.

| N | Predicate | Proof source | Delivering tasks | State today | Final result |
|---|---|---|---|---|---|
| N1 | Ladder rows exist for all rungs through FORMAL_CLOSURE_PUBLICATION | [SHA ladder](../../ARCH_FREEZE_SHA_LADDER.md) | G2-02, W4-02..04, W5-11, W6-12, W7-23, W8-02, W8-06 | L25 AUDIT_BASELINE_2 `7960ae7f` PINNED; L18 ACCEPTED_BASELINE_SHA `480550d8` LOCKED; L13-15 FREEZE_CERTIFICATION, TEST_EXECUTION, EVIDENCE_PUBLICATION TBD; L19 FORMAL_CLOSURE_PUBLICATION unset; L26-31 G2, R, FCS, M3, AUDIT_EXECUTION, CERTIFICATION_PUBLICATION NOT SET. Header pin `646e63953` (2026-11-26) is stale | |
| N2 | Every ladder SHA ancestor of `development`; `git diff G2 R` docs only; product tree M3 = G2; identity gate empty; baseline JSON only via OD-AF-17 A | ladder; EBH-7 identity gate; [W3G-07 allowlist record](../../AFS_W3G_07_BASELINE_ALLOWLIST_RECORD.md) | W3G-01, -02, -07, W4-03, W4-04, W6-09, W6-11, W7-23, W8-02 | `held_path_freeze.v1.json` INACTIVE, `g2_sha` null; W3G-07 record exists; W3G-01 guard and W3G-02 workflow `held-path-freeze.yml` are in git | |
| N3 | Ten predecessors CLOSED with RM@499 independence | [roadmap](../../../plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md) L570-581 | W6-03, -04, -06, -08, -11, -13 | Roadmap rows show CLOSED: SKILL-X L570, TOOL-LIFE-X L571, DIST-SCALE-X L572 (operator scoped acceptance), EBH-7 L577 (independent B6 at M3 still required), EVOL-X L578, ENT-AUDIT-X L579, MCP-SERVER-X L580, PDC-X L581, DUP-X L575, ROADMAP-REPLAY-X L576. Full 14400 s DIST-SCALE-X envelope pending operator wall clock (`DIST_SCALE_X_CAPACITY_ENVELOPE.md:28`). W6 tasks not seen merged | |
| N4 | FRZ architecture-scoped OPEN = 0, BLOCKED = 0; all TEN PASS; only Path B rows OPEN; 225/26 | W7 packages ([W7_FRZ_FAMILY_PACKAGES](W7_FRZ_FAMILY_PACKAGES.md)); `verify_arch_freeze_plan_traceability.py` | W5-09, W7-05..21, W8-03 | FRZ=225, families=26, PASS=116, OPEN=109, exit 0 (today) | |
| N5 | VBN 2.1-2.7 plus SQLite annex accepted independently at M3 (7 verdicts) | [VBN dossier](../../ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md) | W5-10, W7-04 | W2 draft at `332c5217c`, not accepted; W5 final needed at the pre-pin tip | |
| N6 | ECAP 2.C PASS at M3, FREEZE exit 0, BLOCKER 0, unclassified 0, expired debt 0 | `scripts/qualification/ecap_section_2c_gate.py` | W3G-06, W5-09, W7-02, W7-03 | not run at M3 | |
| N7 | EDER frozen: PARTIAL 0, DEFERRED disposed, N/A evidenced | `scripts/qualification/eder_freeze_counters.py --check` | W2-03, W7-10 | `freeze_ready=false`: 1073 rows; FIXED 78, DEFERRED 25, UNDISPOSED 970; PARTIAL not established (698 unassessed) | |
| N8 | Manifests frozen and drift-gated | `arch_freeze_program/manifests/` | W3G-05, W5-08 | only `*.draft.json` present | |
| N9 | IIAC IN_FORCE bound to G2 (IIAC-GOV-1 PASS); validators exit 0; `_CLOSURE` lint clean | [IIAC activation RB2](../../IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_DEV_MAIN_2026-11-23.md), [W2-06 audit](../../AFS_W2_06_INDEPENDENT_VALIDATOR_AUDIT_REPORT.md) | W2-06, W4-02 | activation record: decision status AUTHORIZED (2026-11-23); binding to G2 not possible before G2 | |
| N10 | Required checks LIVE on `main`; negative and positive trial; PT-AUD-ENFA PASS; enforcement on `development` proven | [W2-10 snapshot](../../AFS_W2_10_REPOSITORY_SETTINGS_SNAPSHOT.md), [W2-11 probe](../../AFS_W2_11_ENFORCEMENT_PROBE_RECORD.md), [W2-11 audit](../../AFS_W2_11_INDEPENDENT_AUDIT_RECORD.md) | W2-10, W2-11, W4E-01, -03, -04 | W2-11 audit record dated 2026-12-11 for `main` ruleset 'Protect main'; W4E-01/-03/-04 open | |
| N11 | Post-freeze policy active and verified | `tests/unit/governance/test_pfp_post_freeze_policy_gate.py`; spec Appendix A L1573 (FRZ-FRZ-10: W3G-01, -02, -05, W5-07, W5-08, W7-01, W7-05, W8-01, -03, -04, -05) | W5-07, W8-01 | NT-FRZ-10-1 is covered by `test_pfp_post_freeze_policy_gate.py::test_nt_frz_10_1_held_change_without_exception_is_denied` (gate `scripts/governance/verify_held_path_freeze.py`, CI `held-path-freeze.yml`); `held_path_freeze.v1.json` INACTIVE until G2 is recorded; W5-07 activation open | |
| N12 | OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b recorded | [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) L32, L99, L100 | W8-02, W8-05 | all three OPEN | |
| N13 | Post-publication consistency check at FORMAL_CLOSURE_PUBLICATION | `continuation/w8/W8_N13_TERMINAL_PREP.md` | W8-08 | not started; needs W8-06 and W8-07 | |

## 2. Task chain and files

Serial: W8-01 -> 02 -> 03 -> 04 -> 05 -> 06 -> (07, 08). W8-07 and W8-08 may run in parallel after W8-06 (08 depends on both 06 and 07).

| Task | Output | Command or file | Evidence | Result |
|---|---|---|---|---|
| W8-01 PFP-VERIFY | verification record | `run_enterprise_audit.py run --mode CHANGED-SINCE --since-sha <M3> --output-dir .tmp/proof/w8-pfp/` | V-RUN | not measured |
| W8-02 post-freeze baseline | FREEZE evidence bundle at M3; post-freeze ENT baseline; OD-AF-16b row | `run_enterprise_audit.py run --mode FREEZE --output-dir .tmp/proof/arch-freeze-bundle/ --evidence-bundle` (clean detached checkout) | V-RUN, V-DEC | not measured |
| W8-03 independent confirmation | verdict report | section 4 | V-AUD | not measured |
| W8-04 admission dossier | ECAP section 15 dossier citing every N1..N12 item | this skeleton, section 1 | V-DOC | not started |
| W8-05 admission decisions | decision rows OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b (if not in W8-02), EDER-D-0170/0172/0173 | register rows above; `continuation/EDER_DECISION_MAP.json` | V-DEC | open |
| W8-06 closure publication | closure commit; ladder row FORMAL_CLOSURE_PUBLICATION; roadmap state CLOSED | files in section 5 | V-RUN, V-DOC | not set |
| W8-07 downstream handoff | handoff record | section 6 | V-DOC | not started |
| W8-08 terminal check | N1..N12 re-verified at the closure SHA | N13 prep file above | V-RUN | not started |

## 3. Decision bundle parts (W8-02, W8-05)

Prepared by AFS-PREP-D; this table lists only what each part needs from W8.

| Part | Contract | State | Needed by |
|---|---|---|---|
| OD-ARCH-FREEZE-01 (admit the freeze) | C-DEC, I-9 | OPEN (register L32) | W8-05 |
| OD-AF-15 (closure text and promotions) | C-DEC | OPEN (L99) | W8-05 |
| OD-AF-16b (post-freeze baseline) | C-DEC, I-5 | OPEN (L100) | W8-02 or W8-05 |
| OD-AF-17 (baseline JSON location, allowlist A) | C-DEC | recorded in register L97; allowlist record exists | N2 |
| OD-AF-16a (delegation for activation) | C-DEC | delegation file not published; OD-AF-M002 conflicts with delegated path; C-DEC fields incomplete ([W5-12 record](../../AFS_W5_12_PRE_PIN_DECISION_VERIFICATION_RECORD.md)) | W4 / W5-11 |
| EDER-D-0170, -0172, -0173 | C-DEC | in `EDER_DECISION_MAP.json`; N7 not met | W8-05 |
| DS-ADM (deciding authority admission, register L294) | C-DEC | open | W8-05 |

## 4. Independent confirmation (W8-03, auditor A4 W8-INDEP-CONFIRM)

Auditor distinct from W4-01 (PT-Q02), W7-03 (ECAP-2C), W7-04 (PT-VBN). Names: not assigned. Verdict per row and per item: not measured.

Rows (5, spec acceptance "5/5"): FRZ-FRZ-01, FRZ-FRZ-02, FRZ-FRZ-09, FRZ-FRZ-10, FRZ-FRZ-13. FRZ-FRZ-03..08, -11, -12 are owned by W7-01 and W7-05, not W8 (spec scope text and Appendix A differ; see the W7 file, section 9).

ECAP section 15 items (12, [ECAP](../../ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md) L1088-1105):

| # | Item | Evidence anchor | Verdict |
|---|---|---|---|
| 1 | Mandatory stages independently closed per roadmap | N3 | |
| 2 | All applicable FRZ PASS or N/A WITH EVIDENCE | N4 | |
| 3 | No unresolved core/vendor hardcoding in frozen scope | N6, BND/CTR rows | |
| 4 | No undisposed architecture debt in frozen scope | N7, DEBT rows | |
| 5 | Claimed extensibility qualified (RPL-H) | RPL rows, N5 | |
| 6 | No unapproved shadow authorities | OWN rows | |
| 7 | Successful current-HEAD full platform audit (2.C) | N6 | |
| 8 | Successful roadmap replay | ROADMAP-REPLAY-X (N3) | |
| 9 | Evidence continuity from historical PASS records | EXE, GOV, TRC, STA, REC, CFG, CTL, HRN | |
| 10 | Qualified evolution controls (EVOL-X, 2.D) | EVOL rows | |
| 11 | Production and distributed semantics qualified per claimed scope | PRD, REL; X-1 rows stay OPEN | |
| 12 | Scenario readiness stays a post-freeze gate | roadmap L585 | |

## 5. Closure publication (W8-06) steps and files

Order: (1) W8-05 decision rows merged; (2) closure text and node ledger updated; (3) ladder row FORMAL_CLOSURE_PUBLICATION set; (4) roadmap rows L582 (ARCH-FREEZE) set CLOSED; (5) validators at the closure SHA, exit 0: `verify_arch_freeze_plan_traceability`, `eder_freeze_counters.py --check`, `ecap_section_2c_gate.py --mode FREEZE`, IIAC validators, `_CLOSURE` lint; (6) identity gate `executable_identity_violations(M3, HEAD)` empty. Files: [SHA ladder](../../ARCH_FREEZE_SHA_LADDER.md), [roadmap](../../../plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md), [checklist](../../PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md), [final closure runbook](../../ARCH_FREEZE_FINAL_CLOSURE_RUNBOOK.md), `arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`. Results: not measured.

## 6. Downstream handoff (W8-07, ECAP section 16)

Target record: `arch_freeze_program/ARCH_FREEZE_ECAP16_HANDOFF.md` (MEP-AF2 L176, PD3-05); it does not exist yet. Acceptance: each receiving programme references the frozen contracts.

| Consumer | Expects | Where recorded |
|---|---|---|
| SFX (Scenario Factory) | ARCH-FREEZE CLOSED; capability inventory pinned at FREEZE_CERTIFICATION_SHA (from W4-04); formal closure from W8-06; GATE-SFX-ENTRY | `SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md` L404, L928, L1270; `capabilities/plan/SCENARIO_FACTORY.md:17`; roadmap L583 |
| Intergrax Intelligence | depends on W8-06; frozen contracts consumed, not changed | `INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` L313, L1347 |
| SEF-X | ARCH-FREEZE CLOSED; frozen contracts | roadmap L584 |
| SCENARIO-READINESS-X | runs parallel to SEF-X; remains a post-freeze gate | roadmap L585, L26, L244, L269 |

ECAP section 16 forbids a second status ledger, an independent roadmap and autonomous FRZ PASS promotion: the handoff links, it restates nothing. Result: not measured.

## 7. Start blockers visible today

W8 cannot start before ENTRY (W7-22), which needs M3. Open W8-side inputs that can be prepared now: the three register decisions (AFS-PREP-D), the handoff file skeleton (section 6), the N13 prep file and a clean-checkout FREEZE rehearsal. See the W7 file, section 9, for the shared blockers.
