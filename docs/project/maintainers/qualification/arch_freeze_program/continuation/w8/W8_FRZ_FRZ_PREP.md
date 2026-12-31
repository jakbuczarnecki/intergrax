# W8-04 closure dossier skeleton

**DRAFT - PREPARED BEFORE ENTRY - NOT EVIDENCE**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-04 and Part IV. Acceptance: "dossier references every N1–N12 evidence item." The dossier admits nothing.

`AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`; `Q/` = `docs/project/maintainers/qualification/`. M3 = `af686cd497310f2133eae49caac86428a2a77546`, G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, R = `24831cb8d05be44ae176e6b7445c55ebad2aa9da`, FCS = M3. Records read at `cbd34f703b`.

State: `PREPARED` = a record that the row can cite exists (not a statement that the condition holds; the independent W8-03 audit and the Operator decide). `PENDING` = a run, verdict, record or decision is still missing.

| N | Condition (specification text) | Records to cite | State |
| --- | --- | --- | --- |
| N1 | Ladder records exist: AUDIT_BASELINE_2, G2, R, FCS, M3 (= FREEZE_CERTIFICATION = TEST_EXECUTION), AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION, the RB-2 phases, pre- and post-freeze ENT baselines, FORMAL_CLOSURE_PUBLICATION. | `Q/ARCH_FREEZE_SHA_LADDER.md` (AUDIT_BASELINE_2 `7960ae7f6c`; G2; R; FCS; M3; AUDIT_EXECUTION = G2; EVIDENCE and CERTIFICATION publication `5fb67accd5`; `ACCEPTED_BASELINE_SHA` `38db01540e`); RB-2 g9 records. Missing: post-freeze baseline (W8-02), FORMAL_CLOSURE_PUBLICATION (W8-06, `<S>`) | PENDING |
| N2 | Every ladder SHA is an ancestor of `development`; `git diff G2 R` docs only; held paths at FCS and product tree at M3 equal G2; after M3 only the EBH-7 allowlist applies, `executable_identity_violations(M3, HEAD)` empty; baseline JSON only through OD-AF-17 A. | `AFP/AFS_W4_03_R_DIFF_RECORD.md` (g9 section); `AFP/AFS_W4_04_FCS_G9_RECORD.md`; `AFP/AFS_W6_11_M3_PIN_G9_RECORD.md`; OD-AF-113 point 1; DF-296, DF-301. The "empty" clause does not hold today (seven documentation paths) | PENDING |
| N3 | Predecessors CLOSED with RM@499 independence: SKILL-X, TOOL-LIFE-X, DIST-SCALE-X (scoped envelope), EBH-7 (independent B6 at M3), ROADMAP-REPLAY-X (counter 0, independent), DUP-X, EVOL-X, ENT-AUDIT-X, MCP-SERVER-X, PDC-X. | `AFP/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md` (with its M3 confirmations), `AFS_W6_13_M3_SUITE_RUNS_G9.md`; `Q/EBH_7_B6_G9_VERDICT_RECORD.md`; OD-AF-106, OD-AF-109 points 2-6 | PREPARED |
| N4 | FRZ architecture-scoped OPEN = 0 and BLOCKED = 0; all TEN rows PASS; only Path B rows OPEN; counters 225/26. | `Q/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`; `AFP/w7_records/AFS_W7_21_COUNTERS_RECORD_M3.md`, `AFS_W7_21_PROMOTION_MAP_M3.md`. Missing: the five W8 rows; the counters script does not know two X-1 rows (DF-297) | PENDING |
| N5 | VBN sections 2.1–2.7 plus the SQLite annex accepted independently at M3 (7 verdicts). | `AFP/w7_records/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md` | PREPARED |
| N6 | ECAP section 2.C PASS at M3; FREEZE exit 0; BLOCKER = 0, unclassified = 0, expired debt = 0. | `AFP/w7_records/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md` (run 52692153793; its stated limits travel with it) | PREPARED |
| N7 | EDER frozen: PARTIAL = 0, DEFERRED disposed, every N/A evidenced; residual qualification accepted. | `Q/enterprise_debt_register/register.jsonl`; `AFP/w7_records/AFS_W7_05_SIXTH_ROW_RULINGS_M3.md` (EDER-D-0569 closure review); DF-251, DF-300. Missing: counters run output at `<HEAD40>`; EDER-D-0170/0172 application | PENDING |
| N8 | Manifests frozen and drift-gated. | `AFP/manifests/FINAL_INDEX.json` (`g2_commit` = G2); `AFP/AFS_W5_08_MANIFEST_FREEZE_RECORD.md` (check which pin it states); DF-302 and OD-AF-114 point 4. Missing: drift check output at `<S>` | PENDING |
| N9 | IIAC IN_FORCE bound to G2 (IIAC-GOV-1 PASS); validators exit 0; `_CLOSURE` lint clean. | `Q/IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_2026-12-28.md`; `Q/IIAC_POLICY_ACTIVATION_RECORD.json`; `Q/iiac_evidence/ARCH-FREEZE/RB-2/g9/`; OD-AF-103. Missing: validator output at `<S>`; `_CLOSURE` lint record `<path>` | PENDING |
| N10 | Required checks LIVE on `main` (section 1.8, AF-SPEC-C3): activation observed, negative trial blocked, positive trial accepted, PT-AUD-ENFA PASS; programmatic enforcement on `development` proven. | `Q/AFS_W2_10_REPOSITORY_SETTINGS_SNAPSHOT.md`, `Q/AFS_W2_11_ENFORCEMENT_PROBE_RECORD.md`, `Q/AFS_W2_11_INDEPENDENT_AUDIT_RECORD.md`; `AFP/AFS_W4E_01_ENFORCEMENT_RECORD.md`, `AFS_W4E_03_BOUNDARY_ENFORCEMENT_RECORD.md`, `AFS_W4E_04_ENFORCEMENT_ACTIVATION_AUDIT.md`; `AFP/w7_records/AFS_W7_05_FRZ_AUD10_LIVE_RULESET_RECORD.md` | PREPARED |
| N11 | Post-freeze policy active and verified (PFP-VERIFY). | `Q/AFS_W5_07_PFP_ACTIVATION_RECORD.md`; OD-AF-25; W8-01 record `<path>` | PENDING |
| N12 | OD-ARCH-FREEZE-01, OD-AF-15 and OD-AF-16b recorded. | `Q/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`: all three OPEN | PENDING |

N13 is checked after publication (`W8_N13_TERMINAL_PREP.md`).

## Declared residuals and tolerances accepted by Operator decisions (not PASS)

All bound to M3 `af686cd4`. Records: `AFP/operator_decisions/`.

| Decision | Content |
| --- | --- |
| OD-AF-107 | four known-red nodes class OUT until CLOSED (three `pdc_x` impact-map nodes, one `prod_q` ext4 probe node); register and gate test corrected after CLOSED |
| OD-AF-109 | point 3: ROADMAP-REPLAY-X rows 12, 52, 53 RESIDUAL; point 4: PDC-X with three red nodes; point 5: waiver R-W6-08 reaches ENT-AUDIT-X; point 6: DIST-SCALE-X database workloads RESIDUAL; point 8: X-1 exclusions `FRZ-DOC-06`, `FRZ-DEBT-02`, unwired HRN-08 points, DEBT-04 (PDC-D6-R024), EX-L-04 and EX-L-14 (FRZ-08), PLG-02 N/A with evidence |
| OD-AF-111 | the three impact-map nodes are outside FRZ-REG-05; stale ECS-S2-01 `later_membership` RESIDUAL for REG-05; `ec04` red tolerated for REG-07 (class OUT by OD-AF-112 point 6) |
| OD-AF-112 | HRN-02 (19 PostgreSQL nodes and the intermittent 4xx node class ENV, row RESIDUAL); SEC-05 (12 Linux-root nodes not re-run); DOC-01 (`interaction_surface` repair after the pin) |
| OD-AF-113 | seven documentation paths as a declared difference at ENTRY; REL-03, REL-05, REL-11, PRD-04 A sub-rows with residual; roadmap rows 496 and 505 closed with declared residual |
| OD-AF-114 | DF-285 (315 dispositions without independent replay); M08 narrower reading of the versioning gate with the rest of the manifest as residual; DF-280 node in REL-05 and REL-11 A cells |
| OD-AF-115 and a further decision package | being recorded at the time of this draft; content not read: `<add after they are on development>` |

Earlier residual rulings (for example OD-AF-85) carry to M3 only where their evidence is unchanged; re-read them before publication.
