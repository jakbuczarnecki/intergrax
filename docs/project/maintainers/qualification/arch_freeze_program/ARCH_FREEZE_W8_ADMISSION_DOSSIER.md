# ARCH-FREEZE admission dossier (AFS-W8-04)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-04 and Part IV (do not edit it). Prepared by AFS-W8-04-P472, updated by AFS-W8-04-P474 (2027-01-01).

**This dossier admits nothing by itself.** The admission and the other Operator acts of step 3 are applied, with their SHAs, in [OD-AF-123](operator_decisions/OD-AF-123-APPLICATION-OF-OD-AF-122-STEP-3-AF686CD4-2027-01-01.md), which binds this dossier as of commit `72fdb1e9a87d891ef36ec7fc3126f92a6d6fd920`; at that commit nothing was declared CLOSED and no closure SHA existed. AFS-W8-08-P478 (2027-01-01) updated the N1-N12 rows and the act package for the closure SHA `<S>` = `1d6173e62b18d0bd141855d4ae7a4a98a6f75312`.

`AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`; `Q/` = `docs/project/maintainers/qualification/`.

| Binding | Value |
| --- | --- |
| M3 = FCS = FREEZE_CERTIFICATION = TEST_EXECUTION = ENTRY | `af686cd497310f2133eae49caac86428a2a77546` |
| G2 (also AUDIT_EXECUTION) | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| R | `24831cb8d05be44ae176e6b7445c55ebad2aa9da` |
| AUDIT_BASELINE_2 | `7960ae7f6c82da60ca9acdc0ceebf63810002a42` |
| EVIDENCE and CERTIFICATION publication | `5fb67accd5bd26ef3334b133da28e271c9683e1e` |
| Post-freeze ENT baseline (`ACCEPTED_BASELINE_SHA`) | `af686cd497310f2133eae49caac86428a2a77546` |
| AFS-W8-03 audit execution head | `42f6342191025df67bfda7bcce802a3214780e3d` |
| FORMAL_CLOSURE_PUBLICATION_SHA (`<S>`) | `1d6173e62b18d0bd141855d4ae7a4a98a6f75312` |

## N1-N12

States: **MET** (the cited record shows it; AFS-W8-08 re-verifies at `<S>`), **IMPLEMENTED - PENDING VERIFICATION** (the work exists; an independent verdict, a re-observation or a literal reading is still owed), **OPEN** (something required does not exist yet). "Checked at `3def0886f3`" means the command was run on development head `3def0886f37664842f64cec93daa26181b5efd56` for this dossier; it is not the `<S>` run.

| N | Condition (short) | Evidence | Binding SHA | Leaning decision | State | Missing |
| --- | --- | --- | --- | --- | --- | --- |
| N1 | Ladder records exist, including pre- and post-freeze ENT baselines and FORMAL_CLOSURE_PUBLICATION | `Q/ARCH_FREEZE_SHA_LADDER.md`; `Q/IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_2026-12-28.md`; `Q/iiac_evidence/ARCH-FREEZE/RB-2/g9/`; `AFP/w8_records/AFS_W8_02_CERTIFYING_RUN_RECORD.md` | table above | OD-AF-117, OD-AF-118 point 7, OD-AF-121 | MET | none; ladder row written after `<S>`; [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N2 | Ladder SHAs are ancestors; `git diff G2 R` docs only; held paths equal G2; after M3 only the EBH-7 allowlist, `executable_identity_violations(M3, HEAD)` empty; baseline JSON only via OD-AF-17 A | `AFP/AFS_W4_03_R_DIFF_RECORD.md`, `AFS_W4_04_FCS_G9_RECORD.md`, `AFS_W6_11_M3_PIN_G9_RECORD.md`; `AFP/w8_records/AFS_W8_01_CHANGED_SINCE_AUDIT.md`. Checked at `3def0886f3`: the five ladder SHAs in the table above are ancestors; `git diff 4d605cc0 24831cb8` names no path outside `docs/`; the identity function returns eight paths under `docs/` | M3, G2, R | OD-AF-113 point 1, OD-AF-118 point 3, OD-AF-121 point 2 | MET (scoped) | "empty" is not literally true: eight documentation paths accepted through CLOSED (DF-301); held-path guard exit 0 at `<S>`; [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N3 | Predecessors CLOSED with RM@499 independence | `AFP/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md` (ten rows, no gap rows), `AFS_W6_13_M3_SUITE_RUNS_G9.md`; `Q/EBH_7_B6_G9_VERDICT_RECORD.md`; `AFP/w7_records/AFS_W7_22_ENTRY_RECORD_M3.md` and `AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md`; `AFP/w8_records/AFS_W8_03_INDEPENDENT_AUDIT.md` (`FRZ-FRZ-01` PASS_SCOPED) | M3 | OD-AF-106, OD-AF-109 points 2-6, OD-AF-14, OD-AF-117 | MET (scoped closures; residuals below travel with it) | blob unchanged at `<S>`; roadmap row `QUAL-X-P0` (:582) is not CLOSED (F-W803-07, DF-306); [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N4 | FRZ architecture-scoped OPEN = 0 and BLOCKED = 0; TEN all PASS; only Path B rows OPEN; counters 225/26 | `Q/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`; checked at `3def0886f3` with `arch_freeze_counters --expect closed`: 225 rows, 26 families, 200 PASS, 24 OPEN, 1 N/A, 0 BLOCKED; outside the allowed sets: `FRZ-DEBT-02`, `FRZ-DOC-06`, `FRZ-FRZ-01/02/09/10/13`; `AFP/w8_records/AFS_W8_03_INDEPENDENT_AUDIT.md`; with the AFS-W8-04-P474 promotions `arch_freeze_counters --expect closed`: 205 PASS, 19 OPEN, 1 N/A, 0 BLOCKED, exit 1 on exactly `FRZ-DEBT-02` and `FRZ-DOC-06` | M3 | OD-AF-82 points 2 and 13, OD-AF-118 point 4 | MET (scoped, by decision) | met by decision, not by the script (OD-AF-118 point 4, F-W803-02): 205 PASS, 19 OPEN, 1 N/A, 0 BLOCKED at `<S>`; [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N5 | VBN 2.1-2.7 plus SQLite annex, 7 verdicts at M3 | `AFP/w7_records/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md` (7/7 PASS, by equivalence; its limits travel with it) | M3 | OD-AF-26, OD-AF-116, OD-AF-119 point 3 | MET (scoped) | record unchanged at `<S>`; by equivalence, not re-run; [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N6 | ECAP 2.C PASS at M3; FREEZE exit 0; BLOCKER, unclassified, expired debt = 0 | `AFP/w7_records/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md` (FREEZE run `52692153793`, exit 0, 0 findings) | M3 | OD-AF-116 point 6, OD-AF-117 | MET (scoped; "Path B" and "historical PASS is not current-head PASS" limitations) | gate exit 0 at `<S>` on the off-git report; [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N7 | EDER frozen: PARTIAL = 0, DEFERRED disposed, every N/A evidenced; residual qualification accepted | `Q/enterprise_debt_register/register.jsonl`; `AFP/w7_records/AFS_W7_05_SIXTH_ROW_RULINGS_M3.md`; checked at `3def0886f3` with `eder_freeze_counters`: 1073 rows, PARTIAL 0, no undisposed rows, `freeze_ready` true (620 accepted residual, 258 FIXED, 195 N/A evidenced); `AFP/w8_records/AFS_W8_03_INDEPENDENT_AUDIT.md` (`FRZ-FRZ-09` PASS_SCOPED); EDER-D-0170, 0172, 0173 closed by AFS-W8-04-P474 (OD-AF-123) | M3 | OD-AF-82 points 8, 9 | MET (scoped) | counters exit 0 at `<S>`; DF-251 and DF-300 open; nothing freezes the register (F-W803-06); [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N8 | Manifests frozen and drift-gated | `AFP/manifests/FINAL_INDEX.json` (`g2_commit` = G2); `AFP/AFS_W5_08_MANIFEST_FREEZE_RECORD.md`; checked at `3def0886f3`: `check_arch_freeze_manifest_drift.py check --root .` exit 0, manifests of G2 match the HEAD tree | G2 | OD-AF-114 point 4 | MET (versioning gate read narrowly; the rest of the contract manifest is a declared residual, DF-302) | drift gate exit 0 at `<S>`; [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N9 | IIAC IN_FORCE bound to G2; validators exit 0; `_CLOSURE` lint clean | `Q/IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_2026-12-28.md`; `Q/IIAC_POLICY_ACTIVATION_RECORD.json`; `Q/iiac_evidence/ARCH-FREEZE/RB-2/g9/`; checked at `3def0886f3`: `verify_iiac_policy_activation.py` exit 0 (`IN_FORCE_PRODUCT_CERTIFIED`) | G2 | OD-AF-103 | MET (scoped) | validators and lint run at `<S>`; delegation refs exit 1 on the 28 historical findings only; [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N10 | Required checks LIVE on `main`; activation observed; negative and positive trials; PT-AUD-ENFA PASS; enforcement on `development` | `Q/AFS_W2_10_REPOSITORY_SETTINGS_SNAPSHOT.md`, `Q/AFS_W2_11_ENFORCEMENT_PROBE_RECORD.md`, `Q/AFS_W2_11_INDEPENDENT_AUDIT_RECORD.md` (PASS, 2026-12-11); `AFP/AFS_W4E_01_ENFORCEMENT_RECORD.md`, `AFS_W4E_03_BOUNDARY_ENFORCEMENT_RECORD.md`, `AFS_W4E_04_ENFORCEMENT_ACTIVATION_AUDIT.md` (PASS WITH FINDINGS); `AFP/w7_records/AFS_W7_05_FRZ_AUD10_LIVE_RULESET_RECORD.md` | audit dates of the records | OD-AF-25 | MET (scoped) | live ruleset re-read at `<S>`; trials and audit by record, not repeated; [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N11 | Post-freeze policy active and verified | `Q/AFS_W5_07_PFP_ACTIVATION_RECORD.md`; `AFP/w8_records/AFS_W8_01_CHANGED_SINCE_AUDIT.md` (31/31 PASS at `419a3b169d`; "N11 supported by this record; not declared here"); `AFP/w8_records/AFS_W8_03_INDEPENDENT_AUDIT.md` (`FRZ-FRZ-10` PASS_SCOPED) | M3 | OD-AF-25, OD-AF-118 points 1 and 3 | MET (scoped): record plus equivalence | no audit run at `<S>` (DF-308); six dependency merges after M3 were not stopped by the policy (F-W803-05); [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N12 | OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b recorded | `Q/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`: OD-ARCH-FREEZE-01 OPEN, OD-AF-15 OPEN, OD-AF-16b OPEN; appended row OD-AF-16b-EXEC records only the baseline promotion part; OD-AF-122, OD-AF-123 and the register rows OD-ARCH-FREEZE-01-APPLIED, OD-AF-15-APPLIED, OD-AF-16b-APPLIED | M3; dossier SHA in OD-AF-123 | OD-AF-122 | MET | given in advance and applied by an agent session; the original register rows keep their status (append-only register); [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |

N13 (all of N1-N12 verified at `<S>`): MET (scoped), recorded in `AFP/w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md` (commands in `AFP/continuation/w8/W8_N13_TERMINAL_PREP.md`).

## Declared residuals and tolerances (accepted by Operator decisions; none of them is a PASS)

All bound to M3 `af686cd4`. Records: `AFP/operator_decisions/`; the text of each decision governs.

| Decision | Content |
| --- | --- |
| OD-AF-107 | four known-red nodes class OUT until CLOSED; register and gate test corrected after CLOSED |
| OD-AF-109 | ROADMAP-REPLAY-X rows 12, 52, 53; PDC-X with three red nodes; waiver R-W6-08 reaches ENT-AUDIT-X; DIST-SCALE-X database workloads; X-1 exclusions `FRZ-DOC-06`, `FRZ-DEBT-02`, unwired HRN-08 points, DEBT-04, EX-L-04, EX-L-14, PLG-02 N/A with evidence |
| OD-AF-111, OD-AF-112 | impact-map nodes outside REG-05, stale `later_membership`, `ec04` red; HRN-02 PostgreSQL and 4xx nodes class ENV; SEC-05 Linux-root nodes not re-run; DOC-01 |
| OD-AF-113, OD-AF-114 | documentation paths as a declared difference; REL-03, REL-05, REL-11, PRD-04 A sub-rows; roadmap rows 496 and 505; DF-285; M08 narrower reading of the versioning gate; DF-280 node |
| OD-AF-115 | INV-27 no-answer paths accepted as residual at this M3; the probes were not run |
| OD-AF-116, OD-AF-117 | seven-point carry package; ENTRY does not state enterprise or data-intensive production readiness |
| OD-AF-118, OD-AF-121 | eight documentation paths through CLOSED; counters tolerance on two X-1 rows; AI-auditor independence for AFS-W8-03; baseline route |
| OD-AF-119 | FREEZE evidence bundle wording met by decision, not literally; separate AI sessions as auditor and certifier; declared residuals table (including: PASS of M10.2, M10.7, M11 does not show the absence of unregistered silent fallbacks) |
| OD-AF-120 | six dependency merges reverted; no manual merges until CLOSED |
| OD-AF-122, OD-AF-123 | the five `FRZ-FRZ` rows and eleven ECAP section 15 items hold as PASS_SCOPED only (scopes in OD-AF-123; acceptance text not met by unscoped verdicts, F-W803-01); `QUAL-X-P0` not CLOSED; six `FRZ-EVOL` rows keep SCOPED labels (DF-305) |

## Operator act package

The acts of step 3 were accepted by the Operator in advance (OD-AF-122) and are applied in OD-AF-123. Step 7 is applied at `<S>` in OD-AF-125.

| # | Act | State | Open |
| --- | --- | --- | --- |
| 1 | Ratify the AFS-W8-03 row verdicts for `FRZ-FRZ-01, 02, 09, 10, 13` (OD-AF-82 point 13) | applied at M3 | none |
| 2 | OD-ARCH-FREEZE-01, admission | applied at M3 and this dossier | none |
| 3 | OD-AF-15, closure text and FRZ promotions | applied ([closure text](w8_records/AFS_W8_05_CLOSURE_TEXT.md)) | six relabels (DF-305) |
| 4 | OD-AF-16b, the original row | applied for the baseline `af686cd497310f2133eae49caac86428a2a77546` | none; section 16 handoff in [the handoff record](ARCH_FREEZE_ECAP16_HANDOFF.md) |
| 5 | Authorise closure publication | consent given in advance; published | none (`<S>` above) |
| 6 | Declare ARCH-FREEZE CLOSED | applied at `<S>` | none; [OD-AF-125](operator_decisions/OD-AF-125-APPLICATION-OF-OD-AF-122-STEP-7-AT-1D6173E6-2027-01-01.md), N13 in the terminal record |
