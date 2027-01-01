# ECS-X-M3V: independent verdicts on findings A3-004 (part 2) and A3-030

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`

AI session, not an external audit. The reviewer wrote none of the evidence. It is commissioned by the campaign.

**Revision read.** Worktree branch `ec-integration`, commit `6277a9a780d44e5c1ed0050c9d1944eeec07296c` as named in the order. During the review the branch moved to `e276a4859edcfd382c02840629a1e6ade7e8534e` (merge of `ecs-s5-42-reg8`). Later reads may come from that tip. I could not diff the two commits.

**Method.** Files were read and searched. No test, gate, git command or GitHub query was run, and no count was reproduced.

**Paths.** Q = `docs/project/maintainers/qualification`, EC = Q`/enterprise_campaign`, AF = Q`/arch_freeze_program`, W7 = AF`/w7_records`, W8 = AF`/w8_records`, OD = AF`/operator_decisions`. M3 = `af686cd497310f2133eae49caac86428a2a77546`, the freeze certification SHA and accepted baseline (Q`/ARCH_FREEZE_SHA_LADDER.md:13,18`).

| Verdict | Subject | Result |
| --- | --- | --- |
| 1 | ECS-S5-28 part 2, A3-004, OPD-15 replay | **MET WITH LIMITS** (all three rows) |
| 2 | A3-030, broad FULL and FREEZE gate run, then independent acceptance | **MET WITH LIMITS** |

## Verdict 1: A3-004, rows FRZ-BND-01, FRZ-BND-05, FRZ-PRD-07

### Requirement

- OPD-15: "Promote only after a clean replay on the integrated ARCH-FREEZE revision" (EC`/OPERATOR_DECISIONS_2026-12-14.md:37`).
- The missing input was an independent targeted replay of the three rows on a clean, integrated revision, then Operator promotion (EC`/ECS-S5-28/A3_004_DISPOSITION_RECORD.md:38`).
- The original objections (same file, `:25`) were:
  - BND-05: the gate tested import direction only.
  - PRD-07: P2-C was partial and P2-B was not replayed.
  - BND-01: a scoped pass candidate.
- OD-AF-112 point 8 permits promotion of rows closed by independent verdicts (OD`/OD-AF-112-ENTRY-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md:40`). It waives no replay, and I do not use it as replay evidence.

### FRZ-BND-01: MET WITH LIMITS

- **Nodes needed:** `tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py:55`, with the text at `PLATFORM_FOUNDATION.md:297` (W7`/rows_m3_ef79ae44/WP_H_ROW_VERDICTS.md:28`). The file also has a seeded negative at `:72`.
- **Coverage:** the runtime shard runs `tests/unit/runtime` (`.github/workflows/unit-tests.yml:409`) with the selector `gate and not no_ci` (`:492`). The file is marked `unit` and `gate` (`:20`).
- **Revision and result:** run 52233897973 at `924360fe6139d3e9dbb49d865108dfbc734cca14`, success on all non-skipped jobs (AF`/AFS_W4_04_FCS_G9_RECORD.md:43`).

### FRZ-BND-05: MET WITH LIMITS

- **Nodes needed** (`WP_H_ROW_VERDICTS.md:32`), all under `tests/unit/architecture/`:
  - `test_rw_bnd05_provider_switch_gate.py:161`
  - `test_rw_gates_construction_ownership.py`
  - `test_rw_bnd05_runtime_context_construction.py`
- **Original objection answered:** the requirement is now sanctioned cross-layer construction, with two negative tests (Q`/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:668-676`). The gates test construction: a closed world at `test_rw_gates_construction_ownership.py:257` and seeded violations at `:297, :316, :324, :345`.
- **Coverage:** the `governance-quality` shard runs `tests/unit/architecture` (`unit-tests.yml:428-430`). `boundary-gates.yml:66` also runs the construction gate.
- **Revision and result:** same run 52233897973, success. In addition, `boundary-gates` run 52483329852 succeeded at M3 itself (`AFS_W4_04_FCS_G9_RECORD.md:185`).

### Does the BND revision difference touch these rows?

No, as far as the records show.

- The run revision is an ancestor of M3, and no differing path lies outside `docs/` (`AFS_W4_04_FCS_G9_RECORD.md:43`, confirmed at `:176-180`). The record gives 22 paths at `:43` and 24 at `:180`, each for its own comparison.
- The record limits equivalence to tests that do not read the changed documents (`:43`). A search of the BND gate files found no reference to `docs/` or to a Markdown file.
- The cited architecture documents are recorded as unchanged (W7`/AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:21`). Both rows stand there (`:151`, `:155`).

### FRZ-PRD-07: MET WITH LIMITS

- **Nodes needed:** `test_p2c_01..06`, `test_p2_n02`, and the CI test `test_afs_w3_23_serving_classification.py` (W7`/rows_m3_ef79ae44/WP_L_ROW_VERDICTS.md:29`).
- **Run:** certification run 52758776104 with HEAD verified at M3 (W7`/AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md:20`).
- **Results** (W7`/AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json`):

| Module | Passed | Failed | Skipped | Line |
| --- | --- | --- | --- | --- |
| P2-C HTTP execution admission | 7 of 7 | 0 | 0 | `:2656-2665` |
| P2-C package closure regression | 5 of 5 | 0 | 0 | `:2666-2675` |
| P2 strict production integrated e2e | 16 of 16 | 0 | 0 | `:2676-2685` |

- **Original objection answered:** the strict integrated e2e module is the P2-B module (Q`/PROD_Q_R1_R7_Q_P2_STRICT_PRODUCTION_INTEGRATED_E2E.md:26-33`). It previously had no full replay at a current HEAD (`:13`). It is also where `test_p2_n02` is defined (`:175` of the test file).
- **Classification test:** it has no entry in the certification digest. It lies in `tests/unit/architecture/`, so its green basis is run 52233897973, not exact M3.
- **Red or skipped nodes:** the overall run concluded `failure`, with 5 failed and 125 skipped (`AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md:11-16, :43`). Production qualification had 1 failure in 496 and no skip (`:56`). That failure is `test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux` (digest `:287-289`). It is cited for FRZ-PRD-04, not PRD-07 (`WP_L_ROW_VERDICTS.md:26`). No red or skipped node touches the row.

### Limits of Verdict 1

1. The replay is two runs at two revisions, not one clean targeted replay. Only PRD-07's production nodes and the BND-05 construction gate have a result at exact M3.
2. BND-01 and two BND-05 files rest on equivalence plus job-level success. No JUnit is cited (`WP_H_ROW_VERDICTS.md:13, :110`), and node-level outcomes were not re-read (`AFS_W4_04_FCS_G9_RECORD.md:176`). Coverage is inferred from path and marker.
3. Run 52758776104 is clean for PRD-07 but not as a whole.
4. Its raw JUnit is not in git and expires after 90 days (`AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md:154`).
5. The carry record says PRD-07 stands on tests green at the M3-identical tree (`AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:281`). That run does not cover the production modules. The later certification run carries them and should be cited instead.
6. The row verdicts and the equivalence review come from AI sessions.

Promotion is already recorded (W7`/AFS_W7_21_PROMOTION_MAP_M3.md:15, :19, :71`). The verdict covers these three rows only, not the HIST-85 portfolio.

## Verdict 2: A3-030

### Requirement

"A broad ENT-AUDIT-X/EVOL-X FULL and FREEZE gate run at an exact closure SHA, then independent acceptance"; owner: ENT-AUDIT-X (EC`/ECS-S3-09/W4_ACCOUNTING.jsonl:91`). The earlier independent check adds detail: the `ent_audit_x` and `evol_x` suites with the semantic switch at one pinned revision, the FULL and FREEZE audit with a closure pin, and independent acceptance (EC`/ECS-S3-07/V_AUD_INDEPENDENT_VERIFICATION.md:42-48`).

### Findings by element

| Element | Evidence | Judgement |
| --- | --- | --- |
| FULL at M3 | Certifying run on a clean tree at M3, 91/91, 0 skipped (W8`/AFS_W8_02_CERTIFYING_RUN_RECORD.md:25-44, :79-81`) | Met |
| FREEZE at M3 | Run 52692153793: head M3, certifying, PASS, 91/91, 0 skipped (W7`/AFS_W7_03_AF686CD4_evidence/freeze_run_52692153793_digest.json:7, :23-42`); ECAP gate PASS (`:66-78`). The certifying run's own FREEZE stage also passed 91/91 (`AFS_W8_02_CERTIFYING_RUN_RECORD.md:85-88`) | Met |
| Semantic tests | The CI FREEZE suite skipped 91 semantic matrix tests (digest `:56`). The certifying run executed them: matrix 91, acceptance 69 (`AFS_W8_02_CERTIFYING_RUN_RECORD.md:34-44`) | Met by the certifying run |
| EVOL-X in the gate | EVOL checks `ENT-A-EVOL-01..03` exit 0 in the M3 bundle (W8`/AFS_W8_03_INDEPENDENT_AUDIT.md:91`) | Met |
| EVOL-X suite | 292 passed, 0 failed, 0 skipped at `c38f8d01`, with an empty diff to M3 outside `docs/` (AF`/w6_audits/AFS_W6_13_M3_SUITE_RUNS_G9.md:11, :40`). An earlier attempt timed out (`:39`) | Met by equivalence only |
| ENT-AUDIT-X acceptance | Separate audit session, PASS_SCOPED, no defect in the published bytes (Q`/iiac_evidence/ENT-AUDIT-X/audit/w8_02_af686cd/ENT_AUDIT_X_W8_02_INDEPENDENT_AUDIT_REPORT.md:20-32, :86-87`); certification also PASS_SCOPED (`AFS_W8_02_CERTIFYING_RUN_RECORD.md:134-141`) | Met, scoped |
| EVOL-X acceptance | Closure row 7 CLOSED, with limits (AF`/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md:126`); the W8-03 audit gives PASS_SCOPED (`AFS_W8_03_INDEPENDENT_AUDIT.md:91`) | Met, scoped |

### Weight of the disclosed weaknesses

- **DF-307.** The ENT-AUDIT-X formal closure preflight fails with four Gate A and five Gate B errors (AF`/ARCH_FREEZE_DEFERRED_FINDINGS.md:305`).
  - The listed causes are certification records, status wording, pin order and one mode mismatch. None is a failed audit check at M3.
  - The criterion asks for a gate run and acceptance, not for this preflight, so DF-307 does not defeat it.
  - It does bar any claim that the ENT-AUDIT-X closure package validates cleanly. The Operator accepted it as a residual to repair after CLOSED (OD`/OD-AF-124-TWO-RESIDUALS-AND-CLOSED-UPHELD-AF686CD4-2027-01-01.md:34`).
- **DF-308.** No audit run exists at the publication revision `1d6173e6` (`ARCH_FREEZE_DEFERRED_FINDINGS.md:306`).
  - The criterion names the closure SHA, which is M3, and the runs are there.
  - The only difference outside `docs/` is one field of the audit baseline file (W8`/AFS_W8_08_N13_TERMINAL_VERIFICATION.md:55`).
  - This verdict therefore says nothing about a run at `1d6173e6`.
- **DF-305.** Six FRZ-EVOL rows (01, 06, 07, 08, 09, 10) keep `SCOPED`, although the specification says that label is never final (OD-AF-124 `:22, :35`).
  - The criterion does not require unrestricted rows.
  - The acceptance of EVOL-X is scoped and must not be quoted as unrestricted.

### Limits of Verdict 2

1. Acceptance is PASS_SCOPED. The auditor ran no test and attests integrity and consistency, not reproduction (audit report `:28-33, :75-76`).
2. The closed evidence bundle is FULL mode. The certifying run's FREEZE stage has no evidence manifest and is not in git. The "FREEZE evidence bundle" wording is met by OD-AF-119 point 1, not literally (audit report `:92-93`). For run 52692153793, git holds a digest only; the report is on GitHub (`AFS_W8_03_INDEPENDENT_AUDIT.md:64`).
3. The evidence comes from several runs, not one broad run. The `evol_x` suite did not run at exact M3, and tests that read documents saw a later `docs/` state (`AFS_W6_13_M3_SUITE_RUNS_G9.md:10-11`).
4. The bundle does not exercise 60 FRZ criteria in six families (audit report `:95`).
5. Independence is limited. The auditor session was launched and briefed by the implementer session (audit report `:97-99`), and the W8-03 auditor is of the same model family and campaign-commissioned (`AFS_W8_03_INDEPENDENT_AUDIT.md:138`).
6. The EVOL-X closure did not review the product-wide delta and did not repeat its original audit (`AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md:126`).
7. The ENT-AUDIT-X closure row keeps HIST-85 at FAIL (25/34), waived and not met (same file, `:127`).

**Open work, not needed for this criterion.** DF-305, DF-307 and DF-308 are deferred until after CLOSED. Repair belongs to ARCH-FREEZE, with the ENT-AUDIT-X and EVOL-X owners. New certification or closure rows, and consent for any run, belong to the Operator.

## What could not be checked

- GitHub run pages, job logs, JUnit artefacts and the FREEZE report itself.
- Ancestry and diff claims, which are quoted from records because no git command was available.
- Operator answers: OD-AF-112 and OD-AF-124 are transcriptions of chats that are not in git (`:13` of each).
- The originals of OD-AF-109 and the EDER-D-0070 audit. OD-AF-119 was read only in part.
- Test files were read at the worktree head, not at M3.

## Effect

This record changes no status, register, checklist row or finding. Recording the disposition of A3-004 and A3-030 belongs to ARCH-FREEZE or the Operator. It is not a G6 pass, a certification, or a statement on ARCH-FREEZE closure. Any use of either verdict must carry its limits.

DONE: ECS-X-M3V.
