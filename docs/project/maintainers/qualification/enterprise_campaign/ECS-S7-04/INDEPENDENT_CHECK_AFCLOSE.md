# ECS-X-AFCV: independent check of ECS-S7-04, ECS-S5-32 and ECS-S3-09 after the ARCH-FREEZE closure

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`

**Nature of this review.** This is an advisory, read-only review by an AI session that did not write the files. It is not an external audit, a G6 result or a C4 review pass. It changes no status. I ran no tests, gates, scripts or git commands. Every test result below is quoted from a record.

**Revision.** Worktree `D:\Projekty\_wt\intergrax\ec-integration`, requested head `738919d2be600cd283d059cf9716811f87e4a125`. The branch moved during the review. The reflog shows one later commit, `586dc375656215777551202b349f49900d2258f6` ("record the independent delta check of FIXW and FIXX"). I cannot run `git diff`, so I could not prove that the files I read last are byte-identical to `738919d2`.

**Path shorthand**
- `Q/` = `D:\Projekty\_wt\intergrax\ec-integration\docs\project\maintainers\qualification\`
- `EC/` = `Q/enterprise_campaign/`
- `AF/` = `Q/arch_freeze_program/`
- M3 = `af686cd497310f2133eae49caac86428a2a77546`

## 1. Verdicts

| File set | Verdict | Main reason |
|---|---|---|
| ECS-S7-04 | CONFIRMED WITH CORRECTIONS | The 0 / 5 / 12 counts hold. Blockers lack owner and revision, and two blocked rows omit existing M3 evidence. |
| ECS-S5-32 | CONFIRMED WITH CORRECTIONS | Nothing is overclaimed. The dossier misses the strongest replay evidence, a run on a checkout of exactly M3. |
| ECS-S3-09 | CONFIRMED WITH CORRECTIONS | All 13 verdict labels hold. The stated reasons for A4-011, A7-034 and A3-030 need correction. |

**OPD-14: the D-5 pin set meets it, scoped** (section 4). This clears the pin blocker of A6-004 only.

**Operator questions:** none of the four must go to the Operator as worded. Question 1 leaves an item-specific choice open, but only if the campaign wants to close those findings as accepted limitations instead of meeting their criteria.

## 2. Findings

Format: severity | path:line | defect | failure scenario | proposed correction.

1. **MEDIUM** | `EC/ECS-S7-04/build_binding_table.py:28`, `EC/ECS-S7-04/BINDING_TABLE.md:240-247, 268, 278, 324`
   - **Defect:** blockers carry only `task`, `missing` and `clears`. Specification line 133 requires the missing input, its owner, the revision and what unblocks it. Six of the eight surface blockers give the task as "none", in whole or in part.
   - **Failure scenario:** the 12 rows do not qualify as exact blockers, so the "or an exact blocker" branch of the acceptance text is not met. Nobody is accountable for the missing result.
   - **Correction:** add required `owner` and `revision` fields and make the builder reject a blocker without them. `EC/ECS-S5-31/REQUALIFICATION_BINDINGS.json` already holds `owner`, `revision` and `unblocking_input`; update those values to M3.

2. **MEDIUM** | `EC/ECS-S5-32/CAMPAIGN_C_DOSSIER.md:76-77`
   - **Defect:** the dossier cites run 52233897973 and a local run at `ef79ae44`, but not run 52758776104. That run checked out exactly M3 and passed a "Verify HEAD equals qualification SHA" step (`AF/w7_records/AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md:14, 20`). Its digest shows the PRD-07 files green: P2-C admission 7/7 and P2 strict end-to-end 16/16 (`AF/w7_records/AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json:2656-2665, 2676-2685`).
   - **Failure scenario:** the independent verdict on A3-004 part 2 is taken on weaker evidence, or an unnecessary replay or Operator question is raised.
   - **Correction:** cite this run for FRZ-PRD-07. State its limits: overall conclusion red, one unrelated `prod_q` node failed, results at file level.

3. **MEDIUM** | `EC/ECS-S5-32/CAMPAIGN_C_DOSSIER.md:76`, relying on `AF/w7_records/AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md:281`
   - **Defect:** the dossier repeats "cited tests green in CI" for all three rows. PRD-07 cites `tests/qualification/prod_q` nodes. `AF/w7_records/AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md:258` says full CI runs `tests/unit` and gates, not those suites. The same carry record marks PRD-05 and PRD-10 PENDING because their `prod_q` run was not repeated at M3 (lines 279, 283).
   - **Failure scenario:** run 52233897973 is accepted as the PRD-07 replay although it did not execute its main tests.
   - **Correction:** limit run 52233897973 to BND-01, BND-05 and the PRD-07 unit node. Use run 52758776104 for the PRD-07 qualification nodes.

4. **MEDIUM** | `EC/ECS-S7-04/BINDING_TABLE.md:229`
   - **Defect:** the ENT-AUDIT-X row does not mention its AFS-W6-13 row 8 ruling, CLOSED at M3 with FULL 91/91 (`AF/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md:127`). The same kind of ruling makes five other surfaces BOUND_SCOPED, and the SKILL-X and PDC-X blockers do mention theirs.
   - **Failure scenario:** the table applies one rule in two ways, and a reader cannot see why.
   - **Correction:** keep BLOCKED, because PT-Q12 is its mapped node and has no M3 result. Add the row 8 ruling, waiver R-W6-08, the standing HIST-85 FAIL (25/34) and the reason it does not bind.

5. **MEDIUM** | `EC/ECS-S7-04/BINDING_TABLE.md:324`
   - **Defect:** the PT-Q12 blocker does not say that family suites ran at exactly M3 in run 52758776104: `config_x` 181/181, `control_planes` 79/79, `governance` 47/47, `ent_audit_x` 116 passed and 98 skipped (`AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md:51, 60, 61, 65`). The PT-Q06 blocker does disclose the matching fact.
   - **Failure scenario:** suites are rerun when only a binding record is missing. EC may not rerun a PT-Q gate (specification line 1107).
   - **Correction:** name the run and narrow the missing input to "an independent record that binds this run to AFS-W6-07 and confirms suite coverage".

6. **MEDIUM** | `EC/ECS-S3-09/ARCH_FREEZE_CLOSURE_IMPACT.md:24`
   - **Defect:** the A4-011 row says the document names no layer-boundary owner and omits two reviews.
     - `AF/w7_records/AFS_W7_05_P96_DOC02_AUTHORITY_REVIEW_RECORD.md:52, 57-94` rates A4-011 "RESOLVED AT THE CANDIDATE" (`9d91c812`). It quotes `PLATFORM_FOUNDATION.md:308` as the "single authoritative statement of the layer rules".
     - `AF/w7_records/AFS_W7_08_BND_ROW_RECORD_M3PPPP.md:30` says "A4-011 fixed".
     - OD-AF-35 O1 (line 46) names A4-011 itself, not only DOC-02 and DOC-04.
   - **Failure scenario:** ownership work that is already settled is ordered again.
   - **Correction:** keep PARTLY. Record the ownership and cross-link parts as met. What remains is that the document does not state what EBH-3/4 certified with exact SHAs, and the TL-FIX-A plan block still reads `PLANNED` although an executable gate exists (`PLATFORM_FOUNDATION.md:352`). Both reviews predate M3.

7. **MEDIUM** | `EC/ECS-S3-09/ARCH_FREEZE_CLOSURE_IMPACT.md:31`
   - **Defect:** the A7-034 row reads as if applying the recorded assessment would finish part (b). The assessment itself says five rows "stay UNRATED": D-0177, D-0179, D-0204, D-0393 and D-0518 (`AF/eder_triage/EDER_AGENT_FOLLOWUP_RECORD_AFS_W2_03_P30.md:58-60`). D-0393 may need an Operator HIGH rating.
   - **Failure scenario:** the ratings are applied, the row is called settled, and five rows still have no rating.
   - **Correction:** list what is missing. Four rows are assessed but not applied there (D-0079, D-0178, D-0428, N-0002). Five rows need new evidence before a rating is possible. Explain separately how D-0206, D-0236 and D-0459 reached their current state.

8. **LOW** | `EC/ECS-S3-09/ARCH_FREEZE_CLOSURE_IMPACT.md:35, 51`
   - **Defect:** the A3-030 row says no record states whether M3 is the closure SHA. `Q/ARCH_FREEZE_SHA_LADDER.md:75` makes `FREEZE_CERTIFICATION_SHA`, which equals M3, the single consumer SHA for L3 FREEZE and ECAP section 2.C.
   - **Failure scenario:** an Operator question is asked that the ladder already answers.
   - **Correction:** cite the ladder and remove the question. Also cite the independent FREEZE verdict at M3 (`AF/w7_records/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md:61-76`).

9. **LOW** | `EC/ECS-S3-09/ARCH_FREEZE_CLOSURE_IMPACT.md:48-50`
   - **Defect:** "no record read here applies it to these findings" is imprecise. Register row EDER-F-0187 has `origin.id` EQOA-A7-008, so the delegated row does concern the finding.
   - **Failure scenario:** the exception is rejected for the wrong reason.
   - **Correction:** say that the row is linked, but the acceptance is not item-specific and is not a closure (section 6, question 1).

10. **LOW** | `EC/ECS-S7-04/BINDING_TABLE.md:241-246`
    - **Defect:** the "clears" texts offer "an Operator or EC decision that the accepted FRZ rows equal the surface". OPD-07 says the opposite: "Do not treat acceptance of an FRZ row as acceptance of the whole surface" (`EC/OPERATOR_DECISIONS_2026-12-14.md:30`).
    - **Failure scenario:** an EC session clears a surface against a recorded Operator decision.
    - **Correction:** remove "or EC" from these options and state that the option would need an Operator decision replacing OPD-07.

11. **LOW** | `EC/ECS-S7-04/BINDING_TABLE.md:244`
    - **Defect:** the COMPAT-X blocker omits that its suite has one unexplained red node at M3, 332/333, recorded as DF-292 and outside OD-AF-107 (`AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md:54, 104-106`).
    - **Failure scenario:** the surface is cleared by mapping FRZ rows while a red node goes unseen.
    - **Correction:** add DF-292 to the missing input.

12. **LOW** | `EC/ECS-S7-04/BINDING_TABLE.md:256-258`
    - **Defect:** OD-AF-109 point 2 recognises AI reviewer independence for W6-13 rows 1-3 and 6-10, not for row 4 (DUP-X). The limits do not say so.
    - **Failure scenario:** DUP-X is read as having the same accepted independence as the other four scoped surfaces.
    - **Correction:** add this limit to the DUP-X binding.

13. **LOW** | `EC/ECS-S5-32/CAMPAIGN_C_DOSSIER.md:18, 98`
    - **Defect:** line 18 gives independent verification as "(none yet)", but `EC/ECS-S5-32/INDEPENDENT_VERIFICATION.md` verified an earlier revision (`8bd8336135cf...`). Line 98 still says "M3 NOT SET" for COMPAT-X, which contradicts lines 17 and 74.
    - **Failure scenario:** a reader takes M3 as missing, or the earlier negative closure verdict as absent.
    - **Correction:** name the earlier verification and its revision, and refresh the COMPAT-X text.

## 3. ECS-S7-04 by row

The claimed counts match `BINDING_TABLE.json:199-208` (17 surfaces, 0 full, 5 scoped, 12 blocked). No row needs a different state. All five scoped bindings are AFS-W6-13 closure rulings at M3, not PT-Q verdicts, and the table says so.

| Surface | Claimed | Check |
|---|---|---|
| TOOL-LIFE-X | Scoped | Confirmed (W6-13 row 2, CLOSED) |
| DIST-SCALE-X | Scoped | Confirmed (row 3, only the envelope that needs no database, 184 passed) |
| MCP-SERVER-X | Scoped | Confirmed (row 9, CLOSED, 183 passed) |
| DUP-X | Scoped | Confirmed (row 4, CONFIRMED, 44 tests); see finding 12 |
| ROADMAP-REPLAY-X | Scoped | Confirmed (row 6, CLOSED with residual, 397/397) |
| STATE-X, TRACE-X | Blocked | Confirmed. The verdict is at `5cc82183b0`; M3 test runs exist but no M3 verdict was found. |
| TENANT-X | Blocked | Confirmed. The PT-Q07 verdict is at `00234f0a3b`. FRZ-TEN row carries at M3 exist but are not a surface verdict under OPD-07. |
| CONFIG-X, GOV-X, CTRL-X | Blocked | Confirmed; see findings 5 and 10 |
| ENT-AUDIT-X | Blocked | Confirmed; see findings 4 and 5 |
| COMPAT-X | Blocked | Confirmed; see finding 11 |
| EBH-5/6/7 | Blocked | Confirmed. EBH-7 alone has a PASS at M3; EBH-5 and EBH-6 have no surface task. |
| SKILL-X, PDC-X | Blocked | Confirmed. Each has a W6-13 closure row but no PT-Q node; the table discloses this. |
| IIAC | Blocked | Confirmed. No record found states an IIAC surface requalification result. |

The acceptance text is not met today: no surface has a full PT-Q result bound to M3, and the blockers are not exact until finding 1 is fixed.

## 4. ECS-S5-32

**FRZ-BND-01, FRZ-BND-05 and FRZ-PRD-07 against OPD-15.** PARTLY is the right state until an independent verdict on ECS-S5-28 part 2 exists. The evidence is stronger than the dossier shows:

| Row | Replay evidence | Gap |
|---|---|---|
| FRZ-BND-01 | Run 52233897973 at `924360fe`, recorded as equal to M3 outside `docs/` | Not a checkout of M3 itself |
| FRZ-BND-05 | Same run, including the provider-switch gate and its negative control | Same |
| FRZ-PRD-07 | Run 52758776104 on a checkout of exactly M3: 7/7 and 16/16 | File-level results; red overall conclusion |

OPD-15 asks for "a clean replay on the integrated ARCH-FREEZE revision". The word "targeted" comes from the A3-004 disposition record (`EC/ECS-S5-28/A3_004_DISPOSITION_RECORD.md:38`), not from OPD-15.

**My verdict on OPD-14: MET, scoped.** OPD-14 says "First requalify, then promote again" and fixes that order. The recorded sequence follows it:

1. A fresh certifying run at exactly M3 on a clean tree, 2026-12-31 16:29 to 18:35 UTC: exit 0, 11/11 stages, FULL 91/91, digest `81c2635e...d7ab` (`AF/w8_records/AFS_W8_02_CERTIFYING_RUN_RECORD.md:20-28`).
2. A separate audit, then a separate certification, both PASS_SCOPED (same record, lines 134-141).
3. Delegation and signature on 2027-01-01 at 00:52:55+01:00 (`Q/iiac_evidence/ENT-AUDIT-X/operator_decisions/OD_ENT_01_AFS_W8_02.json`).
4. Promotion with the accepted baseline equal to M3.
5. AFS-W8-03 re-computed the digests, the order and the baseline.

The new pin equals the digest in the decision request, now with a new accepted baseline. This matches option 2 followed by option 1, which that request recommended.

Limits of this verdict:
- Neither the auditor nor the certifier reran a test, and findings F-W802-001 to 008 are open.
- The signature is by a delegate, on an Operator line that an agent session transcribed.
- M3 was pinned by delegation.
- This does not disposition A6-004 by itself. The criterion-level mapping in part (b) is still not established (`EC/ECS-S5-29/A6_004_DISPOSITION_RECORD.md:24, 28-32`).

Campaign C therefore stays open: 2/2 findings dispositioned is still not met.

## 5. ECS-S3-09 by row

| Finding | Claimed | Check |
|---|---|---|
| A4-011 | PARTLY | Confirmed, reasons to correct (finding 6) |
| A7-023 | PARTLY | Confirmed. The register row is CLOSED_VERIFIED, but its condition also asks for the M3 audit and its audit binding still reads `PENDING_FREEZE_AUDIT`. AFS-W8-03 C16 covers the 1073-row register in general; I found no specific owner-assignment audit. |
| A7-034 | PARTLY | Confirmed, reasons to correct (finding 7). The register has 10 UNRATED rows. |
| A3-002 | PARTLY | Confirmed. The matrix header still has the old baseline `a0624e28...`. The gap text and SHA cells of the promoted rows are also stale. |
| A7-035 | PARTLY | Confirmed from the delegated ruling (line 495: "snapshot registers not individually closed") |
| A3-014 | PARTLY | Not contradicted. I also found no independent review of the COMPAT-X and STATE-X counters at M3. |
| A3-030 | PARTLY | Confirmed. The SHA question is settled (finding 8). What remains is an independent verdict that the scoped ENT-AUDIT-X acceptance and the EVOL-X closure satisfy this finding. |
| A7-008, A7-010, A7-014, A7-015, A7-018 | STILL BLOCKED | Confirmed. Only delegated exceptions were found. I read the full register row for A7-008 only. |
| A6-001 | STILL BLOCKED | Confirmed. The node ledger still describes A6-006 as partly open, without independent review. |

## 6. The four questions

**1. Does the delegated exception of 2026-12-18 count as the D-2 decision for A7-008/010/014/015/018, A4-011 and A7-035? No.**
- The rulings file says its two Operator lines "are not a row-specific acceptance" and that the exception "is not a closure". Each row keeps its own closure condition (`Q/enterprise_debt_register/OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md:9-14, 18, 24`).
- It says a row becomes item-specific only by the Operator's merge of its PR. I could not verify who merged it.
- OPD-04 asks for "a closing criterion" for each gap, not a general acceptance.
- There is a precedent. An ARCH-FREEZE reviewer rejected the same kind of delegation for EDER-D-0296 as "non-row-specific" (`AF/w7_records/AFS_W7_05_M3_REAUDIT_evidence/W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md:14`). That row was later ruled by name in OD-AF-47 (line 100).
- **Already answered?** Yes, as worded: existing records show that it does not count.
- **Recommendation:** do not count it. Meet the criteria for the five A7 gaps. If the campaign prefers accepted limitations, put one item-specific D-2 question that lists each finding, its owner and its reopening condition. A4-011 has its own ruling on split ownership and needs only document facts. A7-035 needs the snapshot registers regenerated or retired at M3.

**2. Is M3 the closure SHA for A3-030? Yes.**
- The ladder makes the freeze certification SHA, equal to M3, the single consumer SHA for L3 FREEZE and ECAP section 2.C (line 75). The accepted baseline is also M3. Commit `1d6173e6...` is the closure publication, a separate rung (line 73).
- FULL and FREEZE both ran at M3.
- **Already answered?** Yes. No Operator question is needed.
- **Recommendation:** use M3 and disclose DF-307 and DF-308. The finding still needs its own independent verdict.

**3. Do CI run 52233897973 and the carried review count as the OPD-15 clean replay? Only in part.**
- They are reasonable evidence for BND-01 and BND-05. The tree is recorded as equal to M3 outside documentation, and a separate review exists.
- They are not enough for PRD-07 (finding 3). Run 52758776104 fills that gap at exactly M3.
- **Already answered?** No record says so explicitly. It is a question of evidence within the OPD-15 wording, not a reserved decision, so no Operator question is needed.
- **Recommendation:** let the independent ECS-S5-28 part 2 verdict judge both runs together. If that reviewer wants a checkout of M3 itself for the BND rows, a targeted run of their few test files is the smallest remedy.

**4. Does the OD-AF-112 point 8 promotion satisfy OPD-15? Only the promotion half.**
- Point 8 allows PASS for rows closed by independent verdicts, and `AF/w7_records/AFS_W7_21_PROMOTION_MAP_M3.md:15, 19, 71` applies it to the three rows.
- It does not mention OPD-15, waive the replay or name a SHA (OD-AF-112 line 27).
- The order is acceptable if the replay in question 3 is accepted: run 52758776104 finished on 2026-12-30, before the decision of 2026-12-31.
- **Already answered?** Yes for the promotion. The replay condition depends on question 3. No Operator question is needed.
- **Recommendation:** record the promotion as done, and close part 2 only with the independent replay verdict.

## 7. What I did not read or verify

- **Git state:** the difference between `738919d2` and `586dc375`, and who merged PR #2174 or any other PR.
- **Raw evidence:** CI logs, JUnit files, GitHub artifacts and the FREEZE report. I used only the committed records and digests.
- **Decisions:** OD-AF-111, 119, 122, 124 and 126 were not opened, or only searched. OD-AF-35, 47, 118, 121, 123 and 125 were read in extracts. In the decision register I read only the OD-AF-16b rows.
- **Closure records:** AFS-W8-01, 05, 06 and 08. Of `held_path_freeze.v1.json` I checked only its phase (`FREEZE_HOLD`).
- **Register:** full rows only for EDER-F-0187 and EDER-F-0202. For EDER-F-0120, 0189, 0193, 0194, 0197 and 0214 I read only their lines in the rulings file, and I did not read all of that file. I did not check the 25 HIGH ratings one by one, nor `severity_rating_log.jsonl`.
- **ECS-S3-09 inputs:** the full accounting rows and the blocker text in `W4_*.jsonl`. I took the "unblocking input required" column from the impact record. I did not open `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md`.
- **Generated JSON:** `CAMPAIGN_C_DOSSIER.json` was not compared with its Markdown. In `BINDING_TABLE.json` I checked only the counts and run references.
- **S7-04 changed-file lists:** totals checked against `EVIDENCE.md`, not the mapping of each file to a surface, nor the figure of 581 differing product files.
- **AFS-W6-07 coverage record and the EBH-7 B6 verdict record:** not opened; I relied on the quotes in the binding table.
- **Absence claims:** "none found" means no match in the records I searched, not proof that no record exists.

DONE: reviewed 738919d2be600cd283d059cf9716811f87e4a125
