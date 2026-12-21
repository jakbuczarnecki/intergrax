# AFS-W7-10: independent review of the prepared closures of EDER-D-0010 and EDER-D-0218 at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

Date: 2026-12-21. Reviewer: agent `a2026b04f4ffb9a84` (read-only reviewer for this item; it wrote none of the reviewed text and changed no tracked file). It is the same reviewer that wrote `EDER_CLOSURE_REVIEW_AT_M3.md`; it is not the auditor of the verdict (agent `a82d388d1645469e7`), not the dossier author (`a5535b56876d78d6c`), not the record author (`ae55836ae472c901e`) and not the closing session (`acc2ae242f84a5679`).

Subject: commit `7e593851d8f7b99a99ea056ad3ccc38fa7c622dc`, read only. M3 = `026479a835588a281517cf302e390e6770b725bc` (FCS, locked in `ARCH_FREEZE_SHA_LADDER.md`, OD-AF-46).

## Verdicts

| Row | Verdict |
|---|---|
| EDER-D-0010 | CLOSABLE WITH CORRECTIONS (C1 to C6 below) |
| EDER-D-0218 | CLOSABLE WITH CORRECTIONS (C1, C2, C4, C6 below) |

Neither row is closable exactly as prepared. Both are closable once the listed text is applied. Nothing in the evidence is missing.

## What I read

- `w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md`, including the new section "Independent auditor" (l.57-64).
- `w7_records/AFS_W7_04_evidence/PT_VBN_INDEPENDENT_VERDICT_M3.md`: 5944 bytes, sha256 `0318be98d182600ad7aba189bdd17f5e380b850769316f6542bd6dcbb3fe1bb2`. I recomputed both from the commit; they equal the record.
- `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md` l.24 and l.66.
- `AFS_W7_10_EDER_CLOSURE_AT_M3.md`, sections for D-0010, D-0218 and "Prepared closures of D-0010 and D-0218".
- Schema, checker and resolver: `register_schema.json`, `check_enterprise_debt_register.py`, `enterprise_campaign/ECS-S3-13/derive_audit_refs.py`, tests `test_ecs_s3_13_audit_refs.py` and `test_ecs_s3_15_disposition.py`.
- Specification rules Q2 and the AFS-W7-04 task; the acceptance matrix row of FRZ-RPL-01 and the final closure runbook.
- Earlier audit records for the distinctness comparison: `audits/PT_Q02_W4_01_AUDIT_35fbfa7ff.md` and `w7_records/AFS_W7_03_ECAP_2C_VERDICT_RECORD.md`.

## Conditions quoted

EDER-D-0010: "Closes only when AFS-W7-04 produces the closing evidence for this row (P28: assigned to AFS-W7-04 (W204:93,122); closing evidence is a later independent run) or an ACCEPTED-RESIDUAL disposition backed by a residual qualification record produced in AFS-W7-04. Prior condition: Independent acceptance of ECAP 2.1-2.7 (FRZ-RPL-01..04) at FREEZE_SHA is committed (T-B7-VBN-INDEPENDENT-ACCEPT) with auditor and SHA."

EDER-D-0218: "Closes when the AFS-W7-04 independent verdict records PASS for the VBN replay re-verification at FREEZE_CERTIFICATION_SHA."

Both rows have `needs_independent_audit` = yes, so the schema requires `independent_audit_ref` for CLOSED, plus `closure_evidence`, `closed_at_sha`, `closed_by`, `reviewed_by` with `reviewed_by` different from `closed_by`.

## Check 1: auditor independence from facts

Facts the record states: auditor agent `a82d388d1645469e7`, type `igx-reviewer` (read-only, no shell), dispatched 2026-12-21T18:12:15Z; it wrote neither the dossier nor the record; nothing further is claimed; no Operator ruling on independence is recorded. These are checkable statements and the record claims no more. That is the right way to state it.

Against the rows: the wording of both rows asks for "independent" and, for D-0010, "with auditor and SHA". The auditor is named and the SHA is given, so the wording is met.

Against the specification: Q2 asks that the audit is by a party independent of the producer of the audited change and that the four audit results (PT-Q02, ECAP-2C, PT-VBN, W8-INDEP-CONFIRM) are distinct from each other. What the record shows by identifier:
- Distinct from the dossier author and the record author: shown.
- Distinct from the PT-Q02 auditor: shown by comparison, because the PT-Q02 audit record names agent `ab6965cbd4c4153ae`, which differs from `a82d388d1645469e7`. The prepared text does not state this.
- Distinct from the ECAP-2C auditor: not shown. The ECAP-2C record says only "independent read-only igx-reviewer (not a producer of the evidence)" and carries no identifier.
- Distinct from W8-INDEP-CONFIRM: not testable yet, since AFS-W8-03 has not run.
- Distinct from the executor and signer of the audited runs: not stated in the record.

Conclusion: the independence needed for the row wording is established from facts; full Q2 distinctness is only partly shown. The closing text must say exactly that and must not say "Q2 met" or "independent" without the basis. The superseded M3' record did claim Q2 distinctness ("distinct from ECAP-2C, PT-Q02 and W8") without an identifier; that sentence must not be carried over to M3. See C3. I do not require an Operator ruling for these two rows: they cite no doubtful auditor. This differs from D-0569, where the B6 auditor's independence was in question.

## Check 2: `independent_audit_ref` and binding as the tooling enforces them

What the schema enforces: for CLOSED with audit need yes, `independent_audit_ref` must be present. Any string passes the checker. The binding is not schema-enforced.

What the resolver does with it (`derive_audit_refs.py`, reporting only, exit status unchanged): a ref without binding is `REF_WITHOUT_BINDING`; a binding whose `audit_campaign` is `ARCH-FREEZE` is always `FREEZE_BLOCKER`; any other campaign is `RESOLVED` only if the file named by `existing_audit_ref` has a line matching "Evidence pin" or "Source SHA" that contains a 40-character SHA, else `MISSING_REF_BLOCKER`.

The prepared form is a bare path as the ref and a binding "audit node PT-VBN ... existing_audit_ref as above". I dry-ran it in a scratch worktree (never committed):
- With `audit_campaign` ARCH-FREEZE, as the placeholder of D-0010 has: both rows resolve to `FREEZE_BLOCKER`. A closed row would be reported as a freeze blocker.
- With another campaign and the record unchanged: both rows resolve to `MISSING_REF_BLOCKER` ("audit file missing or names no exact revision"), because the record has no "Source SHA" or "Evidence pin" line.
- With the corrections C1 and C2: both rows resolve to `RESOLVED` at M3.

The 109 precedent closures that kept the BOUND placeholder (`verdict=PENDING_FREEZE_AUDIT`) remain unresolved by design; these two rows must not copy that form, because their audit exists.

## Check 3: the BLOCKER line against closing D-0010

Gap register l.24 now ends: "BLOCKER until T-B7-VBN-INDEPENDENT-ACCEPT @ FREEZE_SHA 2026-12-21 (AFS-W7-10): an independent PT-VBN verdict at M3 ... records 2.1-2.7 PASS ...; this line changes neither the BLOCKER status nor any FRZ-RPL status, and FRZ-RPL-01..04 are not promoted by it." l.66 says the status of the row is unchanged.

Does it contradict closing D-0010? Not in substance: the row D-0010 closes the obligation "independent acceptance committed"; the promotion of FRZ-RPL-01..04 is a separate task (T-B7-PROMOTE-RPL, AFS-W7-18), which the runbook allows only after this acceptance. The register row and the gap-register line therefore describe two different obligations. In the wording, however, the line says "BLOCKER until T-B7-VBN-INDEPENDENT-ACCEPT" and in the same sentence says that acceptance exists and the status is unchanged. After D-0218 (that very task) is closed, a reader gets a blocker that waits for something already done. See C5: the line must say what keeps the BLOCKER (the pending promotion), not leave it pointing at the accepted task.

## Check 4: FRZ-RPL-01..04 acceptance

The conditions require the independent acceptance of 2.1-2.7 to be committed, with auditor and SHA (D-0010), and a verdict recording PASS at the certification SHA (D-0218). Neither requires FRZ-RPL-01..04 to be accepted or promoted. The acceptance matrix keeps them OPEN and the verdict says so; the runbook places promotion after this acceptance and forbids promotion from other evidence alone. So the closure waits for nothing that is missing. One naming point: D-0010 says "ECAP 2.1-2.7" where the record and the gap register say VBN sections 2.1-2.7; I read this as the same sections (the matrix and the register row both bind them to FRZ-RPL-01..04) and the closing text should use "VBN 2.1-2.7" with the row's phrase quoted.

D-0218 literal condition: the verdict is 7/7 PASS at M3, M3 = FREEZE_CERTIFICATION_SHA in the ladder (locked, OD-AF-46). The earlier claim that the ladder named M3' was withdrawn by the proposal and I confirm the ladder lines for FCS and M3 both read `026479a8...` and LOCKED. Condition met.

## Check 5: limits in the closing text

Known limits: the pt_v03 result (run 50854175555) and the "ci full" run (50854742120) reached the auditor through the brief, and the auditor wrote it could not open pt_v03 cases; the digests were added later by the record author; the 48/17/4 concern split was not recounted; the 39 older SQLite rows were searched for `ADD COLUMN` only; the SQLite PASS excludes multi-process use and the 14400 s soak; the `lab()` fallback and the two INTERNAL overlay rows are recorded gaps.

The prepared D-0010 text keeps: FRZ-RPL open, brief inputs, 48/17/4 and 39 rows. It omits the multi-process and soak exclusion and the "ci full" statement (the record says its gate-marked tests were not separately run). The prepared D-0218 text keeps no limit at all. See C4.

Independent re-check of the inputs at M3 (from my first review, same pins): runs 50854175555, 50854742120, 50854181566 and 50854187977 succeeded at M3; the pt_v03 digests equal those in the record; ENT-AUDIT FREEZE and FULL report PASS with 0 findings; the semantic VBN modules plus three EBH-5 test files gave 86 passed with the extras installed. I did not recount 48/17/4 and did not review the 39 older SQLite rows store by store.

## Dry run

Scratch worktree only, never committed: the register and the partial inventory at 7e593851d8 plus the corrected edits for both rows, and the one "Source SHA" line in the record.
- `check_enterprise_debt_register`: "OK: enterprise debt register check".
- Counters: UNDISPOSED 1 (TRIAGE_PENDING, D-0569), partial 1, `freeze_ready` false (unchanged by these rows).
- `derive_audit_refs`: both rows `RESOLVED` at M3 with the corrections; `FREEZE_BLOCKER` or `MISSING_REF_BLOCKER` without them.
- `test_ecs_s3_13_audit_refs.py` and `test_ecs_s3_15_disposition.py`: 24 passed.
- The record must carry the SHA line; the other 60-odd rows with refs and no binding are unaffected.

## Corrections (exact text)

C1. Both rows: `independent_audit_ref` = `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md@026479a835588a281517cf302e390e6770b725bc`. `independent_audit_binding` = `{"audit_node_id": "PT-VBN", "audit_campaign": "AFS-W7-04", "existing_audit_ref": "docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md", "historical_verdict": "PASS", "re_audit_required_on_freeze_sha": false, "binding_basis": "Independent PT-VBN verdict at M3 = FREEZE_CERTIFICATION_SHA (AFS-W7-04); verdict text AFS_W7_04_evidence/PT_VBN_INDEPENDENT_VERDICT_M3.md sha256 0318be98d182600ad7aba189bdd17f5e380b850769316f6542bd6dcbb3fe1bb2"}`. The campaign must not be `ARCH-FREEZE`, otherwise the resolver reports a freeze blocker for a closed row.

C2. In `AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md`, add before the "Specification:" line: "Source SHA: `026479a835588a281517cf302e390e6770b725bc`". Without it the resolver cannot bind the ref to a revision.

C3. In the section "Independent auditor" of the record, keep the existing facts and append: "Comparison with other audit results by identifier: the PT-Q02 auditor (`audits/PT_Q02_W4_01_AUDIT_35fbfa7ff.md`) is agent `ab6965cbd4c4153ae`, a different agent. The ECAP-2C record names its auditor without an identifier, so distinctness from it is not shown here. W8-INDEP-CONFIRM has not run. This record does not claim Q2 as met and does not state the relation of the auditor to the executors of the audited runs." In the D-0010 `closure_evidence`, replace "the dossier author, the record author and the auditor are three different agents" by: "the auditor (agent a82d388d1645469e7, igx-reviewer, read-only, no shell) wrote neither the dossier (agent a5535b56876d78d6c) nor the record (agent ae55836ae472c901e); no Operator ruling on independence exists; distinctness from the ECAP-2C and W8 auditors is not shown".

C4. D-0010 `closure_evidence`, add after the 48/17/4 sentence: "the SQLite PASS does not cover multi-process use or the 14400 s soak; the 'ci full' run 50854742120 was taken from the brief and its gate-marked tests were not separately run for the record; recorded gaps (`lab()` fallback, two INTERNAL overlay rows with promise YES) are non-blocking by OD-AF-26". D-0218 `closure_evidence`, append: "The verdict is 7/7 PASS at M3. It relies on pt_v03 results that reached the auditor through the brief (digests in the record); FRZ-RPL-01..04 stay OPEN and are not promoted by this closure; the 48/17/4 split was not recounted."

C5. Gap register l.24, replace the end of the last cell from "BLOCKER until **T-B7-VBN-INDEPENDENT-ACCEPT** @ FREEZE_SHA 2026-12-21 (AFS-W7-10): ..." by: "T-B7-VBN-INDEPENDENT-ACCEPT is satisfied at M3 (2026-12-21, AFS-W7-10) by the independent PT-VBN verdict (7/7 PASS, [record](arch_freeze_program/w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md)); the BLOCKER status of this row is kept until the FRZ-RPL-01..04 promotion (T-B7-PROMOTE-RPL, AFS-W7-18), which this line does not perform." In l.66 replace the last sentence by: "The independent acceptance exists at M3 (record above); the BLOCKER stays until T-B7-PROMOTE-RPL promotes FRZ-RPL-01..04." No status value changes.

C6. `reviewed_by` of both rows = "Independent review record docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0010_D0218_REVIEW.md (reviewer: agent a2026b04f4ffb9a84; not an author of the proposal or of the audited evidence; not the auditor; verdict for this row: CLOSABLE WITH CORRECTIONS, corrections applied as listed)", and this file must be committed at that path in the same change as the register edits (a `reviewed_by` that names an uncommitted record is not a record). `closed_by` stays the closing session; it differs from `reviewed_by`. Also set `disposition` CLOSED_VERIFIED, `closed_at_sha` M3, and the two `partial_inventory.jsonl` lines to `partial` false.

Expected result after C1 to C6: UNDISPOSED 1 (D-0569), partial 1, checker OK.

## Remarks, not conditions

- The committed copy `PT_VBN_INDEPENDENT_VERDICT_M3.md` is verbatim, which the digest binds. It contains three lines with local absolute paths (a worktree root and an evidence root) and its last line says the verdict record was "still to be published". Redacting would change the digest, so I would keep it verbatim; the Operator may prefer a redacted copy with a recorded digest of both.
- D-0010's title field carries replacement characters (invalid UTF-8 in the stored line). The register edit must keep the other bytes of that line unchanged; the dry run did so by rewriting the two rows only through a decoder that replaces invalid bytes, so the real edit should be done byte-wise for that row.

## What I did not check

- I did not recount the 48/17/4 split nor review the 39 older SQLite rows, and I did not rerun the pt_v03 run itself; I used the committed digests and the run conclusions.
- I did not verify the auditor's dispatch time or that it received only the brief described; the record states it and I take it as stated.
- I did not run broad test suites; the targeted files named above were the only ones run.
- I did not check whether the ECAP-2C auditor identifier exists elsewhere than in the committed records.

DONE: EDER-D-0010 CLOSABLE WITH CORRECTIONS (C1-C6); EDER-D-0218 CLOSABLE WITH CORRECTIONS (C1, C2, C4, C6)
