# AFS-W7-10: confirmation of the applied closures of EDER-D-0010 and EDER-D-0218

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

Date: 2026-12-21. Reviewer: agent `a2026b04f4ffb9a84` (the reviewer of `EDER_D0010_D0218_REVIEW.md`; it is not the auditor, not an author of the proposal or of the audited evidence). Subject: branch `afs-w7-10-eder-vbn` at `9123d690f5df167517116d6b1cd67e215cc211e9`, diff against `origin/development`, read only. This text supersedes C1 of the review where they differ and changes nothing else in it.

## Verdicts

| Row | Verdict |
|---|---|
| EDER-D-0010 | CLOSABLE: C2 to C6 applied as listed; both deviations from C1 accepted; one wording fix to `reviewed_by` (below) |
| EDER-D-0218 | CLOSABLE: same |

## Deviation 1: `audit_campaign` stays `ARCH-FREEZE` (node `ARCH-FREEZE:PT-VBN`) - accepted

My C1 asked for another campaign name only so that the report-only resolver (`derive_audit_refs.py`) would not print FREEZE_BLOCKER. The coordinator is right that this audit belongs to the ARCH-FREEZE campaign and that renaming it to steer a report would misstate a fact. I withdraw that part of C1.
- Checked by dry run (scratch worktree, never committed, branch register and inventory plus deviation 2): both rows resolve to `FREEZE_BLOCKER`; the resolver's exit status and all counts stay report-only; its detail text ("ladder rungs  are NOT SET", empty list) is stale because the ladder has no unset rung, which is a defect of the report text, not of these rows.
- The register checker prints "OK: enterprise debt register check"; counters: UNDISPOSED 1 (D-0569), partial 1.
- `test_ecs_s3_13_audit_refs.py` and `test_ecs_s3_15_disposition.py`: 24 passed. `test_pdc_x_requirements.py`: 12 passed (it only mentions the word as a column name).
- The closure document must keep saying openly that the resolver still prints FREEZE_BLOCKER for both rows; the applied text does.

## Deviation 2: pin the ref to the commit that holds the record - accepted, apply it

`<record>@026479a8...` names a commit that predates the record, so it cannot be opened at that revision; the record was written after M3. My C1 form was wrong on this point (the dry run passed only because the resolver reads the working tree for ARCH-FREEZE bindings and never opens the pin). Required value for both rows:
`docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md@2000d77c189934d12e5a9f42b24d9ed48f21b363`.
Checked: the commit exists, is an ancestor of the branch, holds the record with its "Source SHA: `026479a8...`" line and the C3 comparison text, and the closure record, the review and the verdict text exist there; the branch differs from it in none of these four files. `closure_evidence` already cites the same commit for them, so the ref now agrees with it. The audited SHA M3 stays in `closed_at_sha`, the `closure_evidence` and the binding basis. The dry run with this pin: checker OK, same counters, 24 tests passed.

## `re_audit_required_on_freeze_sha` false with campaign ARCH-FREEZE - acceptable

The flag asks for a new audit at the freeze SHA. This audit was made at M3, which is the FREEZE_CERTIFICATION_SHA (ladder rows FCS and M3 read `026479a8...`, LOCKED, OD-AF-46), so no further audit at that SHA is owed. The generic reopen condition of the rows still applies if the freeze candidate moves (the closing SHA no longer an ancestor), so the false value does not remove that protection.

## Comparison of the applied text with C2 to C6

- C2: the record has "Source SHA: `026479a835588a281517cf302e390e6770b725bc`" - as listed.
- C3: the "Comparison with other audit results by identifier" paragraph is in the record as listed; the D-0010 `closure_evidence` carries the auditor, dossier and record agents, "no Operator ruling on independence exists" and "distinctness from the ECAP-2C and W8 auditors is not shown" - as listed.
- C4: D-0010 has the SQLite multi-process and 14400 s soak exclusion, the "ci full" statement, the recorded gaps; D-0218 has the brief-input limit, FRZ-RPL-01..04 open and not promoted, and the 48/17/4 split not recounted - as listed. The D-0010 text also notes that the row says "ECAP 2.1-2.7" while the record and the gap register mean VBN sections 2.1-2.7, as I advised.
- C5: gap register l.24 and l.66 read as listed (acceptance satisfied at M3; BLOCKER kept until T-B7-PROMOTE-RPL, AFS-W7-18, which the line does not perform); no status value changes.
- C6: `closed_by` differs from `reviewed_by`; `disposition` CLOSED_VERIFIED; `closed_at_sha` M3; both partial-inventory lines `partial` false; the review file is committed in the same change.
- C1 binding: the other fields (`historical_verdict` PASS, verdict digest `0318be98...` in the binding basis) are as listed.

## Wording fix for `reviewed_by` (both rows)

The applied text ends "verdict for this row: CLOSABLE WITH CORRECTIONS, corrections applied as listed". That is untrue for C1. Replace the whole closing parenthesis, from "verdict for this row", by:

"verdict for this row: CLOSABLE WITH CORRECTIONS; corrections C2 to C6 applied as listed; C1 applied with two deviations that the reviewer accepted in the confirmation record docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0010_D0218_REVIEW_CONFIRMATION.md: audit_campaign stays ARCH-FREEZE, and independent_audit_ref is pinned to commit 2000d77c189934d12e5a9f42b24d9ed48f21b363, which holds the record)".

The first part of the string stays as it is ("Independent review record ... EDER_D0010_D0218_REVIEW.md (reviewer: agent a2026b04f4ffb9a84; not an author of the proposal or of the audited evidence; not the auditor; "). Commit this confirmation at the path named above in the same change, and keep the earlier review unedited: the confirmation is the record of the two changes to C1. A `reviewed_by` that names an uncommitted record is not a record.

## What I did not check

I did not rerun pt_v03 or recount 48/17/4 or the 39 older SQLite rows; those limits stand as in the review. I opened no other part of the branch diff than the six files listed in its stat.

DONE: D-0010 CLOSABLE and D-0218 CLOSABLE once the ref is pinned to 2000d77c and the `reviewed_by` wording above is applied; deviation 1 (campaign ARCH-FREEZE) accepted, deviation 2 (pin to the commit holding the record) accepted
