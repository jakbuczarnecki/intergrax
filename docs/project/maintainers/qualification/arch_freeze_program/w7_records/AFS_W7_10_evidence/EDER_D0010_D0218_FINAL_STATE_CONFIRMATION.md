# Confirmation of the final state of EDER-D-0010 and EDER-D-0218 (AFS-W7-10)

Branch `afs-w7-10-eder-vbn` at `4eae60a2a5f06558a61e91c0f40e4c5a73614cad`, read only, no shell. The reviewer is agent `a2026b04f4ffb9a84`. It is not the auditor (`a82d388d1645469e7`), not an author of the proposal or of the audited evidence, and not the closing session. This text confirms the state shipped at that SHA. It leaves my two earlier files, the review and the confirmation, unchanged, and where they differ it supersedes them.

I did not check the counts in the record's paragraph on other rows with a binding (127, 126, 58, 64, 4). They refer to an older commit and I did not recompute them. Their arithmetic is consistent.

## Files read

- `register.jsonl`: the full rows of EDER-D-0010 (line 249) and EDER-D-0218 (line 457).
- `w7_records/AFS_W7_10_EDER_CLOSURE_AT_M3.md`: the sections for D-0010 and D-0218, the section "Closures of D-0010 and D-0218 applied" (l.133-154), and the "Not applied: binding update" and "Open items for the Operator" parts.
- Earlier, at commit `7e593851d8`: the record, the review, the confirmation and the verdict text.

## Verdict per row

| Row | Verdict |
|---|---|
| EDER-D-0010 | CLOSABLE as CLOSED_VERIFIED, with the binding left to the Operator |
| EDER-D-0218 | CLOSABLE as CLOSED_VERIFIED, with the binding left to the Operator |

### Reasons for both rows

- **Condition met.** The AFS-W7-04 independent verdict records 7/7 PASS at M3 (`026479a8...`). M3 is the locked FREEZE_CERTIFICATION_SHA (OD-AF-46).
  - D-0218 needs exactly that verdict.
  - D-0010 needs the independent acceptance committed with auditor and SHA. Auditor agent `a82d388d1645469e7` and the SHA are in the record, and the row's `closure_evidence` names both.
  - Neither condition requires FRZ-RPL-01..04 to be accepted or promoted. Both rows say they stay open.
- **Schema.** Both rows have the CLOSED lifecycle state, disposition CLOSED_VERIFIED, `closure_evidence`, `closed_at_sha` M3, and `closed_by` different from `reviewed_by`. `independent_audit_ref` is present on both, as the schema requires for CLOSED rows with audit need "yes". Both pin it to `2000d77c...`. I confirmed earlier that this commit holds the record with its Source SHA line and the independence-comparison text. The schema does not require the binding.
- **Leaving the binding does not change the verdict.** C1, the binding object, was a quality correction, not a closing condition.
  - D-0010 keeps its original placeholder (`existing_audit_ref` "tbd", PENDING_FREEZE_AUDIT, `re_audit_required_on_freeze_sha` true). That is the same state as the 109 earlier closed rows. D-0218 has no binding.
  - The stale placeholder claims a freeze re-audit is still pending. The `reviewed_by` text of both rows answers this. It says the audit cited in `independent_audit_ref` is that re-audit, at FREEZE_CERTIFICATION_SHA = M3.
  - The resolver reports a placeholder or `REF_WITHOUT_BINDING` for these rows. It is report-only and exit status is unchanged.
  - The record lists the binding as an open Operator item.
- **D-0010 `reopen_condition` is still stale.** It reads "n/a (open); BLOCKER until T-B7-VBN-INDEPENDENT-ACCEPT @ FREEZE_SHA". That is stale text, not a contradiction of the closure. The record lists it as an open Operator item and I agree. A closed row would be better served by a real reopen condition, but that is the Operator's change.
- **The BLOCKER line in the gap register does not contradict closing D-0010.** As recorded in my review, it now says acceptance is satisfied and the BLOCKER stays until T-B7-PROMOTE-RPL (AFS-W7-18).

## Accuracy of `reviewed_by` and the record

Accurate:
- `reviewed_by` of D-0010 and D-0218 cites the right review file.
  - It states my verdict.
  - It states that C1 is not applied and why: the binding is changed only by the Operator.
  - It states that the binding keeps its pre-existing state.
  - It states that C2 to C6 are applied.
  - It states the pin and the confirmation path.
- The record (`AFS_W7_10_EDER_CLOSURE_AT_M3.md`) matches the register.
  - D-0010 conclusion: "C2 to C6 applied, C1 not applied".
  - D-0218 conclusion: "C2, C4 and C6 applied, C1 not applied". This matches my verdict for that row exactly.
  - The section on the pin explains why `@026479a8` was wrong.
  - The proposal for the binding is marked "not in the register".
  - The resolver-output statement for the withdrawn edit matches my dry run.

Two non-blocking notes:
1. The `reviewed_by` of D-0218 says "Corrections C2 to C6 are applied". For D-0218 only C2, C4 and C6 were required. C3 and C5 concern D-0010 and the shared record or gap register. The wording is true only as "as far as they apply to the row". It would be exact to say "C2 to C6 as applicable to the row".
2. My confirmation file accepted deviation 1 (`audit_campaign` ARCH-FREEZE) as part of a binding that is now not shipped. The record says this at l.139. This text is the confirmation for the final state and I accept it. The binding proposal remains a proposal for the Operator. I would not change the register for note 1 if the merge gate makes the edit costly, because it changes no fact.

VERDICT: CONFIRMED
