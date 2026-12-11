# AFS-W5-12 pre-pin decision verification record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Scope: AFS-W5-12 only (OD-AF-06, OD-AF-16a, OD-AF-18). This is a verification record. It decides nothing, edits no decision row, publishes no delegation and certifies nothing.

Register: [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](./ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md). Verified at `development` head `a31d38eee8d326e17106a0204c8d6a50323ac985`, register blob `2eb2774b2ef0e2441234cdff71b3257ac8445089`. Reference commit: `717da7702c3b734edf17511abfeb0f47db864d80` (first publication of the rows, an ancestor of that head).

## Method

1. List every commit that touched the register after the reference commit: `git log --full-history --format=%h 717da7702..HEAD -- <register>` (216 commits).
2. For each of those commits and for the head, take the register line that starts with `| <OD_ID> |` and compare it byte for byte, line ending excluded, with the same line at the reference commit.
3. Search the register for later rows or sections that supersede or re-decide any of the three.

## Result

| OD_ID | Chosen option in the row | Rows found at head | Differences since `717da7702` | SHA-256 of the row line | Verdict |
|---|---|---|---|---|---|
| OD-AF-06 | A, delegate to an Operator-designated session | 1 | none | `89fb20732ced9f4914f2a52f662a16655573f90222e99f9c069c13a35be64332` | present, unchanged, DECIDED |
| OD-AF-16a | A, through the delegated path | 1 | none | `e890162ac9e9b8f1c3e08b097aeff2adb20fbbcd580789191188c5c97267c0ce` | present, unchanged, DECIDED |
| OD-AF-18 | A, frozen-scope exclusion `NOT_CLAIMED`; admission and isolation gates must PASS | 1 | none | `76e521ff634bd7f97f6cab8eb4387bde6431d5bb27abc172d627388d240f3fb9` | present, unchanged, DECIDED |

None of the three is in the list of rows superseded by OD-AF-M002. The register section "ARCH-FREEZE mandate M-002" names OD-AF-06, OD-AF-16a and OD-AF-18 as settled outcomes cited by the specifications. No re-decision was found.

AFS-W5-12 acceptance ("each row present and unchanged since decision, or re-decided with record") is met.

## Open points outside this acceptance

These do not change the rows and are not resolved here.

1. **OD-AF-16a delegation file.** The row requires the Operator to publish a delegation file in `iiac_evidence/ENT-AUDIT-X/operator_decisions/` before the baseline record, and its status still reads "delegation file not yet published by this batch". No file in that folder names OD-AF-16a. This is a precondition of the pre-freeze ENT baseline record (AFS-W5-11), and only the Operator can meet it.
2. **Delegated path and OD-AF-M002.** The register section "How to read this register" states that since OD-AF-M002 no delegate signs ARCH-FREEZE work. OD-AF-16a chooses "the delegated path" and is not marked superseded. Before AFS-W5-11, the deciding authority should confirm that the path still applies or re-decide it with a record.
3. **C-DEC fields.** C-DEC asks for options, chosen option, consequence and binding SHA where applicable. The three rows record the question and the chosen option; they do not enumerate the other options and have no separate consequence column. The cited session record is untracked, so it is not repository evidence. If V-DEC is read as requiring every field, only the deciding authority can add them.

An earlier point-in-time check, [`AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md`](./AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md), marked W5-12 NOT-MET against the clause "decisions published", because of open point 1. This record applies the acceptance text of the specification, which concerns the decision rows.
