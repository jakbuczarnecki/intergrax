# AHS-W0-02: decision record (owner acceptances of the 11 dependency rows, status proposals P-1..P-14)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-02; contract C-DEC; evidence V-DEC; H14, H15).

This file records the Operator's decision on the AHS-W0-02 ownership table and code observation. It edits no other document. It changes no status in any register.

## Binding

- Ownership table and code observation, merged in PR #1776: merge commit `25c18d3023612945bc9a1022cf6e9bcefce5ea59`. Inputs (same directory): `AHS_W0_02_OWNERSHIP_TABLE.md` (11 dependency rows), `AHS_W0_02_ADAS_CODE_OBSERVATION.md` (83 obligations).
- Observation SHA: `d977435723d787569f4cf8fb4230946a907b0a7f`. All code citations and the status proposals P-1..P-14 are at that SHA.
- Date of decision: 2026-12-13.

## Decision

- Deciding authority: the Operator. In this repository the Operator holds the Execution, Memory, AHI and Governance areas and the consumer programs, and so accepts as the authority for each of them.
- The Operator's words, verbatim, in chat on 2026-12-13 (Polish original): "akceptuję wszystkie rekomendacje".
- English rendering (labelled as such, not the original): "I accept all recommendations".
- Effect: the three recommendations as presented to the Operator are accepted, and nothing beyond them is decided:
  1. Owner acceptance of all 11 rows (below).
  2. Forwarding of P-1..P-14 to the register owners (below).
  3. The AHS-W0-03 path (below).

## Owner acceptance per dependency row

For each row the proposed owner, deliverable and public port in `AHS_W0_02_OWNERSHIP_TABLE.md` are accepted as written there.

| Row | Dependency | Owner (as proposed in the table) | Acceptance | Condition |
|---|---|---|---|---|
| 1 | Root execution composition (R-11) | Experimentation and Execution | ACCEPTED | none |
| 2 | Aggregate accounting and price source | Execution and cost governance | ACCEPTED | none |
| 3 | Trusted experience persistence and retrieval | Memory and Context Engineering | ACCEPTED | none |
| 4 | AHI-PROMOTION-AUTHORITY-INTEGRITY | AHI | ACCEPTED | none |
| 5 | AHI-EVIDENCE-QUALIFICATION-INTEGRITY | AHI | ACCEPTED | none |
| 6 | AHI-ACTIVATION-CONSISTENCY-INTEGRITY | AHI | ACCEPTED | none |
| 7 | Governance durable approval adapter | Governance | ACCEPTED | none |
| 8 | Governance promotion authority | Governance | ACCEPTED | none |
| 9 | Consumer program: Intergrax Intelligence | Intergrax Intelligence | ACCEPTED | none |
| 10 | Consumer program: Scenario Factory | Scenario Factory and scenario owners | ACCEPTED | none |
| 11 | Consumer program: reference business scenario | Scenario Factory and scenario owners | ACCEPTED_WITH_CONDITION | The individual reference scenario (and its owner) is not named in the sources. It is named at the relevant AHS-W8 task (AHS-W8-04). |

Consequence of the condition on row 11: the acceptance covers the owner role, deliverable and port; it does not select a business scenario. Until the scenario is named at AHS-W8-04, no task may treat a specific scenario or scenario owner as accepted.

Acceptance of a row accepts an owner and a deliverable. It is not a statement that the deliverable exists; the table's "not yet existing" findings stand. Acceptance grants no production, promotion or certification authority; production activation stays prohibited until the owners decide (RM section 14.2).

## Status proposals P-1..P-14

- Disposition: forwarded to the register owners for adoption in the next REG edit.
- This record makes no status change (H14). No proposal is adopted, rejected or amended here.
- Any later status change that adopts a proposal must cite `AHS_W0_02_ADAS_CODE_OBSERVATION.md` at SHA `d977435723d787569f4cf8fb4230946a907b0a7f`.
- No proposal moves an obligation to an accepted, qualified or certified state.

## AHS-W0-03 path

- The orchestrator prepares the AHE-G0 qualification report for revision 2.0 and the AHE-0004/0005 mapping (AHS-W0-03).
- Acceptance of AHE-G0 is not decided here. It remains a separate Operator decision, made after that report.

## H6 note

No decision on revision 1.3 is cited here as acceptance. The acceptances above rest only on the Operator's statement quoted in this record.
