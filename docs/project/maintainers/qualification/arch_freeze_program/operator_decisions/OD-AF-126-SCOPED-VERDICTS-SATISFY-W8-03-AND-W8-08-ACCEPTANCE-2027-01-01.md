# DECISION - OD-AF-126 (AFS-W8) Scoped verdicts accepted for the acceptance criteria of AFS-W8-03 and AFS-W8-08

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-126-SCOPED-VERDICTS-SATISFY-W8-03-AND-W8-08-ACCEPTANCE-2027-01-01 |
| **Stage** | ARCH-FREEZE stage W8, after the formal closure and [OD-AF-125](OD-AF-125-APPLICATION-OF-OD-AF-122-STEP-7-AT-1D6173E6-2027-01-01.md) |
| **Basis** | The orchestrator's question to the Operator, with the deviations listed, and the Operator's answer. |
| **Date** | 2027-01-01, after formal closure at closure SHA `1d6173e62b18d0bd141855d4ae7a4a98a6f75312` (`development` head `5044a6c8357cd506480b07e4c32b59802b393c61` when asked). The exact clock time was not recorded. |
| **Transcribed by** | an agent session (goal item AFS-W8-08-P479), on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

## Question

Asked by the orchestrator in Polish; the English substance is:

"Do you accept the scoped verdicts as satisfying the acceptance criteria of AFS-W8-03 and AFS-W8-08?"

The message listed these deviations:

1. **AFS-W8-03.** The text requires 5/5 rows PASS and 12/12 ECAP section 15 items confirmed. The [audit record](../w8_records/AFS_W8_03_INDEPENDENT_AUDIT.md) shows 0 of 5 rows and 1 of 12 items as full PASS, the rest scoped. [OD-AF-123](OD-AF-123-APPLICATION-OF-OD-AF-122-STEP-3-AF686CD4-2027-01-01.md) states that the Operator had not said that a scoped verdict satisfies that text.
2. **AFS-W8-08.** 11 of 13 N conditions are MET (scoped), N11 rests on an orchestrator ruling, and the check was not independent ([terminal verification record](../w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md)).

## Answer

"tak" (yes).

## Decided

The acceptance criteria of AFS-W8-03 and AFS-W8-08 are treated as accepted by Operator decision, not as literally met. This closes the gap noted in OD-AF-123.

## Limits

- No verdict is changed or relabelled to PASS.
- No claim is made that any unrun check passed.
- No consent to CI, pytest or any heavy run.
- DF-305, DF-306, DF-307, DF-308 and the other deferred findings stay open.
- This is not an acceptance of anything else.

## Recorder's notes (not part of the decision)

- The question and the answer are the orchestrator's account. The recorder rules on nothing and stretches no consent.
- Context: an independent read-only classification of the 29 acceptance criteria still open in the local goal record gave 14 literally met, 13 not literally met but covered by recorded Operator decisions, and 2 uncovered (these two). The goal record and the classification are not in git.

## Application

Applied by the same change in a row of the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md). This change alters no verdict, FRZ row, checklist cell or count.
