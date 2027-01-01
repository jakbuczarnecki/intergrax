# DECISION - OD-AF-122 (AFS-W8) Operator's advance acceptance of the acts in steps 3 and 7 of the remaining roadmap

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-122-ADVANCE-ACCEPTANCE-STEPS-3-AND-7-2027-01-01 |
| **Stage** | ARCH-FREEZE stage W8 (admission and closure), after [OD-AF-121](OD-AF-121-DELEGATION-SIGNATURE-AND-EIGHTH-PATH-AF686CD4-2027-01-01.md) |
| **Basis** | The Operator's question in chat about where the roadmap stands, the orchestrator's answer with a seven-step table of what remains and three disclosed risks, and the Operator's reply. |
| **Date** | 2027-01-01; reply received at about 2027-01-01T07:44:42+01:00 |
| **Transcribed by** | goal item AFS-W8-04-P473, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

This is the Operator's own advance acceptance of the acts named in steps 3 and 7. It was given before the AFS-W8-03 verdicts and the closure SHA existed. It is not bound to a SHA.

## Question

The Operator asked, in substance, where the roadmap stands. The orchestrator answered with a seven-step table of what remains. Two steps were marked as the Operator's own acts, each "one yes":

| Step | Act | State at that time |
| --- | --- | --- |
| 3 | Ratification of the AFS-W8-03 audit verdicts (OD-AF-82 point 13), the original OD-AF-16b row, admission (OD-ARCH-FREEZE-01), OD-AF-15, consent to closure publication | Waiting for the AFS-W8-03 audit and the dossier |
| 7 | Declaration of CLOSED for a specific SHA | At the end |

Disclosed in the same answer:

- The AFS-W8-03 audit may return a negative or not-determined verdict for a row; repair would then be added.
- The closure validators have not yet been run at a closure SHA, and the closure preflight currently fails on gates A and B.
- One platform test on the new ladder pin has not been run; it needs pytest, that is, the Operator's consent.

## Answer

The Operator replied, in substance: "Take my acceptance, that is my 'yes', in step three and in step seven, and do not ask me again. Finish the last seven steps autonomously."

## Decided

1. **Step 3.** The Operator accepts in advance the acts of step 3: ratification of the AFS-W8-03 audit verdicts (OD-AF-82 point 13), the original OD-AF-16b row, admission (OD-ARCH-FREEZE-01), OD-AF-15 and consent to closure publication.
2. **Step 7.** The Operator accepts in advance the declaration of CLOSED for a specific SHA.
3. **No repeat question.** The Operator asked not to be asked again for these two steps and to have the last seven steps finished autonomously.

## Recorder's conditions (the recorder's reading, not the Operator's words)

The acceptance is applied to a concrete SHA only when all of the following hold:

- (a) every AFS-W8-03 verdict is PASS or PASS_SCOPED, with the scope disclosed in the application record;
- (b) the closure validators required by AFS-W8-06 actually pass at the closure SHA;
- (c) nothing arises that the answer the Operator replied to did not describe.

If an audit verdict is FAIL or NOT DETERMINED, a validator fails, or a new reserved matter appears, the acceptance does not cover it and the orchestrator returns to the Operator.

Each application is written as its own dated record that names the SHA and cites OD-AF-122.

## Limits

- No consent to CI, pytest or any heavy run.
- No PASS is claimed for any unrun check.
- No red is tolerated beyond [OD-AF-118](OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) point 4.
- No bypass of review, publish, guard or branch protection.
- Not a delegation for any IIAC signature.

## Recorder's notes (not part of the decision)

The question, the table, the disclosures and the reply are the orchestrator's account. The recorder rules on nothing and stretches no consent.

## Application

Applied by the same change in a row of the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) only. This change does not apply the acceptance to any SHA. The state of OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b and of every FRZ row is not changed. No status, count or checklist cell changes.
