# DECISION - OD-AF-124 (AFS-W8) Two declared residuals and the step 7 "yes" upheld

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-124-TWO-RESIDUALS-AND-CLOSED-UPHELD-AF686CD4-2027-01-01 |
| **Stage** | ARCH-FREEZE stage W8 (admission and closure), after [OD-AF-123](OD-AF-123-APPLICATION-OF-OD-AF-122-STEP-3-AF686CD4-2027-01-01.md) |
| **Basis** | The orchestrator's report to the Operator of two points that the advance acceptance [OD-AF-122](OD-AF-122-ADVANCE-ACCEPTANCE-STEPS-3-AND-7-2027-01-01.md) did not cover, its recommendation and question, and the Operator's answer. |
| **Date** | 2027-01-01; answer received at about 2027-01-01T10:43:12+01:00 |
| **Transcribed by** | an agent session (goal item AFS-W8-06-P476), on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The orchestrator told the Operator that two points were not covered by the advance acceptance OD-AF-122:

1. `scripts/qualification/ent_audit_x_formal_closure_preflight.py` still fails gates A and B (DF-307). By the texts it is the stage preflight of `ENT-AUDIT-X`, a campaign formally closed earlier, and it is named neither in the ARCH-FREEZE specification nor in any Operator decision. When the acceptance was given, the Operator had been told that steps 4-5 would fix it. They did not, and they cannot without changing a held script.
2. Six `FRZ-EVOL` checklist rows keep the label `SCOPED` (DF-305). No N condition forbids it, but the specification says `SCOPED` is never final (Q5, and the AFS-W7-05 label normalisation), so it is a disclosed deviation from specification text.

The orchestrator recommended accepting both as declared residuals and repairing them after CLOSED, and stated the consequence: CLOSED is declared with both deviations written openly in the closure text.

The question asked was: "Do you accept both points as declared residuals and uphold your 'yes' for CLOSED?"

## Answer

"Yes."

## Decided

1. **DF-307.** The failing gates A and B of the `ENT-AUDIT-X` closure preflight are accepted as a declared residual, to be repaired after CLOSED.
2. **DF-305.** The six `FRZ-EVOL` rows (`FRZ-EVOL-01, 06, 07, 08, 09, 10`) keeping `SCOPED` labels are accepted as a declared residual and deviation from specification text, to be repaired after CLOSED.
3. **Step 7.** The Operator upholds the "yes" for CLOSED (OD-AF-122 step 7) with these two residuals.
4. Both deviations are written openly in the closure text.

## Limits

- The decision covers exactly these two residuals and confirms the OD-AF-122 step 7 acceptance with them.
- No consent to CI, pytest or any heavy run.
- No PASS is claimed for any unrun check.
- The application of step 7 to a concrete SHA is still written as its own dated record, once `<S>` exists and the remaining terminal checks have been run at it.

## Orchestrator decisions (not decided by the Operator in this answer)

These two are decisions of the orchestrator, taken under the Operator's general authorisation of 2027-01-01, in substance "I authorise all questions until the end of the roadmap". Limits of that authorisation: it is not admission, not CLOSED and not a CI consent. The Operator was not asked about either point.

- **(a) AFS-W8-06 validator set.** The set is the command table of [`W8_N13_TERMINAL_PREP.md`](../continuation/w8/W8_N13_TERMINAL_PREP.md) plus the seven IIAC validators in `scripts/governance/` and the `_CLOSURE` lint `scripts.governance.lint_iiac_closure_regex`.
- **(b) N11 at `<S>`.** N11 is re-verified by record plus an equivalence confirmation (`git diff` since `af686cd497310f2133eae49caac86428a2a77546` and the held-path guard), not by a new audit run, because that run executes pytest, for which no consent exists.

## Recorder's notes (not part of the decision)

The report, the question and the answer are the orchestrator's account. The recorder rules on nothing and stretches no consent.

## Application

Applied by the same change in a row of the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) and in the [closure publication](../w8_records/AFS_W8_06_CLOSURE_PUBLICATION.md). This change does not apply step 7 to any SHA, changes no FRZ row, checklist cell or count, and writes no ladder row.
