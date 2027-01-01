# DECISION - OD-AF-115 (AFS-W7-22) OD-AF-47 ruling 7 applies at the M3 candidate af686cd4 (entry condition M04)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-115-M04-OD-AF-47-RULING-7-AT-AF686CD4-2026-12-31 |
| **Stage** | ARCH-FREEZE AFS-W7-22 (entry condition map at the M3 candidate) |
| **Basis** | A question naming one point put to the Operator in chat, and the Operator's reply. |
| **Date** | 2026-12-31 |
| **Transcribed by** | goal item AFS-W7-22-P457, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The orchestrator asked the Operator, in chat: "For M3 af686cd4: does ruling 7 of OD-AF-47 (three INV-27 no-answer paths accepted as residual risk on the basis of probes) apply at this M3 too, so that M04 is closed with a declared residual?" The Operator was told the alternative (running the INV-27 probes on the M3 tree) and did not choose it.

## Answer

The Operator replied "tak" (Polish for "yes"):

> Yes.

A general instruction to continue autonomously followed the word. It is **not** part of this decision and is not recorded as any further decision. Limit of the reading: the reply named neither the SHA nor the point; the question did.

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` only:

1. **M04.** Ruling 7 of [OD-AF-47](./OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md) applies at this M3 too, and M04 is closed with a declared residual.

The ruling carried, quoted from OD-AF-47 line 28:

> **INV-27, rows HRN-01 and HRN-02 (option A)**: three no-answer paths (a request without a time limit; an abandoned or cancelled request; paths outside the UAEP tool and the scheduler) have no test in `tests/`, only probes run at M3 (35 passed, none showed a defect). This is accepted as residual risk on the basis of the probes, as [OD-AF-42](./OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md) ruling 9 did for INV-30. The probes are local and are not committed to the repository.

## Limits

- Covers exactly this one point at M3.
- Not ENTRY, not admission, not CLOSED.
- No PASS is claimed for unrun probes.
- No CI.

## Recorder's notes (not part of the decision)

- Ruling 7 names no SHA. Its words "probes run at M3" refer to the M3 pin of its own date; the checklist cell of `FRZ-HRN-01` gives that observation as `026479a8`, "to be repeated at the new M3".
- The repository also records a later probe run that the question does not mention: [harness final records](../w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md) section 8.6 (:595-603, :620-622, :637-639), 2026-12-30, tree `c9eeb21e3a`, non-docs tree equal to M3 (`git diff --name-only af686cd4 c9eeb21e3a -- . ":(exclude)docs"` is empty): 13 + 17 + 5 passed, 0 failed, JUnit files in `AFS_W7_05_HRN02_evidence/`. These are local results, not suite tests, and section 8 is recorded as awaiting independent confirmation. The three paths still have no test node.
- Ruling 7 names rows HRN-01 and HRN-02. The question asks about its effect on M04; this record changes no FRZ row.

## Application

Applied by the same change in row M04 of the [entry condition map](../w7_records/AFS_W7_22_RM499_ENTRY_MAP_M3.md) and recorded after the [second L499 verdict](../w7_records/AFS_W7_22_L499_CHECK_SECOND_VERDICT_M3.md). The checklist is not edited.
