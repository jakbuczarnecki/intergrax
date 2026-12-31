# DECISION - OD-AF-103 Operator: the segmented RB-2 g9 evidence satisfies runbook step 11 for G2 4d605cc0

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-103-RB2-G9-SEGMENTED-EVIDENCE-SATISFIES-STEP-11-2026-12-28 |
| **Stage** | ARCH-FREEZE AFS-W4-02 |
| **Basis** | The Session B CONDITIONAL verdict, the sentence offered in chat by the orchestrator and the Operator's answer. |
| **Date** | 2026-12-28T16:20:09Z (answer), from the session transcript c1bf33ea |
| **Transcribed by** | goal item AFS-W4-02-P386, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (session c1bf33ea). Publication of this record is not evidence.

## What happened

- The Session B auditor's verdict for RB-2 g9 is **CONDITIONAL** ([dossier](../../iiac_evidence/ARCH-FREEZE/RB-2/g9/IIAC_ARCH_FREEZE_RB2_G9_SESSION_B_DOSSIER.md), section 12; PR 2373, merged as `20b6c9367005`): all 1124 nodes are reported once across the second replay and segments A and B (1121 passed, 3 skipped, 0 failed), but runbook step 11 ([`FINAL_CERTIFICATION_RUNBOOK_G9.md`](../continuation/FINAL_CERTIFICATION_RUNBOOK_G9.md)) asks for one command. The condition is either the Operator's record, naming G2, that this evidence satisfies step 11, or one complete green run.
- 2026-12-28T15:34:46Z: the orchestrator put both ways to the Operator and offered the sentence.
- 2026-12-28T16:19:20Z: the orchestrator offered it again, saying that the sentence shortens "point 1" (the complete single-command run, about 3 hours).
- 2026-12-28T16:20:09Z: the Operator answered, verbatim:

> Uznaję, że dowód z segmentów spełnia krok 11 runbooka dla G2 4d605cc0ce7ed1a469ee4b9a42441a91e411d999 skróć. Punkt pierwszy.

In English: "I accept that the segmented evidence satisfies step 11 of the runbook for G2 4d605cc0ce7ed1a469ee4b9a42441a91e411d999. Shorten. Point one." (in substance: skip point one, the complete single-command replay).

## Decided

The Operator's own act, naming the SHA: the segmented evidence is accepted as satisfying runbook step 11 for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. The complete single-command run is not performed.

## Not covered

- A PASS of Session B. The auditor rules; a change of verdict needs a new dated entry by a Session B auditor.
- The certification.
- The OD-AF-12 activation. It needs its own statement after the certification exists.
- The 3 skips and the open MINOR findings.
- ENTRY, admission, CLOSED.
- Any full CI run.

## Caveats the dossier states (section 12)

- Results 1 to 661 of the second replay have no JUnit file; they are identified by position in the collection.
- No single process ran the whole list, so order or state effects across the two boundaries were not exercised.
- Step 11 as written also names the Operator-mode flag set by the Operator, which was not set. The Operator's sentence accepts the evidence as satisfying step 11 and does not mention the flag separately.
