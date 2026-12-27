# DECISION - OD-AF-98 Operator: no heavy CI at any stage; full certification and full tests run once, after the whole roadmap

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-98-NO-HEAVY-CI-UNTIL-ROADMAP-END-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (PR 2361) |
| **Basis** | The orchestrator's escalation in chat after the fourth review FAIL, the Operator's answer and the Operator's later order. |
| **Date** | 2026-12-27T20:47:32Z (answer) and 2026-12-27T20:54:27Z (order), from the session transcript c1bf33ea |
| **Transcribed by** | goal item AFS-W7-05-P368, on the orchestrator's instruction. Substance only, not verbatim. |

## Status

DECIDED BY THE OPERATOR IN CHAT (relayed by the orchestrator, session c1bf33ea; timestamps from the session transcript c1bf33ea). Publication of this record is not evidence.

## What happened

- The orchestrator escalated after the fourth review FAIL with three options: A, one full CI run at the final commit; B, the Operator's own merge without a review PASS; C, neither.
- 2026-12-27T20:47:32Z: the Operator chose option A, "one CI".
- 2026-12-27T20:54:27Z, before any dispatch: the Operator ordered to continue the roadmap autonomously to the end, to run no heavy CI at any stage, and to run the full certification and full tests exactly once, only after the whole roadmap is carried out.

## Consequence

- The consent of 2026-12-27T20:47:32Z was not used and is superseded.
- No full CI may be dispatched before the end-of-roadmap certification.
- It supersedes the closing condition of [OD-AF-96](./OD-AF-96-NO-FURTHER-FULL-CI-2026-12-27.md) (a new explicit consent for a run at this stage).

## Limits

- Not a PASS of any row.
- Not a ratification of any SHA.
- Not a waiver of the review gate.
- The same message's general instruction to answer questions autonomously is not a signature for any reserved decision.
