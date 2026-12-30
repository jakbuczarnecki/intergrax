# DECISION - OD-AF-96 Operator withdraws consent to a further full CI run; no full CI at this stage

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-96-NO-FURTHER-FULL-CI-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (PR 2361) |
| **Basis** | The orchestrator's question in chat after the red full run, the Operator's answer and the Operator's later withdrawal. |
| **Date** | 2026-12-27T19:51:16Z (answer) and 2026-12-27T20:03:47Z (withdrawal), extracted by the orchestrator from the session transcript c1bf33ea |
| **Transcribed by** | goal item AFS-W7-05-P365, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (relayed by the orchestrator, session c1bf33ea; timestamps extracted by the orchestrator from the session transcript c1bf33ea). Publication of this record is not evidence.

## What happened

- 2026-12-27T19:51:16Z: the orchestrator asked whether the Operator consents to one further full CI run after the fix. Answer (translated): "Yes, I agree".
- 2026-12-27T20:03:47Z: the Operator withdrew that consent before any dispatch. Substance: no full CI runs at this stage; carry out the roadmap without such tests.

## Consequence

No full CI run exists or is planned at the new G2 `7f11fb9d137e4b563b5a7337b6becbc6b738facf`. None may be dispatched without a new explicit Operator consent.

## Limits

- Not a PASS of any row and not a ratification of any G2 SHA.
- Does not change the result of run [52156543680](https://github.com/jakbuczarnecki/intergrax/actions/runs/52156543680) (FAILURE).

**Added 2026-12-27:** later the same day the Operator first consented to one full CI run and then, before any dispatch, ordered that none runs before the end of the roadmap: see [OD-AF-98](./OD-AF-98-NO-HEAVY-CI-UNTIL-ROADMAP-END-2026-12-27.md). The text above is unchanged.
