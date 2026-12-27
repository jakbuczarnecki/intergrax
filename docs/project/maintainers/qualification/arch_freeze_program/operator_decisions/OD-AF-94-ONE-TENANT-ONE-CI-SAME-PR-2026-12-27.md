# DECISION - OD-AF-94 Operator confirms one tenant per host, consents to one full CI run and to pin records in the same PR

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-94-ONE-TENANT-ONE-CI-SAME-PR-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (PR 2361) |
| **Basis** | The orchestrator's ESCALATION scope-cost in chat after the third review FAIL, with three named points, and the Operator's answer. |
| **Date** | 2026-12-27T18:12:53Z (extracted by the orchestrator from the session transcript c1bf33ea) |
| **Transcribed by** | goal item AFS-W7-05-P362, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (relayed by the orchestrator, session c1bf33ea; answer at 2026-12-27T18:12:53Z, extracted by the orchestrator from the session transcript c1bf33ea). Publication of this record is not evidence.

## The question (translated)

"Do you confirm 'one host = one tenant' and the pin records in the same PR, and do you consent to one full CI run at the final head?"

## The answer (translated)

"Yes, all three"

## What is decided

1. The Operator confirms the requirement reading that one host serves one tenant: a foreign tenant gets 403 at admission; a host whose keys name several tenants does not start. This is the Operator's own statement naming the option (compare [OD-AF-86](./OD-AF-86-ONE-TENANT-PER-HOST-2026-12-27.md)).
2. Consent to **one** full CI run at the final head of PR 2361. One run only; no repeat without a new consent. For that one run it supersedes the withdrawal of point 1 in [OD-AF-89](./OD-AF-89-PR-2361-GROUPED-ANSWER-2026-12-27.md). At the time of writing the run is not yet dispatched and no result is claimed.
3. The pin and decision records stay in the same PR as the fix, per specification section 1.8a.

## Limits

- Not a ratification of any G2 SHA (the Operator named none).
- Not a PASS of any row.
- Not RB-2 or OD-AF-12 activation.
- Not consent to further CI runs.

**Added 2026-12-27:** the one consented run (point 2) was dispatched once: `ci full` run [52156543680](https://github.com/jakbuczarnecki/intergrax/actions/runs/52156543680), conclusion **FAILURE**. A further run was consented and then withdrawn before dispatch: see [OD-AF-96](./OD-AF-96-NO-FURTHER-FULL-CI-2026-12-27.md). The text above is unchanged.
