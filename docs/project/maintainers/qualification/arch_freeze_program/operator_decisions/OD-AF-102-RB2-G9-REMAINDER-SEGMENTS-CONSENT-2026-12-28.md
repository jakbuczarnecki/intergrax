# DECISION - OD-AF-102 Operator: consent to run the unreported remainder of the RB-2 g9 matrix locally for G2 4d605cc0

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-102-RB2-G9-REMAINDER-SEGMENTS-CONSENT-2026-12-28 |
| **Stage** | ARCH-FREEZE AFS-W4-02 |
| **Basis** | The orchestrator's report in chat, the Operator's answer and the orchestrator's stated reading. |
| **Date** | 2026-12-28T14:30:59Z (report), 2026-12-28T14:31:27Z (answer), 2026-12-28T14:31:34Z (reading), from the session transcript c1bf33ea |
| **Transcribed by** | goal item AFS-G2-01-P384, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (session c1bf33ea). Publication of this record is not evidence.

## What happened

- The second RB-2 g9 replay ended incomplete: 661 of 1124 results, 0 red, stopped at the time limit ([dossier](../../iiac_evidence/ARCH-FREEZE/RB-2/g9/IIAC_ARCH_FREEZE_RB2_G9_SESSION_B_DOSSIER.md), section 11; PR 2371).
- 2026-12-28T14:30:59Z: the orchestrator reported that RB-2 certification waits for the missing 463 tests, that after the diagnosis it would return with one proposal to finish them, and that this would need the Operator's consent, because the consent so far covered one replay.
- 2026-12-28T14:31:27Z: the Operator answered "kontynuuj autonomicznie do końca i nie czekaj na moje zgody" (in substance: continue autonomously to the end and do not wait for my consents).
- 2026-12-28T14:31:34Z: the orchestrator replied with its reading: it would run the missing 463 tests without asking, right after the diagnosis, as a separate segment (not the whole list again), and would not ask again for consent to local scripts and further preparatory steps. It named two limits that remain: no full CI run without the Operator's explicit consent for that run; and the Operator's own acts (the OD-AF-12 statement naming the SHA, the merge of the PR carrying R, ENTRY, admission, CLOSED).

## Reading recorded

Bound to G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`:

- consent to run the unreported remainder of the RB-2 g9 matrix locally as separate bounded segments (the 25 files after the freshness file; nodes 662-664 of the freshness file), each once;
- consent to run local preparatory scripts (R03 closed-world report, `strict-certify`) without asking.

The split into segments, "each once", the named scripts and the G2 binding are the orchestrator's statement of the reading in goal item AFS-G2-01-P384. The chat reply of 14:31:34Z spoke of the missing 463 tests, one separate segment and local scripts, and did not name them or the SHA.

## Not covered

- Any full CI run. The standing orders of 2026-12-27T14:14:36Z and 2026-12-27T15:23:20Z stay in force.
- A PASS.
- Tolerance of a red result.
- The OD-AF-12 activation.
- The Operator's own merge of R.
- B6 auditor independence.
- ENTRY, admission, CLOSED.

A general autonomy statement is not a signature (delivery specification; OD-AF-87).

## Open for others

Whether evidence from segments satisfies runbook step 11 is the ruling of the Session B auditor and the certifier. It is not decided here.

## Cause of the stop (diagnosis as relayed by the orchestrator)

The stop is the git-process volume of the freshness file (`tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py`): about 5 minutes per real-ledger test, seven such tests. It is not a hang. No CI job runs that file. The author of this record did not measure this.
