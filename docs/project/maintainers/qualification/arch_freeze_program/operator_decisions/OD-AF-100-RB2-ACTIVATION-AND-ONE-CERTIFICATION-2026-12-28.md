# DECISION - OD-AF-100 Operator: OD-AF-12 for G2 4d605cc0 and consent to the one final certification

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-100-RB2-ACTIVATION-AND-ONE-CERTIFICATION-2026-12-28 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | The orchestrator's escalation in chat (scope-cost) and the Operator's answer. |
| **Date** | 2026-12-27T22:37:30Z (question) and 2026-12-28T05:43:38Z (answer), from the session transcript c1bf33ea |
| **Transcribed by** | goal item AFS-W7-05-P374, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (session c1bf33ea). Publication of this record is not evidence.

## What happened

- 2026-12-27T22:37:30Z: the orchestrator escalated with options A, B and C. Option A as put to the Operator, "both acts now":
  1. activation of the RB-2 policy (OD-AF-12) for the new G2, offered wording "Zatwierdzam OD-AF-12 dla G2 4d605cc0ce" (I approve OD-AF-12 for G2 4d605cc0ce);
  2. consent to one final certification comprising **one** full CI run (about an hour) and **one** targeted local RB-2 Session B replay (about 9 minutes).
- Option B was the activation only; option C was nothing now. The question ended "Wybierasz opcję A?" (Do you choose option A?).
- 2026-12-28T05:43:38Z: the Operator answered "tak, kontynuuj autonomicznie" (in substance: yes, continue autonomously).

## Reading recorded

The answer selects option A.

- It is the OD-AF-12 act for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, given **in advance** of the RB-2 certification. The g9 runbook ([`FINAL_CERTIFICATION_RUNBOOK_G9.md`](../continuation/FINAL_CERTIFICATION_RUNBOOK_G9.md), step 14) places the statement after steps 11 and 12; it was given before them. P1 is written only after the certification exists. The act authorises activation; it does not certify.
- It is the consent for exactly one full CI run (dispatched at `924360fe6139d3e9dbb49d865108dfbc734cca14`, ref `development`: run [52233897973](https://github.com/jakbuczarnecki/intergrax/actions/runs/52233897973), created 2026-12-28T05:44:22Z; no conclusion is claimed here) and one Session B replay.
- The one full certification and full tests of [OD-AF-98](./OD-AF-98-NO-HEAVY-CI-UNTIL-ROADMAP-END-2026-12-27.md) are thereby used.

## Not covered

- Any PASS.
- Ratification of the pin [OD-AF-99](./OD-AF-99-G2-PIN-4d605cc0-2026-12-27.md).
- Tolerance of a red result.
- A second CI run.
- `pt_b01`, `pt_b02`, `pt_v03` or any other heavy run beyond the two named.
- The R merge.
- B6 auditor independence.
- ENTRY, admission, CLOSED.
- RESIDUAL acceptances.

## Limitations for reviewers

- The answer did not quote the SHA. The SHA comes from the question it answered.
- The answer is not the verbatim statement of [`IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_DRAFT.md`](../continuation/IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_DRAFT.md); that draft is not changed by this record.
