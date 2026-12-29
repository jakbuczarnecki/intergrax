# DECISION - OD-AF-101 Operator: second Session B replay, three profile CI runs, probe waiver and RESIDUAL rows for G2 4d605cc0

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-101-SECOND-REPLAY-THREE-PROFILE-RUNS-PROBE-WAIVER-RESIDUAL-ROWS-2026-12-28 |
| **Stage** | ARCH-FREEZE AFS-G2-01 |
| **Basis** | The orchestrator's escalation in chat (scope-cost) and the Operator's answer. |
| **Date** | 2026-12-28T07:11:11Z (question) and 2026-12-28T09:20:53Z (answer), from the session transcript c1bf33ea |
| **Transcribed by** | goal item AFS-G2-01-P380, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (session c1bf33ea). Publication of this record is not evidence.

## What happened

- 2026-12-28T07:11:11Z: the orchestrator escalated for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` with four positions:

| | Position | Cost as stated |
| --- | --- | --- |
| 1 | A second, full local RB-2 Session B replay (1124 tests, with the correct dependency extras) | about 70 minutes |
| 2 | Three CI runs: `pt_b01`, `pt_b02`, `pt_v03` | time not known; each a separate GitHub run |
| 3 | The expected-red probe: one run or an Operator waiver | one Regression gate run |
| 4 | A disposition for rows that cannot be run as recorded: R04, R24, R25 and replay rows 12, 52, 53 | decision only |

- Option A (recommended), in substance: consent to 1 and 2, waiver of the probe (3), the rows of 4 accepted as RESIDUAL for G2 `4d605cc0ce`. Option B: the replay (1) only, with 2 to 4 accepted as RESIDUAL. Option C: nothing is run. The question ended "Wybierasz opcję A?" (Do you choose option A?).
- 2026-12-28T09:20:53Z: the Operator answered "Opcja A, kontynuuj autonomicznie do końca" (in substance: Option A, continue autonomously to the end).

## Decided, bound to G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` only

1. Consent to the second full local RB-2 Session B replay.
2. Consent to the CI runs `pt_b01`, `pt_b02` and `pt_v03`.
3. Waiver of the expected-red probe.
4. R04, R24, R25 and replay rows 12, 52 and 53 are accepted as RESIDUAL.

## Not covered

- A PASS for any row or run.
- The OD-AF-12 activation. It stays **open** and needs the Operator's statement naming the SHA after the RB-2 certification exists.
- ENTRY, admission, CLOSED.
- Tolerance of a red result in the consented runs.
- A disposition for R17 or PT-V04 (red, F10 `STALE`), or for R03 and closed-world `strict-certify` (timed out, no result). Those were not in the table ([light evidence](../continuation/AFS_G2_01_LIGHT_EVIDENCE_G9_4d605cc0.md)).
- Any further full CI run.

## Sources

- [PT-Q02 audit](../audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md), section 7.5 (what closes the list of uncovered obligations).
- [RB-2 g9 Session B dossier](../../iiac_evidence/ARCH-FREEZE/RB-2/g9/IIAC_ARCH_FREEZE_RB2_G9_SESSION_B_DOSSIER.md), section 10 (addendum on the incomplete replay).

## Execution at the time of recording

`ci-run` `pt_b01` (run [52265229407](https://github.com/jakbuczarnecki/intergrax/actions/runs/52265229407)) and `pt_b02` (run [52265251696](https://github.com/jakbuczarnecki/intergrax/actions/runs/52265251696)) were dispatched at `6c0f71a0014a360bcf2464deeff20b237d054874`, a docs-only descendant of G2. `pt_v03` follows when the limit of two heavy runs frees. No result is claimed here.

## Limitations for reviewers

- The answer names option A and does not quote the SHA. The SHA comes from the question it answered.
