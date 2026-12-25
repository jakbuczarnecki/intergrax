# DECISION - OD-AF-75 (AFS-W7-05) Operator's answer "Opcja A" on PR 2317

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-75-OPERATOR-OPTION-A-PR-2317-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | The Operator's answer in chat to a consolidated `ESCALATION: scope-cost` of the campaign orchestrator, session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`. |
| **Date** | 2026-12-25 (answer at 19:41:37 UTC) |
| **Written by** | goal item AFS-W7-05-P244, on the orchestrator's instruction. The writer read the question and the answer in the orchestrator session log, where the answer is marked as typed by a human. |

## The answer

The Operator's whole answer, two words, in Polish: "Opcja A" ("Option A").

## The option text that was put to the Operator

English translation of the Polish text of option A:

> A (recommended): you ratify, in your own words, the EC03 exception, the pin OD-AF-74 and OD-AF-12 for G2 `7587937793`, you accept one publication despite its size, and you merge PR 2317 yourself. Cost: a merge without a positive review of the whole; gain: 86 commits reach `development` and RB-2, FCS and M3 can start.

The Operator gave no wording beyond the two words. The same message described the exception as the one in the replay ledger gate for the two EC03 paths, introduced by the orchestrator without the Operator's ratification, and reported the review verdict FAIL at `f56da7b3bb`. The option text itself names no head for the exception; the head in point 1 below is the one the exception admits, as given in the orchestrator's instruction.

## What is decided

1. The path- and head-exact exception of the replay ledger gate for the two settled EC03 paths, at head `088c969ddfb6c90573f016828abbe3eade8b9bb1`, is ratified.
2. The G2 pin record [OD-AF-74](./OD-AF-74-G2-PIN-FINAL-CANDIDATE-2026-12-25.md) and OD-AF-12 for G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` are ratified.
3. PR 2317 is published once, despite its size and without a passing review of the whole diff.
4. The Operator merges PR 2317 personally.

## Scope limits

- Nothing beyond these four points is decided.
- Not a RESIDUAL acceptance, not ENTRY, not FCS or M3, not CLOSED.
- The review verdict stays FAIL; this record does not override it.
- Red tests are not tolerated by this decision.
- No PASS of G2, of the checkpoint, of any FRZ row or of any qualification status is declared, and no RB-2 activation or R re-bind artefact is produced by this record.
