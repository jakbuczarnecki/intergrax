# DECISION - OD-AF-76 (AFS-W7-05) Operator's answer "Opcja A" on PR 2334

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-76-OPERATOR-OPTION-A-PR-2334-2026-12-26 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | The Operator's answer in chat to a consolidated `ESCALATION: contradiction` of the campaign orchestrator, session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`, about PR 2334 at head `a7be2ff3dd975ec5785321475e9292a07e609925`. |
| **Date** | 2026-12-26 (answer at 06:35:32 UTC) |
| **Written by** | goal item AFS-W7-05-P263, on the orchestrator's instruction. The writer read the question and the answer in the orchestrator session log, where the answer is marked as typed by a human. |

## The answer

The Operator's whole answer, two words, in Polish: "Opcja A" ("Option A").

## The option text that was put to the Operator

English translation of the Polish text of option A:

> A (recommended): you accept points 1 to 7 for this G2 as documented deviations or limitations. I record this as OD-AF-76, repeat the review and publication of PR 2334, then FCS, M3 and the W7 verdicts. Cost: one merge of PR 2334 by you.

The Operator gave no wording beyond the two words. The text of the points below is the writer's English statement of the seven points of that message, with the identifiers added from the orchestrator's instruction and the campaign records.

## What is decided

For the final G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` only, the following are accepted as documented deviations or limitations:

1. The I-3 / AFS-W4-03 deviation: `git diff G2 R` (R = `e1e44ad2f24916e84a1274033b0e51b6302b3744`) contains 6 paths under `tests/`, and since PR 2335 the `development` head differs from G2 in 5 more paths under `tests/` and `testing_support/`; 0 held paths differ.
2. The OD-AF-12 activation for this G2 is confirmed after the Session B g8 PASS (the earlier answer predated that audit).
3. The four NPSC-5F protected-drift sentinel nodes: green only after the pin rebind of PR 2335 (`4e074fd845`); their result does not transfer to G2 test inputs under section 1.8a rule 2.
4. The PT-B01 R15 replay-gate node: its disposition rows and test changes go beyond the two EC03 paths of OD-AF-75 point 1; its result does not transfer to G2 test inputs.
5. PT-V04 and the rows R04, R24 and R25 were not run for this G2.
6. The expected-red probe is waived; the register set of class `EXPECTED-RED-UNTIL` is empty.
7. The two EBH-7 nodes stay without disposition until the M3 rebind.

## Scope limits

- Nothing beyond these seven points is decided.
- No ENTRY, no FCS or M3 ratification, no RESIDUAL acceptance beyond these seven points, no CLOSED.
- No change of the specification text.
- No other red node is tolerated. The red row R17 (F10 matrix `STALE`) is not one of the seven points.
- The review verdict FAIL of `4d0bbe0f54` stays FAIL as history.
- The merge of PR 2334 remains the Operator's own act.
- No PASS of AFS-G2-01, AFS-W4-03, the checkpoint, any FRZ row or any qualification status is declared.
