# DECISION - OD-AF-89 Operator's answer to the grouped four-point request on PR 2361

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-89-PR-2361-GROUPED-ANSWER-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | One grouped request of the orchestrator to the Operator in chat and the Operator's answer. |
| **Date** | 2026-12-27; answer at 2026-12-27T15:16:18Z (extracted by the orchestrator from the session transcript c1bf33ea), after the review FAIL at `73273e431642` |
| **Transcribed by** | goal item AFS-W7-05-P354, on the orchestrator's instruction. |

## Status

ANSWERED BY THE OPERATOR IN CHAT to a named four-point request; relayed by the orchestrator (session c1bf33ea); the Operator did not repeat the points, name paths or name a SHA.

## Withdrawal of point 1

Point 1 (one full CI run at the PR head) is **WITHDRAWN BY THE OPERATOR** the same day, before any dispatch: a later order in chat (translated) "absolutely do not run any full CI", at 2026-12-27T15:23:20Z (extracted by the orchestrator from the session transcript c1bf33ea), later than and consistent with the order of 14:14:36Z. No full CI run was dispatched and none may be without a new explicit Operator consent. Points 2-4 are unchanged.

**Added 2026-12-27:** at 2026-12-27T18:12:53Z the Operator consented to one full CI run at the final head of PR 2361 ([OD-AF-94](./OD-AF-94-ONE-TENANT-ONE-CI-SAME-PR-2026-12-27.md) point 2). For that one run it supersedes this withdrawal.

## The request

Four points, with the recommendation "yes" for each.

1. One full CI run now at the PR 2361 head, code identical to G2 candidate `b901a0acbc`, cost about one hour, to serve as the single end run if the code no longer changes.
2. The five COMPAT-X `compat.shim` heuristic hits are heuristic false hits (not compatibility layers). The request said the exact paths would be supplied later, so the paths were NOT shown to the Operator. (Later the same day the five paths were listed by name and answered: see [OD-AF-90](./OD-AF-90-COMPAT-X-FIVE-FALSE-HITS-2026-12-27.md), which is the basis of the classification.)
3. The 48 replay-X rows stay PENDING VERIFICATION until the end qualification, not counted as PASS.
4. The delegate G2 pin `b901a0acbc` in the same PR as the fix, merged as a merge commit.

## The answer (translated)

"Choose the recommended options and act autonomously, to continue the roadmap as quickly and efficiently as possible."

## Limits

- Not a PASS for any row.
- Point 4 concerns only the publication form (the pin in the same PR as the fix, merged as a merge commit). It ratifies no SHA; the SHA it named (`b901a0acbc`) has since been superseded; it does not extend to any later G2.
- Point 2 was given without the paths on the Operator's screen.
- Does not cover OD-AF-12, ENTRY, CLOSED or RESIDUAL acceptances.
