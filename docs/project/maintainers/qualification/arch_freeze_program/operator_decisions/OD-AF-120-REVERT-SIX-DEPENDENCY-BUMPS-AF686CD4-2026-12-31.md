# DECISION - OD-AF-120 (AFS-W8) revert of six post-M3 dependency bumps, bound to M3 af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-120-REVERT-SIX-DEPENDENCY-BUMPS-AF686CD4-2026-12-31 |
| **Stage** | ARCH-FREEZE stage W8 (admission and closure), after [OD-AF-119](OD-AF-119-W8-02-BUNDLE-INDEPENDENCE-AND-RESIDUALS-AF686CD4-2026-12-31.md) |
| **Basis** | The orchestrator's report of a broken freeze, two options with a recommendation, and the Operator's replies in chat. |
| **Date** | 2026-12-31 (time of day not recorded) |
| **Transcribed by** | goal item AFS-W8-02-P467, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The orchestrator reported that six dependency pull requests merged at 17:31-17:33 local time broke the freeze (a non-documentation difference against M3, the identity check returning 10 paths, an inconsistent `uv.lock`, `prepush` blocked) and put two options:

- **A (recommended):** revert the six merges. `development` returns to M3-identical outside documentation, all evidence stays valid, and the bumps return after CLOSED.
- **B:** accept the bumps as an exception, with a new pin and requalification.

## Answer

1. In substance: "Option A, revert".
2. To the orchestrator's request not to merge dependabot pull requests until CLOSED, in substance: "confirmed, no manual merges - continue the roadmap autonomously to the end".

## Decided

1. Option A: the six merges are reverted.

| Pull request | Merge commit |
| --- | --- |
| #2382 (openai) | `8366d1255187787d7385a5fe7e6fefbd70ffb714` |
| #2383 (pinecone) | `0614ce3ba2e0f530bce54aca842c519b62fbfc26` |
| #2384 (cohere) | `29be4b3551a6c3b6a1559a869dbe2167a468a039` |
| #2408 (pyarrow) | `96a66ce457d16fb3464bc1c563da32d9b152da52` |
| #2294 (pypdf) | `2ae9272686481e90c849b91d20681f0680b67a8a` |
| #2295 (sqlparse) | `16be2c17c539ff84ebc172c63d1be6c1dc0ba814` |

2. No dependabot pull request is merged until CLOSED.

## Execution

The guard refused the agent merge of PR 2437 (exit 3, Operator-reserved paths `pyproject.toml` and `uv.lock`). The independent review was PASS at `b33c2d05fb9c4d24df1c290e0162ef620b35822c`. The Operator merged the pull request personally, merge commit `0dfea6397a90240b2cb69ba19443aedc2407bf97`. The refusal and the personal merge are the orchestrator's account.

## State after the revert

Read by the recorder from git and GitHub:

- `git diff --name-only af686cd4 0dfea6397a -- . ':!docs'` is empty.
- `executable_identity_violations(M3, b54522df57)`, before the revert: 10 paths, among them `pyproject.toml` and `uv.lock`.
- `executable_identity_violations(M3, 0dfea6397a)`, after the revert: 8 paths.
- The six pull requests were merged between 16:31:26Z and 16:32:36Z (17:31-17:33 at +01:00).

Who merged the six pull requests is not established: `mergedBy` is the login shared by the Operator and the agents. The same applies to the `mergedBy` of PR 2437.

## Open point

The identity check returns eight paths. Seven are those of [OD-AF-113](OD-AF-113-ENTRY-CONDITIONS-FOUR-POINTS-AF686CD4-2026-12-31.md) point 1, accepted through CLOSED by [OD-AF-118](OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) point 3. The eighth is `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, from PR 2365 (`b54522df57`). No decision accepts it yet.

## Limits

- Covers the revert and the merge hold at M3 only.
- Does not accept the eighth path.
- Not admission (OD-ARCH-FREEZE-01), not the OD-ENT-01 delegation signature, not CLOSED.
- No PASS is claimed for anything unrun.
- No CI consent.

## Application

Recorded by a row of the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md). The revert itself is PR 2437. No status, count or checklist cell changes.
