# DECISION - OD-AF-110 (AFS-W7-05) final certification run dispatched from the PR branch (M3 af686cd4)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-110-FINAL-CERT-RUN-FROM-PR-BRANCH-M3-AF686CD4-2026-12-30 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (final certification run at the M3 candidate) |
| **Basis** | Three options put to the Operator in chat, and the Operator's reply. |
| **Date** | 2026-12-30 |
| **Transcribed by** | goal item AFS-W7-05-P427, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

## Question

PR 2407 (branch `afs-w7-final-cert-profile`, head `b0021e2d58961c157526b075bfadb3889dab6066`, independent review PASS at that head) adds the one-off `w7_final_m3` profile to `.github/workflows/unit-tests.yml`. The required check `held-path-freeze` denies it: the workflow file is a held path since G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` and has no exception; merging would also end the non-docs identity of `development` with M3 = `af686cd497310f2133eae49caac86428a2a77546`. The guard class of the PR is Operator-tier.

The orchestrator put three options to the Operator. They are listed here as offered; this is the orchestrator's account of them, not a quotation.

- **A.** Do not merge PR 2407; dispatch the single final run from the PR branch, so GitHub uses the workflow file of that branch while the tested tree is exactly M3. Held paths on `development` stay untouched; the PR is closed unmerged after the run. Stated caveat: a workflow the Operator has not merged is executed.
- **B.** A formal held-path exception plus the Operator's merge.
- **C.** Local segmented runs.

## Answer

The Operator's whole reply, verbatim (Polish):

> Opcja A, uruchom przebieg z gałęzi PR-a

English: "Option A, start the run from the PR branch".

## Decided

Option A, as offered.

## Executed under it

| Field | Value |
| --- | --- |
| **Command** | `gh workflow run unit-tests.yml --ref afs-w7-final-cert-profile -f profile=w7_final_m3 -f qualification_sha=af686cd497310f2133eae49caac86428a2a77546` |
| **Run** | 52758776104 |
| **Workflow head** | `b0021e2d58961c157526b075bfadb3889dab6066` |
| **Created** | 2026-12-30T13:21:54Z |

This is the one run of OD-AF-109 point 7. Its result is not known at the time of this record.

## Limits and not covered

- One run only.
- No held-path exception is granted and none is claimed.
- PR 2407 is not merged.
- Not a PASS of any row.
- The four OD-AF-107 nodes are expected red.
- Not ENTRY, admission or CLOSED.
