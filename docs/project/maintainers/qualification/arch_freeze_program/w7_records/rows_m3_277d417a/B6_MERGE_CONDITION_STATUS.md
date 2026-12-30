# B6 T4 verdict: merge condition status on `development` (AFS-W7-05-P332)

Saved by the orchestrator from the B6 auditor's reply; the text is the auditor's.

**Condition: MET, shown on `development` at `f995d383df19a844c0ff78e1db3c1e8a42ec1b28`.** The B6 PASS at T4 is therefore in effect. However, the literal claim "25 of 25 blobs equal at `f995d383df`" is false, and the register row must not say it.

**Two clarifications**
- **Reference head:** the condition compares against H = `c6e9db83f213fb442e64bb64f9f3506030b0dbb0`, the head of PR 2353. It is not the replay head `2dc968f62b`.
- **Commit to test:** section 5 names "the real merge commit". That is `0a0aa8b09d8c4965ca68ea81f14b020a56b4ea0c`, the squash of PR 2353, which is an ancestor of `f995d383df`.

## Basis

| Check | Command | Result |
| --- | --- | --- |
| `development` head | `git ls-remote origin refs/heads/development` | `f995d383df19…` |
| T4 is an ancestor | `git merge-base --is-ancestor <T4> f995d383df` | exit 0 |
| Merge commit | `gh api …/pulls/2353` | merged, `0a0aa8b09d…`, head `c6e9db83f2…` |
| Part 1: blobs at the merge commit | `git rev-parse <sha>:<path>` for each path in `git diff --name-only <T4> <H>` | **25 of 25 equal H** |
| Same check at `f995d383df` | same | 16 of 25 equal, 9 differ |
| Part 2: allowlist, T4 to `f995d383df` | the permitted `uv run --no-sync python -c "…v(T4, f995d383df)"`, run once | `()`, exit 0 |
| Part 2, second method | `_path_allowed` run in memory with the source at T4 and at `f995d383df` | 33 paths, 0 violations |
| Held paths, G2 to `f995d383df` | `git diff --name-only` on the 7 held paths | 0 files |
| Artifact digests at `f995d383df` | recomputed | 14 of 14 match |

**The `uv run` check:** it imported the helper from the main checkout (HEAD `1933c8794e`), not from `f995d383df`. The in-memory run covers that gap.

**The 9 differing files** were changed by PR 2354, after the merge commit:
- In the seven EBH-7 and red-set files, I compared the text word by word:
  - The status changes from B6 PENDING to PASS, and the pins are recorded as made by the delegates.
  - The digests are regenerated.
  - The red-set addendum's group C wording is clarified.
  - The replay result fields in the manifest are unchanged.
- In the decision register and the SHA ladder, I saw the OD-AF-84 row and the pin rows moved to T4, in output cut to length.

None of what I saw alters the evidence I ruled on.

## Text for the register row

**`closure_evidence`:**

> docs/project/maintainers/qualification/EBH_7_B6_T4_VERDICT_RECORD.md@f995d383df19a844c0ff78e1db3c1e8a42ec1b28: B6 PASS at 277d417a70050850833c078bab1818be92d36145, conditional on the merge; condition met: at merge commit 0a0aa8b09d8c4965ca68ea81f14b020a56b4ea0c (PR 2353) all 25 files changed since 277d417a70 hold the same blobs as at c6e9db83f213fb442e64bb64f9f3506030b0dbb0, and every path changed from 277d417a70 to f995d383df19a844c0ff78e1db3c1e8a42ec1b28 is on the identity allowlist (0 violations); replay run 51984358924; artifact sha256 4ece02d3f0ab51ee5c8f166ea787b3e07cf644aed2c0eb93f3ad5580f8b9941e

**`reopen_condition`:** keep the present text and append:

> Reopen also if the freeze pin moves from 277d417a70050850833c078bab1818be92d36145, if a path outside the identity allowlist changes between that SHA and the freeze candidate, or if the B6 T4 verdict or its merge condition is shown not to hold.

`reopen_condition_basis` now reads "DEFAULT_POLICY (source states none)", so it would need to name this addition.

## A separate question about closing EDER-D-0569

Meeting the merge condition does not by itself satisfy the row's `closure_condition`. That text requires "the independent B6 **re-execution** of the suite at the freeze pin …, incl. replay dispatch". The row's title is "Auditor did not fully re-execute the suite; GHA run is external to the repo".

- I did not run the suite or dispatch the replay. I audited run 51984358924 and parsed its artifact.
- The suite was re-executed at T4 by that GitHub Actions run, not by the auditor.

Whether that is enough is for the row's auditor or the Operator to rule. My verdict must not be cited as an auditor's re-execution.

## What I did not verify

- I ran no pytest, and I did not parse the replay artifact again this time.
- I did not audit the FCS and M3 pin records, OD-AF-84 or the rest of PR 2355. I read only the EDER-D-0569 row, at PR head `41273afa30`.
- I did not run the register's schema or consistency checks on the proposed text.
- I did not read the reviewer's blocking comment. I know it only from your message.
- The result holds for `f995d383df`. Any later commit needs the allowlist check again.

DONE: merge condition MET, shown at merge commit `0a0aa8b09d` and, for the allowlist, through `f995d383df`.
