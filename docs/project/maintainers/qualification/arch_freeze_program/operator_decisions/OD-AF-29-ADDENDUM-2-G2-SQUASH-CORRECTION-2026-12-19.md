# DECISION ADDENDUM 2 - OD-AF-29 (W7-05) G2''' squash-merge correction

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-29-ADDENDUM-2-G2-SQUASH-CORRECTION-2026-12-19 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (held-path fix-pack, OD-AF-28 class C) |
| **Basis** | [`OD-AF-29-ADDENDUM-G2-TRIPLE-PRIME-2026-12-19.md`](./OD-AF-29-ADDENDUM-G2-TRIPLE-PRIME-2026-12-19.md). This addendum makes no new ruling and only corrects the commit that G2''' names. |
| **Date** | 2026-12-19 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

PENDING OPERATOR RATIFICATION.

## Squash-merge correction

Pull request #2219 landed on development as the squash commit `a49ce3dd0f419f0f545218d03d377746681c0e25`, not as a merge commit. The commit `8055683a19dc4a393f209858c9c82f41dc9c6359` named in the first addendum is therefore not an ancestor of development, and the held-path freeze record could not verify it.

`git diff --stat 8055683a a49ce3dd` lists documentation files only (the SHA ladder, the held-path freeze record, the first addendum and the final manifests). No held path differs, so the held paths at `a49ce3dd` are byte-identical to those at `8055683a`.

**G2''' = `a49ce3dd0f419f0f545218d03d377746681c0e25`.** The freeze record (`g2_sha`), the SHA ladder G2 row and the final manifests are re-pinned to it.

## Not decided here

No change of the held-path set, no exception, no qualification status; no M3'' pin.
