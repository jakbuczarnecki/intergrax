# DECISION ADDENDUM - OD-AF-36 (AFS-W7-14) G2 squash-merge correction

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-36-ADDENDUM-G2-SQUASH-CORRECTION-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-14 (registry closure, FRZ-PLG-07, R22 option b) |
| **Basis** | [`OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20.md`](./OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20.md); precedent [`OD-AF-29-ADDENDUM-2-G2-SQUASH-CORRECTION-2026-12-19.md`](./OD-AF-29-ADDENDUM-2-G2-SQUASH-CORRECTION-2026-12-19.md). This addendum makes no new ruling and only corrects the commit that G2 names. |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-14 implementer, on the orchestrator's instruction |

## Status

PENDING OPERATOR RATIFICATION.

## Squash-merge correction

Pull request #2244 landed on development as the squash commit `e8356313cd0abf0f3a9612a7b4e8de94e3ac814b`, not as a merge commit. The commit `1d1f39c3c04333c352942cd21f5aba8206fd6e53` named in OD-AF-36 is therefore not an ancestor of development, and the held-path freeze record could not verify it.

`git diff --stat 1d1f39c3 e8356313` lists documentation files only (architecture docs from #2243, the SHA ladder, the held-path freeze record, the operator decision register, the OD-AF-36 record, the W7 records and the final manifests). The held-path set of `scripts/governance/held_paths.py` matches none of the 15 changed paths: no held path differs, so the held paths at `e8356313` are byte-identical to those at `1d1f39c3`.

**G2 = `e8356313cd0abf0f3a9612a7b4e8de94e3ac814b`.** The freeze record (`g2_sha`), the SHA ladder G2 row and the final manifests are re-pinned to it.

## Not decided here

No change of the held-path set, no exception, no qualification status; no FCS/M3'''' pin.
