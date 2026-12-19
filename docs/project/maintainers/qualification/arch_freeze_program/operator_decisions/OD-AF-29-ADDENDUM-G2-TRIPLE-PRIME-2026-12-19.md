# DECISION ADDENDUM - OD-AF-29 (W7-05) G2''' (new G2 of the held-path fix-pack)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-29-ADDENDUM-G2-TRIPLE-PRIME-2026-12-19 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (held-path fix-pack, OD-AF-28 class C) |
| **Basis** | [`OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md`](./OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md), option A. This addendum makes no new ruling and only names the commits, as that record and the precedent addendum G2'' of `OD-AF-W4-01-R1-G2-REPIN-2026-12-16.md` provide. |
| **Date** | 2026-12-19 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

PENDING OPERATOR RATIFICATION (ratified by the Operator's merge of the fix-pack pull request with a merge commit).

## G2'''

- **G2''' = `8055683a19dc4a393f209858c9c82f41dc9c6359`**, the last commit of the fix-pack pull request (branch `afs-w7-fixpack-b`) that changes a held path. Previous G2 (G2'') = `bcb445293091656b47c22d6589b23398c0c23666`. Reason: W7 re-entry held fix-pack (OD-AF-28 class C).
- Every commit of the pull request after G2''' changes docs only: `held_path_freeze.v1.json` (`g2_sha` and a new history entry naming this file), the `G2` row of `ARCH_FREEZE_SHA_LADDER.md`, and this addendum.
- EBH-7 pins: the `TEST_EXECUTION_SHA` / `EVIDENCE_PUBLICATION_SHA` pins of the EBH-7 files are at M3' `4ca3faaa6c935424ecfb4ac027ae6222317cb412` and are not G2 pins any more; they are not changed here. M3'' is pinned later by the Operator.

## Merged source pull requests (branch heads, merged into `afs-w7-fixpack` with `--no-ff`, in this order)

| PR | Branch | Head |
| --- | --- | --- |
| #2211 | `afs-w7-r-plg07` | `9deb09eb495c33e6d8a9cf81668304f075afd6ff` |
| #2213 | `afs-w7-r-q2d2` | `d9b5d72c14a0a7213f13ade3561e313dc5917035` |
| #2214 | `afs-w7-r-ten` | `5311421b39a981f14b78781800463cd902a1f404` |
| #2217 | `afs-w7-r-cfg` | `ea6b967289e49ec6a642da42b0ad90d9facffaff` |
| #2216 | `afs-w7-r-ctr03` | `ed87d9783b58719d1e19ae6a6bf515817f7b9d48` |

No merge conflicts. CI boundary-gates rejected the direct import of `intergrax.integrations._shared.config` in `intergrax/applications/_shared/package_wiring.py` (CFG C-1 merge); the fix commit `8055683a19dc4a393f209858c9c82f41dc9c6359` reads the binding through `intergrax.integrations.registry.factory.build_profile_from_env` (same `INTERGRAX_INTEGRATION_EMBEDDING_PROVIDER` variable, same error) and is the last held-path commit, hence G2'''. A pin to the earlier merge commit of this branch was superseded before merge and is not part of this record.

## Held-path verification

`uv run --no-sync python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` at the docs-only head after the re-pin commit prints:

```text
FREEZE_HOLD: 0 held path(s) changed since 8055683a19dc4a393f209858c9c82f41dc9c6359, 0 without a valid exception
```

Against the old G2'' the same script reported 35 changed held paths before the re-pin, which is the content of this fix-pack.

## FCS

FCS: re-pinned after the merge to the fix-pack merge commit on development (held paths equal G2'''), checkpoint 1.8 run there; named in a later addendum (OD-AF-29 option A, OD-AF-W4-01-R1 B5).

## Squash-merge correction

Pull request #2219 landed on development as the squash commit `a49ce3dd0f419f0f545218d03d377746681c0e25`, not as a merge commit, so `8055683a19dc4a393f209858c9c82f41dc9c6359` is not an ancestor of development. `git diff --stat 8055683a a49ce3dd` lists documentation files only (the SHA ladder, the held-path freeze record, this addendum and the final manifests); no held path differs. The held paths at `a49ce3dd` are therefore byte-identical to those at `8055683a`, and **G2''' = `a49ce3dd0f419f0f545218d03d377746681c0e25`**. The freeze record (`g2_sha`), the SHA ladder G2 row and the final manifests are re-pinned to it. Status stays PENDING OPERATOR RATIFICATION.

## Not decided here

No change of the held-path set, no exception, no qualification status; no M3'' pin.
