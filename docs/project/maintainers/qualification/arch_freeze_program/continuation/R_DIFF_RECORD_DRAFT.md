# DRAFT — AFS-W4-03 R diff record

**DRAFT — no outcome claimed.** SHAs, counts and results are open.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W4-03.

| Field | Value |
| --- | --- |
| G2 (40-hex, tree) | open |
| R (40-hex, tree) | open |
| `git merge-base --is-ancestor <G2> <R>` exit | open |
| R ancestor of `development` | open |

## git diff --name-only G2 R

```text
git diff --name-only <G2> <R>
git diff --name-only <G2> <R> | grep -vc '^docs/'     # outside docs, required 0
```

Count: open. Outside `docs/`: open.

```text
<paths>
```

## Squash or merge notes

open

## Not covered

No FCS, M3, ENTRY, closure, audit verdict or qualification status.
