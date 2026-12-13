# II-W0-06 - ARCH-FREEZE owner record (S1)

**Record id:** AF-OWNER-II-W0-06-S1-01
**Date:** 2026-12-13
**Authority:** the Operator, also acting as ARCH-FREEZE owner, under [`OD-II-W0-06-ADOPTION-01`](II-W0-06_OPERATOR_ADOPTION_DECISION.md) (decision D-1; AM-13 of the package `II-W0-06_ADOPTION_PACKAGE.md`, locator `a28cf1d2027ebf1de9ea7f33c43d3e008868f97d`).
**Scope:** definition only (S1). This record is not S2 (no criterion is declared satisfied; every evidence cell stays `EVIDENCE_PENDING`) and not `FOUNDATION-ACCEPTED`. The ARCH-FREEZE program files are not edited.

## 1. Ratified

1. The 46 rows of `RM499_ENTRY_MAP.md` (blob `cfff60abd317`) are the mandatory ARCH-FREEZE predicates preserved in the Foundation binding S1, with the scope, accepted limitations, required verdict and evidence locator of section 2.1 of the package: `RM499-P1`, `RM499-P2`, `RM499-M01`, `RM499-M02`, `RM499-M03`, `RM499-M04`, `RM499-M05`, `RM499-M06`, `RM499-M07`, `RM499-M08`, `RM499-M09`, `RM499-M10.1`, `RM499-M10.2`, `RM499-M10.3`, `RM499-M10.4`, `RM499-M10.5`, `RM499-M10.6`, `RM499-M10.7`, `RM499-M10.A`, `RM499-M11`, `RM499-M12`, `RM499-M13`, `RM499-M14`, `RM499-M15`, `RM499-M16`, `RM499-M17`, `RM499-M18`, `RM499-M19`, `RM499-M20`, `RM499-M21`, `RM499-M22`, `RM499-M23`, `RM499-M24`, `RM499-M25a`, `RM499-M25b`, `RM499-M25c`, `RM499-M25d`, `RM499-M25e`, `RM499-M25f`, `RM499-M26`, `RM499-M27`, `RM499-M28`, `RM499-M29`, `RM499-M30`, `RM499-M31`, `RM499-PB1`.
2. The MEP-AF2 closure matrix N1-N13 (`MEP-AF2_v2.1.md`, blob `c6c7034c988b`, section N) is bound by reference through `ARCH-FREEZE` = CLOSED (graph edge `ARCH-FREEZE -> FOUNDATION-ACCEPTED`). No explicit RM499-style rows are added for N5-N13.
3. `INTELLIGENCE-X` is outside N1-N13 and outside the 46 rows; it is not a predecessor of `ARCH-FREEZE` (roadmap quantifiers amended by AM-03, no predecessor added, removed or reworded).
4. Path B live-scoped `OPEN` allowances on the applicable rows are preserved as written.

## 2. Sources and digests (unchanged by this record)

| Document | Blob |
|---|---|
| `ARCH_FREEZE_ROADMAP.md` | `0e394fdae962` |
| `arch_freeze_program/MEP-AF2_v2.1.md` | `c6c7034c988b` |
| `arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` | `955f8b40e4a4` |
| `arch_freeze_program/RM499_ENTRY_MAP.md` | `cfff60abd317` |

## 3. Limits

`ARCH-FREEZE` is not closed by this record; no row is certified. S2 (exact-SHA evidence per row after the freeze) and `FOUNDATION-ACCEPTED` (II-W0-07) remain separate steps.
