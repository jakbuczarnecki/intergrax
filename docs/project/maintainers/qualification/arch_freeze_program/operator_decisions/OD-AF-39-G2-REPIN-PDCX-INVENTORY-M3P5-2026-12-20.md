# DECISION - OD-AF-39 (AFS-W7-16) G2 re-pin for the PDC-X inventory mapping of SECURITY_ARCHITECTURE.md

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-39-G2-REPIN-PDCX-INVENTORY-M3P5-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-16 |
| **Basis** | Precedent: [`OD-AF-37-W7-FINAL-PACKAGE-G2-FCS-M3-REPIN-2026-12-20.md`](./OD-AF-37-W7-FINAL-PACKAGE-G2-FCS-M3-REPIN-2026-12-20.md). The OD-AF-38 package (#2254) was ruled by the Operator on 2026-12-20T20:47Z ("tak" to "1-8 A, item 8 extended with CONFIG-X fixes and a new pin M3^5"). |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-16 implementer, on the orchestrator's instruction |

## Status

Proposed; effective when the Operator merges this PR. Publication of this record is not evidence.

## Scope

The OD-AF-38 package (#2254) and the PDC-X inventory mapping of `docs/project/architecture/SECURITY_ARCHITECTURE.md` (#2255 follow-up; red push gate run 50681207607) changed held paths (`scripts/qualification/pdc_x_inventory.py`) after the OD-AF-37 pin, so the held-path freeze guard reports FREEZE_HOLD.

## G2 re-pin

**G2 = `f44172574291fed6d0ed6a34847520c8be439077`** now, the last non-docs commit of this branch (previous G2 = `eb81d8fd5a9b476288756109799cf27eb298e986`). The PR lands with a merge commit (`History: preserve`), so G2 stays an ancestor of development.

## Conditions

- The M3^5 / FCS pin and the section 1.8 checkpoint follow in a separate addendum.
- Acceptance criteria are unchanged.

## Not decided here

The R re-bind, ENTRY, CLOSED, any PASS claim and any qualification status.
