# DECISION - OD-AF-27 (W7-15) X-1 extension to the live sub-row (B)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-27-W7-X1-EXTENSION-2026-12-19 |
| **Stage** | ARCH-FREEZE AFS-W7-15 (also serves AFS-W7-16, AFS-W7-17, AFS-W7-19) |
| **Basis** | Operator chat reply "Rozszerz X-1 (OD-AF-27)" on 2026-12-19 to the question "Which option for Path B: extend X-1 (OD-AF-27) or amend spec l.1188?" in the orchestrator chat (Claude Code). Ratification of this record is the Operator's merge. |
| **Date** | 2026-12-19 |
| **Transcribed by** | AFS-W7-15 implementer, on the orchestrator's instruction |

## Status

DECIDED (Operator chose to extend X-1, 2026-12-19)

## Statement

Spec exclusion X-1 (ARCH_FREEZE_DELIVERY_SPECIFICATION.md l.60) covered only FRZ-PRD-01, FRZ-PRD-02, FRZ-PRD-03 (live profile), FRZ-PRD-08 (live environment) and FRZ-SEC-04 (live IdP). The checklist Path B (PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md l.68 and the per-row table l.79-89, DP-34, DP-35) also keeps the live sub-row (B) OPEN under PROD-Q for 12 further rows. With spec l.1188 ("family OPEN = 0 and BLOCKED = 0 except X-1/X-3 rows"), the families REG, SEC, REL and PRD could not close.

## Decision

1. **Extension.** X-1 is extended to the live sub-row (B) of these 12 rows: FRZ-REG-08, FRZ-SEC-01, FRZ-SEC-09, FRZ-REL-03, FRZ-REL-05, FRZ-REL-08, FRZ-REL-09, FRZ-REL-10, FRZ-REL-11, FRZ-PRD-04, FRZ-PRD-11, FRZ-PRD-12.
2. **A/B rule.** The live sub-row (B) stays OPEN under PROD-Q and counts as an X-1 row. The architecture sub-row (A) of each row is NOT excluded and must still PASS. No tenant, fail-closed, contract or execution-protection obligation moves to B.
3. **Nothing else changes.** No other criterion changes and nothing is weakened.

## Consequence

- Spec l.1188 (family acceptance "OPEN = 0 and BLOCKED = 0 except X-1/X-3 rows") and l.1213 ("only X-1 rows OPEN after W8") now include the live sub-row (B) of the 12 rows; the families can close when every sub-row (A) is PASS.
- FRZ-FRZ-01 and FRZ-FRZ-02: the residual OPEN set at closure may contain only X-1 rows, now including these live sub-rows (B); any other OPEN or BLOCKED row, and any sub-row (A) not PASS, still blocks them.
- Edited by this item: spec l.60 and the exception column of the 12 per-row entries ("X-1 (live sub-row B, OD-AF-27)"); the checklist "Path B exclusions X-1 and X-2" X-1 row; the register row OD-AF-27.

## Evidence

- Spec l.60, l.1188, l.1213; checklist l.68, l.79-89, l.99-103; matrix Appendix B (A/B chain of 14 rows).

## Not decided here

No change of any code, test, qualification status or FRZ row status; no PASS claim for any sub-row (A); no ENTRY, no CLOSED.
