# AFS-W7-22: second L499 check verdict on the entry condition map at M3 (AFS-W7-22-P457)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-22, :1327-1335).

## Nature

- Recorder's transcription of the result of a second independent L499 check of [`AFS_W7_22_RM499_ENTRY_MAP_M3.md`](AFS_W7_22_RM499_ENTRY_MAP_M3.md), after the [first verdict](AFS_W7_22_L499_CHECK_FIRST_VERDICT_M3.md). The recorder rules on nothing.
- The form of the check (independent auditor, documented manual check, OD-AF-82 point 12) is confirmed for M3 by OD-AF-114 point 3.
- It records no ENTRY, promotes no row and closes no stage.
- Date of the check: 2026-12-31. The auditor read at `cbd34f703b`. M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Verdict

**NOT PASS**, with one refusal: M04.

| Result | Count | Rows |
|---|---|---|
| CONFIRMED | 7 | includes M26 as W8 scope |
| CONFIRMED-WITH-RESIDUAL | 16 | - |
| REFUSED | 1 | M04 |
| Not opened by this check | 20 (as reported) | P2, M09, M10.2, M10.3, M10.5, M10.6, M10.7, M11, M12, M13, M14, M15, M18, M19, M20, M23, M24, M25a, M25b, M25c, M25d |

The other ruled conditions, 23, hold.

Recorder's note on the counts (not part of the verdict): the ids listed as not opened number 21, not 20. The map has 46 ids; 23 + 1 + 21 = 45 and 23 + 1 + 20 = 44. The account given to the recorder does not name the rows behind the 7 and the 16, so the difference is **not resolved** here and no row is assigned by the recorder.

## Reason for the refusal (auditor's)

| Row | Reason |
|---|---|
| M04 | Three INV-27 no-answer paths have no test node at M3; the probes were last run at older SHAs (`AFS_W7_D1_HARNESS_FINAL_RECORDS.md`:555); the limits are not re-derived at M3 (:592); the sole authority is OD-AF-47 ruling 7, which has no SHA clause. |

Recorder's note (not part of the verdict): the same file, section 8.6 (:595-603, :620-622, :637-639), records a local run of the three probes on tree `c9eeb21e3a`, non-docs tree equal to M3 (13 + 17 + 5 passed; section 8 awaits independent confirmation). Line :555 belongs to the table of section 8.3, written before that run. The absence of a test node is unchanged by it.

## Other notes (auditor's)

| Note | Content |
|---|---|
| i | M04 does not need OD-AF-82 point 1. |
| ii | `FRZ-FRZ-11` `PASS — SCOPED` (and the same wording on other rows) does not break the ENTRY quantifier, but conflicts with the specification rule that SCOPED is never final (`Spec`:75). To settle before CLOSED. |
| iii | The decisions do take `FRZ-DEBT-02` and `FRZ-DOC-06` out of the entry quantifier at M3. The counters script still exits 1; AFS-W7-21 must not be reported as a script PASS. |
| iv | SEC-05 / SEC-06 parent and sub-row wording defect; not an entry blocker. |
| v | OD-AF-113 point 1 is sufficient with residual; the seven-path list must be re-read at the ENTRY head. |

## Low findings (auditor's)

| Finding | Recorder's check of the location |
|---|---|
| Map row M04: stale checklist line cites and "M3 `026479a8`" (DF-294). | The row cited `Checklist`:290; row `FRZ-HRN-01` is at :292. The "M3 `026479a835...`" wording is in that checklist cell, not in the map row text. DF-294 records the same wording for `FRZ-HRN-02` (:293). |
| Stale statement that no FREEZE audit exists at M3. | `AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md`:55. A FREEZE run at M3 is recorded in `AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md`:59-76. |

## Addressed after the verdict

The verdict above is unchanged and stays NOT PASS. Whether the point is sufficiently addressed is not ruled here; the recorder rules on nothing.

| Item | How addressed |
|---|---|
| M04 | [OD-AF-115](../operator_decisions/OD-AF-115-M04-OD-AF-47-RULING-7-AT-AF686CD4-2026-12-31.md): OD-AF-47 ruling 7 applies at M3; M04 is closed with a declared residual. The three paths still have no test node. |
| Low finding: map row M04 | Line cite corrected in the map; the checklist cell is not edited. |
| Low finding: equivalence record :55 | Dated correction note added beside the statement; the statement is kept. |
| Notes ii, iii, iv, v | **NOT addressed** by this change. |

## Note on the counts (2026-12-31, AFS-W7-22-P459)

Not part of the verdict; the verdict is unchanged. The map has 46 ids. The list of ids not opened names 21 distinct ids of the map, so the reported "20" does not match its own list. That leaves 46 - 21 = 25 ids outside the list, while the reported results give 7 CONFIRMED + 16 CONFIRMED-WITH-RESIDUAL + 1 REFUSED = 24 (that is, 23 rows that hold and M04). One id is therefore not accounted for. The record does not say which rows are behind the 7 and the 16, so which id it is **cannot be determined** from the record, and the recorder assigns none.
