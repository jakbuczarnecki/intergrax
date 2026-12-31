# AFS-W7-22: first L499 check verdict on the entry condition map at M3 (AFS-W7-22-P454)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-22, :1327-1335).

## Nature

- Recorder's transcription of the result of an independent auditor's L499 check (OD-AF-82 point 12 form) of [`AFS_W7_22_RM499_ENTRY_MAP_M3.md`](AFS_W7_22_RM499_ENTRY_MAP_M3.md). The recorder rules on nothing.
- This is a **first** verdict. A second check follows the map corrections and the Operator decisions.
- It records no ENTRY, promotes no row and closes no stage.
- Date of the check: 2026-12-31. The auditor read at `7b0d21993a`. M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Verdict

**NOT PASS.**

| Result | Count | Rows |
|---|---|---|
| CONFIRMED | 22 | - |
| CONFIRMED-WITH-RESIDUAL | 11 | - |
| REFUSED | 7 | M08, M10.4, M10.A, M21, M25e, M25f, M26 |
| Pending at the time of the check | 4 | M01, M02, M27, PB1 (since covered by OD-AF-113) |
| W8 scope confirmed | 2 | - |
| Total | 46 | |

## Reasons for the refusals (auditor's)

| Row | Reason |
|---|---|
| M08 | No record equates the `PUBLIC_STABLE` gate with "frozen public contract". |
| M10.4, M10.A | They rest on OD-AF-26 R1, R2, R4, R5, which has no SHA clause and no carry to M3. |
| M21 | DF-285: 315 p233 dispositions are `IMPLEMENTED - PENDING VERIFICATION`, with no decision. |
| M25e, M25f | The only citation is `AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md`:36, the FULL-mode row that the record itself says does not satisfy the acceptance text. The evidence is at :61 and :76 of the same record. |
| M26 | The roadmap clause means the post-freeze baseline (`FRZ-FRZ-13`, W8, AFS-W8-02). |

## Other notes (auditor's)

| Note | Recorder's check of the location |
|---|---|
| OD-AF-82 point 12 (form of the L499 check) is not carried to M3. | OD-AF-82 is bound to G2 `75879377` and M3 candidate `277d417a70`; no point 12 carry was found in the OD-AF-109, OD-AF-112 or OD-AF-113 records. |
| OD-AF-82 point 1 is relied on in `AFS_W7_D1_HARNESS_FINAL_RECORDS.md`. | Line 323. |
| M06 should be labelled WITH DECLARED RESIDUAL. | `AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md`, section 10.6: a scoped equivalence, not one certifying run on one SHA; four reds are class OUT under OD-AF-107. |
| Freeze checklist line 320 reads `PASS — SCOPED`. | At `7b0d21993a` line 320 is row `FRZ-FRZ-11`. |

## Follow-up

The corrections that need no Operator decision are applied to the map in the same change. M10.4, M10.A and M21 are set to `NOT EVIDENCED AT M3` pending an Operator decision. M08 is set to `NOT EVIDENCED AT M3`; its gap is recorded as DF-302.
