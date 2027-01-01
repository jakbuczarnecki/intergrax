# DECISION - OD-AF-114 (AFS-W7-22) six entry-condition points at the M3 candidate af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-114-ENTRY-CONDITIONS-SIX-POINTS-AF686CD4-2026-12-31 |
| **Stage** | ARCH-FREEZE AFS-W7-22 (entry condition map at the M3 candidate) |
| **Basis** | A question naming six points put to the Operator in chat, and the Operator's reply. |
| **Date** | 2026-12-31 |
| **Transcribed by** | goal item AFS-W7-22-P455, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The orchestrator asked the Operator, in chat: "Do you confirm the six points (OD-AF-26 at M3, DF-285, form of the check, M08, QUAL-X-P0, DF-280)?" The six points are listed under Decided as put to the Operator; this is the orchestrator's account of them, not a quotation.

## Answer

The Operator replied with one word, "tak" (Polish for "yes"):

> Yes.

This is read as "yes" to points 1-6. Limit of that reading: the reply named neither the SHA nor the points; the question did.

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` only:

1. **OD-AF-26 at M3.** The scopes of OD-AF-26 rulings R1, R2, R4 and R5 apply at M3 too (entry conditions M10.4 and the SQLite annex M10.A).
2. **DF-285.** The 315 p233 dispositions stay without an independent replay, as an explicit declared residual; M21 is closed with that reservation. Told to the Operator plainly: this is consent to the absence of verification, not a substitute for it; the alternative (a test run) was not chosen.
3. **Form of the L499 check.** OD-AF-82 point 12 applies at M3: the entry (L499) check is performed by the independent auditor as a documented manual check.
4. **M08.** At M3 the Operator adopts the narrower reading: the versioning gate covers only the registered `PUBLIC_STABLE` contracts. The rest of the frozen manifest is accepted as a declared residual, including the 7 known `VERSION_REQUIRED_BUT_MISSING` surfaces, which are left unrepaired. Extending the gate to the manifest goes to the post-CLOSED correction list (DF-302). Told to the Operator plainly: this is the weakest point; ENTRY is then without versioning proof for most contracts; the alternative was a new G2.
5. **QUAL-X-P0.** The roadmap row `QUAL-X-P0` (line 582, "INDEPENDENTLY VERIFIED - SCOPED") does not block the M01 counter (the same reading as for SCHED-01 in OD-AF-113 point 4).
6. **DF-280.** The `pdc_x` node of DF-280 (green only in an isolated rerun) in the A cells of `FRZ-REL-05` and `FRZ-REL-11` is accepted as a declared residual.

## Limits

- Covers exactly these six points at M3.
- Not ENTRY, not admission, not CLOSED.
- No other red is tolerated.
- No CI.
- No PASS beyond what is listed.

## Recorder's notes (not part of the decision)

- Point 1 names R1, R2, R4 and R5. OD-AF-26 ruling R3 is not named.
- OD-AF-82 point 1 ("product tree" means product paths) is not named and is not carried to M3 by this record.

## Application

Points 1, 2, 4 and 5 are applied by the same change in the [entry condition map](../w7_records/AFS_W7_22_RM499_ENTRY_MAP_M3.md); point 6 in the A cells of `FRZ-REL-05` and `FRZ-REL-11` in the [acceptance checklist](../../PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md); points 2 and 4 are also referenced at DF-285 and DF-302 in [`ARCH_FREEZE_DEFERRED_FINDINGS.md`](../ARCH_FREEZE_DEFERRED_FINDINGS.md). Point 3 changes no row; it governs the form of the second L499 check.
