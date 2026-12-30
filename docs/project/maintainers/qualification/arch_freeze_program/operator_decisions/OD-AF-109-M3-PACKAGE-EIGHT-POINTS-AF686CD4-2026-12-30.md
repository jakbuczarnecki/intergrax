# DECISION - OD-AF-109 (AFS-W7-05) package of eight points at the M3 candidate af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-109-M3-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-30 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (row verdicts and remaining evidence at the M3 candidate) |
| **Basis** | A package of eight points put to the Operator in chat, and the Operator's reply. |
| **Date** | 2026-12-30 |
| **Transcribed by** | goal item AFS-W7-05-P423, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

## Question

The orchestrator put one package of eight points to the Operator in chat, each point bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`, stating that option A is the recommendation for every point, and asked which option the Operator chooses for points 1-8. The points are listed under Decided, with option A as offered; this is the orchestrator's account of them, not a quotation.

## Answer

The Operator's whole reply, verbatim (Polish):

> wybierz rekomendowane

English: "choose the recommended ones".

This is read as option A for points 1-8. Limit of that reading: the reply itself names neither the SHA nor the points.

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` (M3, with G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`) only, option A as offered:

1. **W7-03.** One dispatch of `enterprise-audit-nightly.yml` in FREEZE mode on a ref whose head is exactly M3 (about 14 minutes, not full CI).
2. **Reviewer independence.** The independence of the AI reviewer sub-session is recognised for the AFS-W6-13 predecessor rows 1-3 and 6-10 and for the W7 row verdicts at M3.
3. **ROADMAP-REPLAY-X.** Rows 12, 52 and 53 stay RESIDUAL (not PASS) at M3, with a read-only check of rows 52 and 53.
4. **PDC-X (row 10).** It may be closed with its three red impact-map nodes as a declared residual (not PASS; the nodes are class OUT under OD-AF-107).
5. **Waiver R-W6-08** reaches ENT-AUDIT-X at M3.
6. **DIST-SCALE-X (row 3).** Closed within the envelope of the part that needs no database; the PostgreSQL/RabbitMQ workloads, not runnable on this machine without Docker, are RESIDUAL (not PASS).
7. **W7 rows without evidence at M3** (124 PENDING rows, about 635 cited test files). Final certification by one collective CI run of those suites at M3, the single full run at the end. This is the Operator's consent for that one run only.
8. **The eight questions** of the consolidated Operator question in [`AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md`](../w7_records/AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md): yes to all as proposed there, each bound to `af686cd4`:
   1. OD-AF-82 point 2: keep DOC-06 and DEBT-02 as X-1 exclusions.
   2. OD-AF-82 point 3: accept the unwired HRN-08 points as RESIDUAL (the record states that the RAG tenant cause of its FAIL is fixed).
   3. OD-AF-82 point 4: accept DEBT-04 (PDC-D6-R024) as RESIDUAL.
   4. OD-AF-82 point 5: accept EX-L-04 and EX-L-14 (FRZ-08).
   5. OD-AF-82 point 6: keep PLG-02 as N/A WITH EVIDENCE (X-3).
   6. OD-AF-82 point 13: the W8 rows FRZ-01, 02, 09, 10, 13 are ruled by the independent auditor in W8-03 and ratified by the Operator, as before.
   7. OD-AF-82 point 14: the AI row reviewer and auditor is independent for row verdicts.
   8. W7-23: publication SHAs that precede M3, with an identical tree outside `docs/`, satisfy its identity acceptance.

The cited record states that PENDING rows, DEBT-04's unrun tests included, still need their runs.

## Not covered

- A PASS of any row, node or audit.
- Tolerance of any other red result.
- ENTRY, admission (OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b), CLOSED.
- Any CI run beyond those of points 1 and 7.
- Any other SHA.
