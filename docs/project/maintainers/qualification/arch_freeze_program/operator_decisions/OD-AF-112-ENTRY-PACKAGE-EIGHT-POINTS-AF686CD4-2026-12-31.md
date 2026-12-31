# DECISION - OD-AF-112 (AFS-W7-21) entry package of eight points at the M3 candidate af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-112-ENTRY-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31 |
| **Stage** | ARCH-FREEZE AFS-W7-21 (row promotion and counters at the M3 candidate) |
| **Basis** | A package of eight points put to the Operator in chat, each with "yes" recommended, and the Operator's reply. |
| **Date** | 2026-12-31 |
| **Transcribed by** | goal item AFS-W7-21-P448, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The orchestrator showed the Operator, in chat and in Polish, one package of eight points bound to M3 af686cd4, each with the recommendation "yes", and asked whether the Operator confirms all eight points. The points are listed under Decided as put to the Operator; this is the orchestrator's account of them, not a quotation.

## Answer

The Operator replied with one sentence. Its substance, as handed to the recorder (the verbatim Polish wording was not handed to the recorder and is not quoted here):

> I confirm, and continue the roadmap autonomously to the end.

This is read as "yes" to points 1-8. Limit of that reading: the reply names no SHA and no point number. The binding to M3 comes from the package text.

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` only:

1. **HRN-02.** The 19 nodes of `test_tool_life_x_l3_physical_postgresql_qualification.py` are class ENV (no PostgreSQL test server at the fixture endpoint, port 5434, on the frozen Windows machine without Docker). The intermittent red of `test_l3_http_4xx_response_differs_from_lost_ack_uncertainty` is class ENV (Windows test-side race; 5/5 green on the M3 tree). The row is RESIDUAL.
2. **SEC-05.** The absence of a re-run of the 12 Linux-root nodes is accepted as RESIDUAL. The package disclosed that no existing workflow can run them without a tree change and that a local WSL2 run was not attempted.
3. **DOC-01.** The `interaction_surface` documentation defect in five documents, repaired docs-only after the pin, is accepted as RESIDUAL.
4. **I-2.** The seven documentation paths changed after M3 (five from the DOC-01 repair, two Scenario Factory documents from PRs 2402 and 2413) may be added to the EBH-7 allowlist. The list is computed once at the ENTRY head.
5. **EDER.** Points 8 and 9 of OD-AF-82 (EDER-D-0170, D-0172, D-0173) apply at M3 as well.
6. **ec04.** The ec04 red already tolerated by OD-AF-111 point 2 is class OUT.
7. **Counters script.** The script may gain FRZ-DEBT-02 and FRZ-DOC-06 in its exclusion list, per the earlier decision (a change on a held path).
8. **Row promotion.** Of the checklist rows that block ENTRY and are still OPEN (86), rows closed by independent verdicts may be written PASS, and rows with a declared residual may be written PASS with the residual and the Operator decision id noted. The package disclosed that the counters script knows no RESIDUAL status and that promotion is a reserved decision.

## Limits

- Covers exactly these eight points at M3.
- Not ENTRY, not admission (OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b), not CLOSED.
- No other red is tolerated.
- No full CI.
- The X-1 rows stay OPEN.
- The five W8 rows (FRZ-FRZ-01, 02, 09, 10, 13) stay OPEN.
- "Continue autonomously" is not recorded as any further decision.

## Application

Points 1-3 and 8 are applied by the same change in the acceptance checklist and matrix ([promotion map](../w7_records/AFS_W7_21_PROMOTION_MAP_M3.md)). Points 4 and 7 are changes on held paths and are not made by this change.
