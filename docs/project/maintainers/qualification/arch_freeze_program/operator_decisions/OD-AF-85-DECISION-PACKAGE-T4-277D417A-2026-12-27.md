# DECISION - OD-AF-85 eight Operator decisions at M3 candidate 277d417a70: cross-tenant read fixed now, seven points accepted

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-85-DECISION-PACKAGE-T4-277D417A-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (M3 candidate T4 `277d417a70050850833c078bab1818be92d36145`, G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`) |
| **Basis** | Decision source: the Operator's own answer in chat, 2026-12-27T05:48Z, to the consolidated decision package issued as `ESCALATION: scope-cost` late on 2026-12-26. |
| **Date** | 2026-12-27, Operator chat |
| **Transcribed by** | AFS-W7-05-P335, on the orchestrator's instruction. The transcriber took the answer and the content of the points from that instruction and did not read the orchestrator session log; the question text is therefore not quoted verbatim. |

## Status

RATIFIED (the eight points below only): Operator chat decision 2026-12-27T05:48Z. Publication of this record is not evidence.

## Answer

In substance: "1: A, 2-8: A".

## Decided

Verdicts named below are those of the T4 row verdict index [`AFS_W7_T4_ROW_VERDICT_INDEX.md`](../w7_records/AFS_W7_T4_ROW_VERDICT_INDEX.md). Source files are under `../w7_records/`.

1. **Cross-tenant read through `rag.retrieve`** (the tool argument tenant is used instead of the run tenant; DF-250; [WP-G triage](../w7_records/rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md), reading A). Rows FRZ-TEN-04, FRZ-TEN-11 and FRZ-HRN-08 are FAIL; FRZ-TEN-02 and FRZ-TEN-05 are NOT DETERMINABLE. **Option A:** fix now by a product change, take a new pin and qualify the changed scope only. CLOSED moves accordingly.
2. **FRZ-REG-07** ([WP-K addendum 2](../w7_records/rows_m3_277d417a/WP_K_RERULING_T4_REG07.md)): the unmatched red node `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py::test_the_shipped_context_entry_point_does_not_block_a_strict_catalog` is a known red of class OUT; repair after CLOSED (DF-242).
3. **FRZ-DOC-01** (four documents show `interaction_surface` as current; DF-240; [WP-J addendum](../w7_records/rows_m3_277d417a/WP_J_RERULING_T4.md) section 2.2): RESIDUAL.
4. **FRZ-PLG-08** (the reopen sentence is missing in `PLATFORM_PLUGINS.md`; DF-241; [WP-J addendum](../w7_records/rows_m3_277d417a/WP_J_RERULING_T4.md) section 5): RESIDUAL.
5. **FRZ-SEC-05** (DF-247; [WP-G addendum](../w7_records/rows_m3_277d417a/WP_G_RERULING_T4.md) point 4): the three replays run, against one authorised by OD-AF-41 ruling 7, are accepted.
6. **FRZ-REG-05** ([WP-K addendum](../w7_records/rows_m3_277d417a/WP_K_RERULING_T4.md)): the reading that the class OUT nodes of OD-AF-79 are outside the row is confirmed.
7. **FRZ-HRN-08, `EX-L-10`** ([exception confirmation at M3](../w7_records/AFS_W7_10_EXCEPTION_CONFIRMATION_M3.md); [WP-E ruling after triage](../w7_records/rows_m3_277d417a/WP_E_RERULING_T4_AFTER_TRIAGE.md)): RESIDUAL.
8. **Strict-posture sandbox fallback** (DF-249, Low, no shipped host reaches it; established by reading, no probe; [WP-G triage](../w7_records/rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md), reading B): RESIDUAL, recorded limitation.

## Scope and limits

- Points 2-8 are bound to the rows as ruled in the T4 row verdict index. They carry to the new pin only where the ruled evidence is unchanged.
- Point 1 is not a PASS for any TEN row and does not lift the FAIL of FRZ-HRN-08. The rows are re-ruled by the row auditors after the fix.
- Point 7 covers the `EX-L-10` item only, not the other content of FRZ-HRN-08.
- This record changes no verdict: the verdict files and the index are not edited; re-ruling belongs to the row auditors.
- Not decided: ENTRY, admission, CLOSED, any row not named above, any PASS claim, any other red node, any other SHA, any qualification status, any specification text.

## Application to the known-red register

Not applied: no register row is added or changed. Until CLOSED the record of the class of the node in point 2 is this decision.
