# DECISION - OD-AF-79 the three red pdc_x impact-map nodes are OUT; the map is completed after CLOSED

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-79-PDC-X-IMPACT-MAP-OUT-2026-12-26 |
| **Stage** | ARCH-FREEZE AFS-W6-11 (M3 candidate T4 `277d417a70050850833c078bab1818be92d36145`) |
| **Basis** | Decision source: Operator chat, 2026-12-26T17:37:29Z. Question and answer (Polish, verbatim) under **Question** and **Answer**. |
| **Date** | 2026-12-26, Operator chat |
| **Transcribed by** | AFS-W7-05-P302 implementer, on the orchestrator's instruction. The implementer read the option text (16:36:41 UTC), the question (17:33:39 UTC) and the answer (17:37:29 UTC, marked in the log as typed by a human) in the orchestrator session log. |

## Status

RATIFIED (class OUT for the three named nodes only): Operator chat decision 2026-12-26T17:37:29Z, answer verbatim as quoted under **Answer**. Publication of this record is not evidence.

## Question

The question, the last sentence of the orchestrator's message before the answer (Polish, verbatim). One answer covered two points; the second is recorded as OD-AF-80.

> Opcja A dla mapy wpływu (wpis OUT, uzupełnienie po CLOSED) i uznanie audytora AI dla `277d417a70` — potwierdzasz oba?

Option A as the orchestrator had stated it (2026-12-26T16:36:41Z, Polish, verbatim):

> **Opcja A (rekomendowana):** wpisać te 3 testy do rejestru jako OUT, a uzupełnienie mapy zrobić po CLOSED. G2 zostaje, wystarczy jedno ponowne przypięcie M3. Koszt: znana, zapisana czerwień w zamkniętym stanie.

## Answer

Polish, verbatim:

> Potwierdzam oba, kontynuuj autonomicznie do końca

English translation by the transcriber: "I confirm both, continue autonomously to the end."

## Scope

- Decided: these three nodes are OUT, and completing the impact map is deferred until after CLOSED (DF-234):
  - `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check`
  - `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped`
  - `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`
- Not decided: any other red node, any SHA, the M3 pin, any PASS claim, ENTRY, CLOSED, any qualification status, any specification text.

## Facts stated by the orchestrator with the option (not verified by the transcriber)

46 product modules have no impact-map row; the three nodes have been red since 2026-12-24, also at G2 and M3; a module without a row escalates to a FULL audit, so no audit coverage is lost; the map lives under `intergrax/`, so adding rows would change the product tree against G2.

## Application to the known-red register

Not applied by the package that publishes this record. The three nodes are the registered nodes of row KR-31 (red class FIXED), and the register gate `tests/unit/docs/test_known_red_classification.py` fixes the row count and the list of OUT rows. That test is outside the executable-identity allowlist, so changing it would move the M3 candidate. Until the register is changed, `known_red_register.v1.json` does not show these nodes as OUT. The record form until then is decided by [OD-AF-81](OD-AF-81-T4-RED-SET-RECORD-FORM-2026-12-26.md).
