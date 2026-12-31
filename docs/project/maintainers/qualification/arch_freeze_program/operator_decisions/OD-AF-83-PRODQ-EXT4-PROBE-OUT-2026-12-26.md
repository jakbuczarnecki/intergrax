# DECISION - OD-AF-83 the prod_q ext4 probe red at T4 is class OUT; test repair after CLOSED

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-83-PRODQ-EXT4-PROBE-OUT-2026-12-26 |
| **Stage** | ARCH-FREEZE AFS-W6-11 (M3 candidate T4 `277d417a70050850833c078bab1818be92d36145`) |
| **Basis** | Decision source: Operator chat, 2026-12-26T20:17:53Z. Question and answer (Polish, verbatim) under **Question** and **Answer**. |
| **Date** | 2026-12-26, Operator chat |
| **Transcribed by** | AFS-W7-05-P306 (AFS-W7-05-P302 implementer), on the orchestrator's instruction. The implementer read the question (20:02:09 UTC) and the answer (20:17:53 UTC, marked in the log as typed by a human) in the orchestrator session log. |

## Status

RATIFIED (class OUT for this one node at T4 only): Operator chat decision 2026-12-26T20:17:53Z, answer verbatim as quoted under **Answer**. Publication of this record is not evidence.

## Question

The orchestrator's message before the answer (Polish, verbatim, complete):

> Trzecia recenzja PR 2353: **FAIL**, jedno ustalenie blokujące, tym razem merytoryczne. Poprawki końców linii przeszły, reszta bez zastrzeżeń.
>
> **ESCALATION: scope-cost**
>
> Jeden z 42 czerwonych testów, test sondy ext4 w `prod_q`, jest w zapisie zaklasyfikowany jako środowiskowy (ENV). Recenzent tego nie przyjmuje i uważam, że ma rację. Test sprawdza zachowanie „poza Linuksem" i nie ma warunku pomijającego go na Linuksie, więc na Linuksie jest czerwony zawsze. To wada testu, a nie środowiska. Na Windows przechodzi, a kod produktu jest poprawny.
>
> Żadna Twoja dotychczasowa decyzja nie obejmuje tego testu, a tolerowanie czerwonego testu jest decyzją zastrzeżoną.
>
> - **Opcja A (rekomendowana):** test dostaje klasę OUT dla przypięcia `277d417a70`, a naprawę (dodanie warunku pomijającego) robimy po CLOSED. Skutek: przypięcie zostaje, po poprawce zapisu PR 2353 idzie do czwartej recenzji.
> - **Opcja B:** naprawa testu teraz. Skutek: nowe przypięcie i powtórzenie odtworzenia L3 oraz zapisów, czyli około pół dnia więcej.
>
> Opcja A czy B?

## Answer

Polish, verbatim:

> Opcja A

English translation by the transcriber: "Option A."

## Scope

- Decided: at T4 `277d417a70050850833c078bab1818be92d36145` the red node `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux` is class OUT. It is a test defect (no Linux skip guard): red on Linux by construction, green on Windows, product behaviour correct. The test is repaired after CLOSED (DF-239); the pin stays.
- Not decided: any other red node, any other SHA, the M3 pin, any PASS claim, ENTRY, admission, CLOSED, any qualification status, any specification text.

## Application to the known-red register

Not applied: no register row is added or changed. Until CLOSED the record of this class is this decision plus the T4 addendum [`AFS_W7_05_T4_RED_SET_ADDENDUM.md`](../AFS_W7_05_T4_RED_SET_ADDENDUM.md).
