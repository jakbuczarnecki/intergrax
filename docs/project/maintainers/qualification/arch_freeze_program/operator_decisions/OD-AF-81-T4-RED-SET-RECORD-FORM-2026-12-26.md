# DECISION - OD-AF-81 record form of the three impact-map reds at T4; register corrected after CLOSED

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-81-T4-RED-SET-RECORD-FORM-2026-12-26 |
| **Stage** | ARCH-FREEZE AFS-W6-11 (M3 candidate T4 `277d417a70050850833c078bab1818be92d36145`) |
| **Basis** | Decision source: Operator chat, 2026-12-26T19:18:30Z. Question and answer (Polish, verbatim) under **Question** and **Answer**. |
| **Date** | 2026-12-26, Operator chat |
| **Transcribed by** | AFS-W7-05-P302 implementer, on the orchestrator's instruction. The implementer read the question (18:27:33 UTC) and the answer (19:18:30 UTC, marked in the log as typed by a human) in the orchestrator session log. |

## Status

RATIFIED (record form for the three named nodes at T4 only): Operator chat decision 2026-12-26T19:18:30Z, answer verbatim as quoted under **Answer**. Publication of this record is not evidence.

## Question

The orchestrator's message before the answer (Polish, verbatim, complete):

> ESCALATION: scope-cost — delegat przypięcia M3 orzekł, że potrzebna jest Twoja decyzja w jednej sprawie.
>
> **Problem.** Twoja opcja A mówiła o wpisie OUT w rejestrze znanych czerwieni. Tego wpisu nie da się zrobić przed CLOSED bez kolejnego przesunięcia przypięcia: zawartość rejestru pilnuje test spoza listy ścieżek dozwolonych po przypięciu. Dziś wiersz KR-31 w rejestrze podaje 3 testy mapy wpływu jako `FIXED`, choć są czerwone.
>
> **Opcja A (rekomendowana).** Dla obecnego commitu `277d417a70` zapisem klasy OUT tych 3 testów są decyzja OD-AF-79 i dodatek w PR 2353. Wiersz KR-31 zostaje do CLOSED jako nieaktualny; rejestr i test poprawiamy po CLOSED i nie blokuje to N1–N13. Koszt: brak nowego przypięcia, idziemy dalej od razu.
>
> **Opcja B.** Poprawiamy rejestr teraz. Koszt: nowe przypięcie na kolejnym commicie, ponowne odtworzenie L3, nowe uznanie audytora AI i Twoje własne scalenie (ścieżka poziomu Operatora).
>
> Pozostałe pozycje nie wymagają decyzji: 19 testów `pdc_x/d3` przechodzi z doinstalowanymi pakietami (285 zaliczonych), test sondy ext4 przechodzi na Windows, reszta jest zielona.
>
> PR 2353 trzymam niescalony do Twojej odpowiedzi, bo przy opcji B jego zapisy trzeba by przepiąć jeszcze raz.
>
> Opcja A — zgadzasz się?

## Answer

Polish, verbatim:

> Opcja A, rejestr poprawiamy po CLOSED, kontynuuj autonomicznie do końca

English translation by the transcriber: "Option A, we correct the register after CLOSED, continue autonomously to the end."

## Scope

- Decided: for T4 `277d417a70050850833c078bab1818be92d36145` the record of class OUT for the three impact-map nodes named in [OD-AF-79](OD-AF-79-PDC-X-IMPACT-MAP-OUT-2026-12-26.md) is OD-AF-79 plus the T4 addendum [`AFS_W7_05_T4_RED_SET_ADDENDUM.md`](../AFS_W7_05_T4_RED_SET_ADDENDUM.md). Row KR-31 stays `FIXED` (stale) until CLOSED. The register and its gate test are corrected after CLOSED (DF-235). This does not block N1-N13. No new pin candidate.
- Limits: only the record form for these three nodes at T4. No other red is tolerated. No criterion changes. KR-31 is not current green evidence, and no pin record may cite it as such.
- Not decided: any other red node, any other SHA, the M3 pin, any PASS claim, ENTRY, CLOSED, any qualification status, any specification text.
