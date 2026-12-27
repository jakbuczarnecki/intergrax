# DECISION - OD-AF-82 consolidated package of fourteen Operator decisions at G2 75879377 and M3 candidate 277d417a70

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-82-CONSOLIDATED-PACKAGE-T4-277D417A-2026-12-26 |
| **Stage** | ARCH-FREEZE, bound to G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` and M3 candidate `277d417a70050850833c078bab1818be92d36145` |
| **Basis** | Decision source: Operator chat, 2026-12-26T19:36:28Z. Question and answer (Polish, verbatim) under **Question** and **Answer**. |
| **Date** | 2026-12-26, Operator chat |
| **Transcribed by** | AFS-W7-05-P304 (AFS-W7-05-P302 implementer), on the orchestrator's instruction. The implementer read the question (19:36:19 UTC) and the answer (19:36:28 UTC, marked in the log as typed by a human) in the orchestrator session log. |

## Status

RATIFIED (option A of all fourteen points, within the scope below): Operator chat decision 2026-12-26T19:36:28Z, answer verbatim as quoted under **Answer**. Publication of this record is not evidence.

## Question

The orchestrator's message before the answer (Polish, verbatim, complete):

> Paczka decyzji — wszystko, co da się rozstrzygnąć teraz. Możesz odpowiedzieć „A dla wszystkich" albo wskazać wyjątki numerem. Wszystkie odnoszą się do G2 `75879377` i kandydata M3 `277d417a70`.
>
> | # | Sprawa | Opcja A (rekomendowana) | Opcja B |
> |---|---|---|---|
> | 1 | **Drzewo produktu a pliki testowe.** Warunek „drzewo produktu w M3 równe G2", podczas gdy 13 plików w `tests/` i `testing_support/` plus 4 pliki testów z PR 2350 różnią się od G2. | „Drzewo produktu" oznacza ścieżki produktu; pliki testów i wsparcia testów nie są odchyleniem. | Odrzucasz to odczytanie → nowe G2 i powtórka kwalifikacji. |
> | 2 | **Wyłączenia X-1 dla FRZ-DOC-06 i FRZ-DEBT-02.** Rozstrzygnięte dla poprzedniego G2; brak ich w tekście specyfikacji. | Wyłączenia obowiązują dla obecnego G2; tekst specyfikacji poprawiamy po CLOSED. | Poprawka tekstu teraz → nowe przypięcie i Twoje scalenie. |
> | 3 | **FRZ-HRN-08.** Dwa niepodłączone punkty (BEFORE_LLM_INFERENCE, BEFORE_LLM_OUTPUT) i 10 pozycji nieskomponowanych, nieobjętych wcześniejszą decyzją. | Poza zamrożonym zakresem, zapis jako RESIDUAL z ograniczeniem. | Podłączenie teraz → zmiana kodu produktu, nowe G2. |
> | 4 | **FRZ-DEBT-04.** Pozycja PDC-D6-R024 pozostaje PARTIAL (wyjątek EX-D6-05). | RESIDUAL z zapisanym ograniczeniem. | Naprawa teraz → nowe G2. |
> | 5 | **Wyjątki EX-L-04 i EX-L-14** (FRZ-FRZ-08): brak zapisu rozstrzygnięcia i brak bramki. | Przyjęte jako udokumentowane wyjątki; bramka po CLOSED. | Bramka teraz → nowe przypięcie. |
> | 6 | **FRZ-PLG-02:** sformułowanie wiersza. | Pozostaje „nie dotyczy, z dowodem" (X-3). | Inne sformułowanie — podaj. |
> | 7 | **Retencja artefaktów (AF-PKG2-D03-A1):** które hosty muszą ją komponować. | Przyjmujesz zapisaną propozycję: zawężona opcja (c). | Pełny zakres → prace implementacyjne. |
> | 8 | **EDER D-0170 i D-0172.** | Zapis FIXED (rekomendacja potwierdzona niezależnie). | Pozostaje „wyjątek zaakceptowany". |
> | 9 | **EDER D-0173.** | Wyłączony z warunku zamrożenia; zamyka się wraz z dopuszczeniem. | Pozostaje warunkiem. |
> | 10 | **8 starszych wierszy środowiskowych** (KR-01, 02, 05, 21, 22, 25, 29, 30). | Klasa ENV obowiązuje dla M3. | Wymagasz ponownego dowodu dla każdego. |
> | 11 | **FRZ-DOC-01:** czy datowane wpisy ADR są dokumentacją kanoniczną. | Nie — to zapis historyczny i nie muszą odpowiadać bieżącemu kodowi. | Tak → kolejna poprawka dokumentów i nowe przypięcie. |
> | 12 | **Kontrola „L499" wymagana do ENTRY:** nie istnieje jej wykonywalna wersja. | Wykonuje ją niezależny audytor jako udokumentowaną kontrolę warunków. | Budujemy narzędzie → nowe przypięcie. |
> | 13 | **Wiersze FRZ-FRZ:** kto orzeka. | Niezależny audytor orzeka w W8-03, Ty ratyfikujesz przy dopuszczeniu. | Orzekasz każdy wiersz osobiście. |
> | 14 | **Audytor AI** dla audytu wierszy W7 i audytu W8-03 przy `277d417a70`. | Uznajesz go za niezależnego dla tego commitu. | Wskazujesz audytora-człowieka. |
>
> **Później, jednym „tak" każde** (dowody muszą najpierw istnieć): ENTRY; dopuszczenie (OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b); CLOSED.
>
> **Czego paczka nie obejmuje:** wiersze REG-05, REG-07, SEC-05, G-24 i HRN-02 wymagają dziś tylko dowodów, nie decyzji. Jeśli któryś po ponownym orzeczeniu pozostanie czerwony, wrócę z tym jednym wierszem — zgody „na zapas" recenzja nie uzna. Nie obejmuje też 14 starych propozycji RESIDUAL, których aktualność nie jest jeszcze ustalona.
>
> Stan prac: PR 2353 czeka na poprawkę dwóch tekstów po recenzji; czwarty PR dokumentacyjny innej sesji mieści się w liście dozwolonych.
>
> A dla wszystkich 14 — potwierdzasz, czy są wyjątki?

## Answer

Polish, verbatim:

> A dla wszystkich

English translation by the transcriber: "A for all."

## Decided points

English rendering of both options, from the orchestrator's decision package; the Polish text above is the source. Option A is chosen for every point.

| # | Matter | Option A (chosen) | Option B (not chosen) |
|---|---|---|---|
| 1 | Product tree vs test files: condition "product tree at M3 equals G2" while 13 files under `tests/` and `testing_support/` plus 4 test files from PR 2350 differ from G2 | "Product tree" means product paths; test and test-support files are not a deviation | Reject the reading: new G2 and repeated qualification |
| 2 | X-1 exclusions for FRZ-DOC-06 and FRZ-DEBT-02, decided for an earlier G2, absent from the specification text | The exclusions hold for the current G2; the specification text is corrected after CLOSED | Correct the text now: new pin and Operator merge |
| 3 | FRZ-HRN-08: two NOT_WIRED points (BEFORE_LLM_INFERENCE, BEFORE_LLM_OUTPUT) and 10 NOT_COMPOSED entries not covered by the earlier decision | Outside the frozen scope, recorded as RESIDUAL with a limitation | Wire now: product code change, new G2 |
| 4 | FRZ-DEBT-04: PDC-D6-R024 stays PARTIAL (exception EX-D6-05) | RESIDUAL with a recorded limitation | Repair now: new G2 |
| 5 | Exceptions EX-L-04 and EX-L-14 (FRZ-FRZ-08): no disposition record, no gate | Accepted as documented exceptions; gate after CLOSED | Gate now: new pin |
| 6 | FRZ-PLG-02 row wording | Stays "N/A WITH EVIDENCE" (X-3) | Other wording |
| 7 | Artifact retention (AF-PKG2-D03-A1): which hosts must compose it | The recorded proposal is accepted: narrowed option (c) | Full scope: implementation work |
| 8 | EDER D-0170 and D-0172 | Recorded FIXED (recommendation independently confirmed) | Stay EXCEPTION_ACCEPTED |
| 9 | EDER D-0173 | Excluded from the EDER freeze condition; closes with the admission | Stays a condition |
| 10 | Eight older environment rows (KR-01, 02, 05, 21, 22, 25, 29, 30) | Class ENV holds for M3 | Fresh proof for each |
| 11 | FRZ-DOC-01: are dated ADR entries canonical documentation | No: they are a historical record and need not match current code | Yes: another docs repair and a new pin |
| 12 | "L499" check required for ENTRY: no executable version exists | The independent auditor performs it as a documented check of the conditions | Build a tool: new pin |
| 13 | FRZ-FRZ rows: who rules | The independent auditor rules in W8-03; the Operator ratifies at admission | The Operator rules each row personally |
| 14 | AI auditor for the W7 row audit and the W8-03 audit at `277d417a70` | Recognised as independent for that commit | A human auditor is named |

## Scope

- Decided: option A of points 1 to 14, bound to G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` and M3 candidate `277d417a70050850833c078bab1818be92d36145`.
- Not covered: ENTRY; admission (OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b); CLOSED (each needs its own later answer once the evidence exists); rows REG-05, REG-07, SEC-05, G-24, HRN-02 (evidence only; a row that stays red after re-ruling is brought back individually); the 14 older RESIDUAL proposals whose relevance is not determined. No other red, row, criterion or SHA is covered.

## Application

Recorded only. Apart from the status of register row AF-PKG2-D03-A1 (point 7), no consequence is applied to any row, register, EDER file or checklist here; that follows with the W7 verdict rebinding. Deferred work after CLOSED: DF-236 (specification text for X-1), DF-237 (gate for EX-L-04 and EX-L-14), DF-238 (executable L499 check).
