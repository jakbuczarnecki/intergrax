# DECISION - OD-AF-59 (AFS-W7-05) execution phases

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-59-EXECUTION-PHASES-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (order of execution of the delivery specification changes) |
| **Basis** | One message of the Operator in the orchestrator's chat, 2026-12-25T07:01:26.817Z, that consists of the text quoted (Polish, verbatim) under **Operator text**. |
| **Date** | 2026-12-25, Operator chat |
| **Transcribed by** | AFS-W7-05-P194 recorder, on the orchestrator's instruction. Recorded by the delegate; the Operator's words are the decision and are not widened. |

## Status

RATIFIED (the content of the Operator text only): Operator chat message 2026-12-25T07:01:26.817Z. Publication of this record is not evidence.

## Operator text

2026-12-25T07:01:26.817Z (Polish, verbatim):

```text
STOP. Decyzja Operatora zmieniająca kontrakt wykonawczy ARCH-FREEZE.
Nie uruchamiaj żadnych kolejnych testów, przebiegów CI, audytów, certyfikacji ani operacji przypinania G2, FCS i M3.
Moje polecenie nie jest sugestią dotyczącą optymalizacji dotychczasowego procesu. Jest decyzją o zmianie kolejności realizacji roadmapy.
Zaktualizuj obowiązującą Delivery Specification, wprowadzając dwie rozdzielne fazy:
FAZA 1 — IMPLEMENTATION ONLY

* Zidentyfikuj i zaimplementuj wszystkie pozostałe wymagania produktowe, architektoniczne i techniczne oraz wszystkie znane obowiązkowe defekty.
* Przygotuj wymagane testy, ale ich nie uruchamiaj.
* Zachowaj wszystkie dotychczasowe dowody.
* Rozdziel zależności implementacyjne od zależności kwalifikacyjnych.
* Kryteria kwalifikacyjne nie mogą blokować przygotowania kolejnych implementacji.
* Nie oznaczaj nieweryfikowanych zadań jako PASS. Stosuj stan IMPLEMENTED — PENDING VERIFICATION.
* Jeżeli istniejące mechanizmy publikacji wymuszają testy, przygotowuj zmiany na gałęzi roboczej. Nie obchodź zabezpieczeń.

FAZA 2 — FINAL QUALIFICATION
Dopiero po zakończeniu wszystkich znanych prac implementacyjnych rozpocznij testowanie, kwalifikację, audyty, certyfikację i formalne zamykanie roadmapy.
Zachowaj końcowe kryteria jakości i bezpieczeństwa. Zmieniam kolejność ich weryfikacji, a nie wymagany rezultat końcowy.
Nie przebudowuj globalnego silnika orkiestracji. Nie rozszerzaj zakresu roadmapy. Nie rozpoczynaj kolejnych analiz metodologicznych.
Jeżeli nie pozostały żadne rzeczywiste zadania implementacyjne, poinformuj mnie o tym wprost, zamiast tworzyć kolejne podzadania.
Przed wznowieniem prac wskaż konkretne zmienione zapisy specyfikacji, które zapewnią egzekwowanie nowego trybu.
```

## Decided

- The order of execution of the ARCH-FREEZE delivery specification changes to two phases: phase 1 implementation only, phase 2 final qualification.
- The state IMPLEMENTED — PENDING VERIFICATION.
- The order to correct the delivery specification accordingly (section 1.8b).

## Not decided

It ratifies no SHA, no pin, no verdict, no PASS, no RESIDUAL, no ENTRY and no CLOSED. It lowers no criterion: it changes the order of verification, not the required final result. It authorises no bypass of a safeguard. Decisions reserved to the Operator stay reserved.
