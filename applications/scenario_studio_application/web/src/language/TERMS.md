# Polish terms of the Studio

One term for one thing. Write for business users: short sentences, no calques, no "Ty" forms in statements
(buttons and direct instructions use the plain imperative). Codes, identifiers and text written by a person stay.

| English | Polish |
|---------|--------|
| scenario | scenariusz |
| step (of the lifecycle) | etap |
| workspace | przestrzeń robocza |
| tenant | organizacja |
| principal | użytkownik |
| authority | uprawnienia |
| approve / approval | zatwierdzić / zatwierdzenie |
| run (noun) | uruchomienie |
| record | zapis |
| digest | skrót |
| checksum | suma kontrolna |
| evidence | dowody |
| validation issue | uwaga |
| package | pakiet |
| sandbox | sandbox |
| dossier | dossier |
| catalog / entry | katalog / wpis |
| sign in / sign out | zaloguj / wyloguj |
| token | token |
| service | usługa |
| grant | upoważnienie |
| success check | kryterium sukcesu |
| design | projekt |
| summary | podsumowanie |
| interview | wywiad |
| build / build request | budowa / zlecenie budowy |
| candidate / best candidate | kandydat / najlepszy kandydat |
| mission | misja |
| test case | przypadek testowy |
| round | runda |
| provider | dostawca |
| host | serwer |
| language model | model językowy |
| assumption | założenie |
| secret reference / key reference | odwołanie do sekretu / odwołanie do klucza |
| connection | połączenie |
| adapter | adapter |
| file batch | partia plików |
| quarantine | kwarantanna |
| purpose (of a model) | zastosowanie |
| fallback model | model zastępczy |
| build job | zadanie budowy |
| evaluation / evaluation record | ocena / zapis oceny |
| iteration | iteracja |
| attempt | próba |
| acceptance cases / refusal case | przypadki akceptacyjne / przypadek odmowy |
| blocker | blokada |
| approval inbox | skrzynka zatwierdzeń |
| draft | szkic |
| session | sesja |
| platform part | element platformy |
| capability report | raport o możliwościach |
| best candidate | najlepszy kandydat |
| measure | miara |
| blueprint / design | schemat projektu / projekt |
| maturity | dojrzałość |
| admission | dopuszczenie |
| qualification | kwalifikacja |
| certify | certyfikować |
| verdict | werdykt |
| value report | raport o wartości |
| comparison | porównanie |
| customer map | mapa klienta |
| link (between scenarios) | powiązanie |
| measured effect | zmierzony efekt |
| repeated diagnosis | ponowna diagnoza |
| need without a scenario | potrzeba bez scenariusza |
| next step (next scenario) | następny krok |
| opportunity | możliwość (usprawnienia) |
| finding (of a diagnosis) | uwaga diagnostyczna |
| diagnostic run | uruchomienie diagnostyczne |
| loss | strata |
| decision (of a person) | decyzja |
| proposal (of the factory to a customer) | propozycja |
| measurement plan | plan pomiaru |
| starting value (baseline) | wartość początkowa |
| deployment | wdrożenie |
| schedule (of a diagnosis) | harmonogram |
| suspend / stop | zawiesić / zatrzymać |
| indicator, limit | wskaźnik, granica |
| replay on past data (back-test) | odtworzenie na danych z przeszłości |
| register (of scenarios) | rejestr |
| result handed between scenarios | wynik |
| receipt | pokwitowanie |
| customer model, term, meaning | model klienta, pojęcie, znaczenie |

Steps: Opis, Rozpoznanie, Zrozumienie, Projekt, Konfiguracja, Zatwierdzenie, Budowa, Testy, Uruchomienie,
Prezentacja, Ulepszanie.

Step status: Nierozpoczęty, W toku, Gotowy, Zablokowany, Unieważniony.

## How to add a language

The interface language is a matter of the catalog only; screens do not change.

1. Add the code to `LANGUAGES` in `language.ts`.
2. Run `npm run typecheck`; each error is a place that has to be filled: the locale in `format.ts`, the name of the
   language in `catalog/languages.ts`, the parameters of `defineCatalog` in `catalog.ts` and then every catalog.
3. Write the words, and the terms of the new language beside the table above. Counted words need the plural forms of
   the language (`Forms` in `format.ts`).
4. Run the tests of `language/`: `languages.test.tsx` checks that every catalog, table and the chooser cover exactly
   `LANGUAGES`, and that no key is missing.

Tables made per language use `perLanguage` from `perLanguage.ts`, never a hand-written pair. The language of a
scenario's records is a different thing: its choices are `languages` in `catalog/screens/opportunities.ts`.
