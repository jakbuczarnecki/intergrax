// The texts of the approval package: what an approver reads before deciding.
import { defineCatalog } from "../../catalog";
import { counted, formatNumber } from "../../format";

const FIXED_PL = { one: "stała reguła", few: "stałe reguły", many: "stałych reguł", other: "stałej reguły" };
const DECISIONS_PL = { one: "decyzja", few: "decyzje", many: "decyzji", other: "decyzji" };

export const approvalPackageTexts = defineCatalog(
  {
    newer: "A newer version of the design exists. This version cannot be decided any more.",
    approvedBy: (person: string, when: string, reason: string) => `Approved by ${person}, ${when}. Reason: ${reason}`,
    noneRecorded: "none recorded",
    unverified: (person: string) =>
      `An approval by ${person} is recorded, but the decision records do not confirm it. It does not count as an ` +
      "approval.",
    rejectedBy: (person: string, when: string, reason: string) =>
      `Rejected by ${person}, ${when}. A rejection is final for this version. Reason: ${reason}`,
    readFirst: "Read this first",
    requestedLevel: (level: string) => `Requested: ${level}, for this version only.`,
    sandboxTerms:
      "Sandbox only: an approval does not allow any production use. Expiry date of an approval: not recorded. " +
      "Withdrawal of an approval: the service has none. Risk owner: not recorded. Limit of the total cost: not recorded.",
    whoMayDecide: "Who may decide",
    whoRule:
      "A person with approval rights in this workspace may decide. A person who wrote a version of this design or of " +
      "its summary may not decide it; a person who only answered interview questions may. The service checks both and " +
      "does not name the people who have the right.",
    contributors: (author: string, people: string) =>
      `Written by ${author}. Cannot decide, because they contributed: ${people}.`,
    designRecord: "Design",
    agentsAndTools: "Agents and tools",
    agents: "Agents",
    noAgent: "The design has no agent.",
    stage: "stage:",
    tools: "Tools the design may use",
    noTool: "The design may use no tool.",
    platform: "Platform parts used",
    noPlatform: "The design uses no platform part.",
    settings: ", settings",
    settingsNotRecorded: ", which settings is not recorded",
    unconfirmedHeading: "Not confirmed by anybody",
    noInterview: "The interview record is not stored, so the service cannot say which interview statements are unconfirmed.",
    allRecorded:
      "For each rule, decision, success check, connection and participant an answer or an edit by a person is " +
      "recorded. The record does not say whether anybody checked them together.",
    sourceNotRecorded: "source not recorded",
    asAWhole: (part: string, source: string) => `${part}, as a whole (${source})`,
    assumption: (text: string) => `Assumption: ${text}`,
    question: (question: string, kind: string, answer: string) =>
      `Question: ${question} - answer not confirmed (${kind}): ${answer}`,
    testsHeading: "Tests",
    noPlan: "No test plan is recorded for this version, so no success check is shown as tested.",
    planned: (count: number) => `Planned test cases: ${count}`,
    testCase: (kind: string, description: string, expected: string, handling: string) =>
      `${kind}: ${description} - expected: ${expected}; a person: ${handling}`,
    uncoveredHeading: "What no test covers",
    allCovered: "Every success check is named by at least one test case.",
    noCase: (statement: string) => `No test case: ${statement}`,
    lastResult: "Last test result",
    noResult: "No test result is recorded for this version.",
    run: "Run",
    noneFailed: "No success check of this run failed or stayed open.",
    connections: "Connections",
    noConnection: "The design needs no connection.",
    theScenario: (does: string) => `: the scenario ${does}.`,
    noConnectionSettings: "No connection settings are recorded for this version.",
    network: "Network:",
    noAccess: "no access",
    secrets: "Secrets by reference only:",
    settingsLabel: "Settings:",
    none: "none",
    needsQualification: " Needs a production qualification before any live use.",
    changes: "Changes since the last approval",
    noEarlier: "No earlier version of this design was approved.",
    noChange: (version: number) => `No change since approved version ${version}.`,
    comparedWith: (version: number) => `Compared with approved version ${version}:`,
    before: "Before",
    after: "After",
    carriedAndChecked: (binding: string, test: string) => `Carried out by: ${binding}. Checked by: ${test}.`,
    notRecorded: "not recorded",
    doesRegion: "What this version does",
    doesHeading: "What this version is meant to do",
    noPerson: "No person is asked: everything recorded about it",
    noFixed: "No fixed rule and no decision without a person is recorded.",
    settledBy: (rules: number, decisions: number) =>
      `${rules} fixed rule(s) and ${decisions} decision(s). A case is settled without a person only by these lines. ` +
      "The record does not say which of them belong to one outcome.",
    noPersonList: "No person is asked",
    notFixed: "Rules that are not fixed",
    noneSentence: "None.",
    personDecides: "A person decides",
    noPersonDecision: "No decision is left to a person.",
    whoAndWhat: "Who and what is involved",
    dataClass: (value: string) => `(data class: ${value})`,
    classification: {
      PUBLIC: "public",
      INTERNAL: "internal",
      CONFIDENTIAL: "confidential",
      RESTRICTED: "restricted",
    },
    noTarget: "no target is set",
    latencyTarget: (milliseconds: number) => `${milliseconds} ms for 95 of 100 cases`,
    volumeTarget: (cases: number) => String(cases),
    timeToAnswer: (latency: string, volume: string) => `Time to answer: ${latency}. Cases per day: ${volume}`,
    worksWhen: "The scenario counts as working when all of these are met.",
    noSuccessCheck: "No success check is recorded.",
    measuredBy: ", measured by:",
  },
  {
    newer: "Istnieje nowsza wersja projektu. O tej wersji nie można już decydować.",
    approvedBy: (person: string, when: string, reason: string) =>
      `Zatwierdzenie: ${person}, ${when}. Uzasadnienie: ${reason}`,
    noneRecorded: "niezapisane",
    unverified: (person: string) =>
      `Zapisane jest zatwierdzenie (${person}), ale zapisy decyzji go nie potwierdzają. Nie liczy się jako ` +
      "zatwierdzenie.",
    rejectedBy: (person: string, when: string, reason: string) =>
      `Odrzucenie: ${person}, ${when}. Odrzucenie tej wersji jest ostateczne. Uzasadnienie: ${reason}`,
    readFirst: "Przeczytaj najpierw",
    requestedLevel: (level: string) => `Wnioskowany poziom: ${level}, tylko dla tej wersji.`,
    sandboxTerms:
      "Tylko sandbox: zatwierdzenie nie pozwala na żadne użycie produkcyjne. Data wygaśnięcia zatwierdzenia: " +
      "niezapisana. Wycofanie zatwierdzenia: usługa go nie przewiduje. Właściciel ryzyka: niezapisany. Limit łącznych " +
      "kosztów: niezapisany.",
    whoMayDecide: "Kto może zdecydować",
    whoRule:
      "Decydować może osoba z uprawnieniami do zatwierdzania w tej przestrzeni roboczej. Autor którejś wersji tego " +
      "projektu lub jego podsumowania nie może o nim decydować; może to osoba, która tylko odpowiadała na pytania " +
      "w wywiadzie. Usługa sprawdza jedno i drugie i nie podaje, kto ma to prawo.",
    contributors: (author: string, people: string) =>
      `Autor: ${author}. Nie mogą decydować, bo mieli w tym udział: ${people}.`,
    designRecord: "Projekt",
    agentsAndTools: "Agenci i narzędzia",
    agents: "Agenci",
    noAgent: "Projekt nie ma żadnego agenta.",
    stage: "etap:",
    tools: "Narzędzia, z których może korzystać projekt",
    noTool: "Projekt nie może korzystać z żadnego narzędzia.",
    platform: "Użyte elementy platformy",
    noPlatform: "Projekt nie używa żadnego elementu platformy.",
    settings: ", ustawienia",
    settingsNotRecorded: ", nie zapisano, które ustawienia",
    unconfirmedHeading: "Niepotwierdzone przez nikogo",
    noInterview:
      "Zapis wywiadu nie jest przechowywany, więc usługa nie może wskazać niepotwierdzonych stwierdzeń z wywiadu.",
    allRecorded:
      "Dla każdej reguły, decyzji, kryterium sukcesu, połączenia i uczestnika zapisana jest odpowiedź lub poprawka " +
      "wprowadzona przez człowieka. Zapis nie mówi, czy ktoś sprawdził je łącznie.",
    sourceNotRecorded: "źródło niezapisane",
    asAWhole: (part: string, source: string) => `${part}, w całości (${source})`,
    assumption: (text: string) => `Założenie: ${text}`,
    question: (question: string, kind: string, answer: string) =>
      `Pytanie: ${question} – odpowiedź niepotwierdzona (${kind}): ${answer}`,
    testsHeading: "Testy",
    noPlan: "Dla tej wersji nie ma planu testów, więc żadne kryterium sukcesu nie jest pokazane jako przetestowane.",
    planned: (count: number) => `Zaplanowane przypadki testowe: ${count}`,
    testCase: (kind: string, description: string, expected: string, handling: string) =>
      `${kind}: ${description} – oczekiwany wynik: ${expected}; udział osoby: ${handling}`,
    uncoveredHeading: "Czego nie obejmuje żaden test",
    allCovered: "Każde kryterium sukcesu ma co najmniej jeden przypadek testowy.",
    noCase: (statement: string) => `Brak przypadku testowego: ${statement}`,
    lastResult: "Ostatni wynik testów",
    noResult: "Dla tej wersji nie ma zapisanego wyniku testów.",
    run: "Uruchomienie",
    noneFailed: "Żadne kryterium sukcesu w tym uruchomieniu nie zawiodło ani nie pozostało otwarte.",
    connections: "Połączenia",
    noConnection: "Projekt nie wymaga połączeń.",
    theScenario: (does: string) => `: scenariusz ${does}.`,
    noConnectionSettings: "Dla tej wersji nie ma zapisanych ustawień połączeń.",
    network: "Sieć:",
    noAccess: "brak dostępu",
    secrets: "Sekrety tylko przez odwołanie:",
    settingsLabel: "Ustawienia:",
    none: "brak",
    needsQualification: " Przed użyciem produkcyjnym wymaga kwalifikacji produkcyjnej.",
    changes: "Zmiany od ostatniego zatwierdzenia",
    noEarlier: "Żadna wcześniejsza wersja tego projektu nie była zatwierdzona.",
    noChange: (version: number) => `Bez zmian od zatwierdzonej wersji ${version}.`,
    comparedWith: (version: number) => `Porównanie z zatwierdzoną wersją ${version}:`,
    before: "Przed",
    after: "Po",
    carriedAndChecked: (binding: string, test: string) => `Co to realizuje: ${binding}. Co to sprawdza: ${test}.`,
    notRecorded: "niezapisane",
    doesRegion: "Co robi ta wersja",
    doesHeading: "Co ma robić ta wersja",
    noPerson: "Bez pytania człowieka: wszystko, co o tym zapisano",
    noFixed: "Nie ma zapisanej stałej reguły ani decyzji bez udziału człowieka.",
    settledBy: (rules: number, decisions: number) =>
      `${counted("pl", rules, FIXED_PL)} i ${counted("pl", decisions, DECISIONS_PL)}. ` +
      "Bez udziału człowieka sprawę rozstrzygają tylko te pozycje. Zapis nie mówi, które z nich dotyczą jednego wyniku.",
    noPersonList: "Bez pytania człowieka",
    notFixed: "Reguły, które nie są stałe",
    noneSentence: "Brak.",
    personDecides: "Decyduje człowiek",
    noPersonDecision: "Żadnej decyzji nie pozostawiono człowiekowi.",
    whoAndWhat: "Kto i co bierze udział",
    dataClass: (value: string) => `(klasa danych: ${value})`,
    classification: {
      PUBLIC: "publiczne",
      INTERNAL: "wewnętrzne",
      CONFIDENTIAL: "poufne",
      RESTRICTED: "ściśle chronione",
    },
    noTarget: "nie ustalono celu",
    latencyTarget: (milliseconds: number) => `${formatNumber("pl", milliseconds)} ms dla 95 na 100 spraw`,
    volumeTarget: (cases: number) => formatNumber("pl", cases),
    timeToAnswer: (latency: string, volume: string) => `Czas odpowiedzi: ${latency}. Sprawy dziennie: ${volume}`,
    worksWhen: "Scenariusz uznaje się za działający, gdy wszystkie są spełnione.",
    noSuccessCheck: "Nie ma zapisanego kryterium sukcesu.",
    measuredBy: ", sposób pomiaru:",
  },
);
