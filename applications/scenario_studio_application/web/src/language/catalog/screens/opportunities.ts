// The texts of the screen of the opportunities.
import { defineCatalog } from "../../catalog";
import { counted } from "../../format";

export const opportunityTexts = defineCatalog(
  {
    title: "Opportunities",
    theList: "the opportunities",
    question: "Which loss is worth removing first?",
    next:
      "A person with the right to decide accepts or declines an opportunity. The author of a finding behind it may not " +
      "decide on it.",
    valueNote:
      "The value is the loss recomputed from the data of diagnostic runs, per currency and never converted. It is not a " +
      "value estimate and not a decision to build.",
    costNote: "Cost and risk are not part of this list: they are not measured here.",
    orderedByValue: "The largest loss stands first.",
    orderNotByValue: "The losses are in several currencies, so the list is not ordered by value.",
    notListed: (count: number) =>
      `${counted("en", count, { one: "hypothesis", other: "hypotheses" })} of the runs state no loss and are not listed.`,
    emptyTitle: "No opportunity yet",
    emptyText: "Opportunities come from recorded diagnostic runs that found a loss. Run a diagnosis first.",
    caption: "Opportunities",
    emptyTable: "No opportunity is listed.",
    columns: {
      opportunity: "Opportunity",
      value: "Loss found",
      state: "State",
      findings: "Findings",
      open: "Look closer",
    },
    show: (id: string) => `Show ${id}`,
    state: {
      NEW: "Found, not assessed",
      ASSESSED: "Assessed, waiting for a decision",
      ACCEPTED: "Accepted",
      DECLINED: "Declined",
    },
    changed: "Changed since the decision: decide again",
    noAmount: "not measured",
    detail: (id: string) => `Opportunity ${id}`,
    seen: (first: string, last: string) => `First seen ${first}, last seen ${last}.`,
    findings: "Where the loss was found",
    finding: (scenario: string, run: string, finding: string) => `Scenario ${scenario}, run ${run}, finding ${finding}`,
    history: "History",
    event: {
      FOUND: "Found",
      AMOUNT_CHANGED: "Amount changed",
      DECIDED: "Decided",
    },
    by: (who: string) => `by ${who}`,
    assessed: (options: number) =>
      `Assessed in ${counted("en", options, { one: "option", other: "options" })} of a recorded assessment.`,
    notAssessed: "No assessment of this opportunity is recorded.",
    decide: {
      title: "Decide",
      legend: "Your decision",
      ACCEPTED: "Accept: open a scenario for it",
      DECLINED: "Decline: do not build",
      reason: "Reason",
      reasonMissing: "Give a reason first.",
      button: "Record the decision",
      confirmTitle: "Record this decision?",
      confirmText: (choice: string, amounts: string) => `${choice}. The loss you saw: ${amounts}.`,
      confirm: "Yes, record it",
      done: "The decision is recorded.",
      decided: "A decision is recorded. It stays with this loss until the findings change.",
    },
    scenario: {
      title: "Scenarios that answer it",
      none: "No scenario answers it yet.",
      link: (id: string) => `Open scenario ${id}`,
      waiting: "Accept the opportunity before a scenario can be opened.",
      formTitle: "Open a scenario",
      language: "Language of the scenario",
      languages: { en: "English", pl: "Polish" },
      domain: "Business domain",
      objective: "Business objective",
      classification: "Data classification",
      classes: { PUBLIC: "Public", INTERNAL: "Internal", CONFIDENTIAL: "Confidential", RESTRICTED: "Restricted" },
      button: "Open the scenario",
      missing: "Name the domain and the business objective first.",
      done: (id: string) => `The scenario ${id} is open. What was copied into it is a proposal a person still confirms.`,
    },
  },
  {
    title: "Możliwości usprawnień",
    theList: "możliwości usprawnień",
    question: "Którą stratę warto usunąć najpierw?",
    next:
      "Osoba z prawem do decyzji przyjmuje lub odrzuca możliwość. Autor uwagi diagnostycznej, z której możliwość " +
      "wynika, nie może o niej decydować.",
    valueNote:
      "Wartość to strata przeliczona z danych uruchomień diagnostycznych, osobno dla każdej waluty, bez przeliczania " +
      "na inne. Nie jest to szacunek wartości ani decyzja o budowie.",
    costNote: "Koszt i ryzyko nie należą do tej listy: nie są tutaj mierzone.",
    orderedByValue: "Największa strata stoi na początku.",
    orderNotByValue: "Straty są w różnych walutach, dlatego lista nie jest ułożona według wartości.",
    notListed: (count: number) =>
      `Hipotezy bez straty, których tu nie ma: ${counted("pl", count, { one: "hipoteza", few: "hipotezy", many: "hipotez", other: "hipotezy" })}.`,
    emptyTitle: "Nie ma jeszcze żadnej możliwości",
    emptyText:
      "Możliwości pochodzą z zapisanych uruchomień diagnostycznych, które wykryły stratę. Najpierw uruchom diagnozę.",
    caption: "Możliwości usprawnień",
    emptyTable: "Brak możliwości na liście.",
    columns: {
      opportunity: "Możliwość",
      value: "Wykryta strata",
      state: "Stan",
      findings: "Uwagi diagnostyczne",
      open: "Szczegóły",
    },
    show: (id: string) => `Pokaż ${id}`,
    state: {
      NEW: "Wykryta, nieoceniona",
      ASSESSED: "Oceniona, czeka na decyzję",
      ACCEPTED: "Przyjęta",
      DECLINED: "Odrzucona",
    },
    changed: "Zmiana po decyzji: zdecyduj ponownie",
    noAmount: "nie zmierzono",
    detail: (id: string) => `Możliwość ${id}`,
    seen: (first: string, last: string) => `Pierwszy raz: ${first}, ostatnio: ${last}.`,
    findings: "Gdzie wykryto stratę",
    finding: (scenario: string, run: string, finding: string) =>
      `Scenariusz ${scenario}, uruchomienie ${run}, uwaga ${finding}`,
    history: "Historia",
    event: {
      FOUND: "Wykryta",
      AMOUNT_CHANGED: "Zmiana kwoty",
      DECIDED: "Decyzja",
    },
    by: (who: string) => `przez: ${who}`,
    assessed: (options: number) =>
      `Opcje oceny, które obejmują tę możliwość: ${counted("pl", options, { one: "opcja", few: "opcje", many: "opcji", other: "opcji" })}.`,
    notAssessed: "Nie ma zapisanej oceny tej możliwości.",
    decide: {
      title: "Decyzja",
      legend: "Twoja decyzja",
      ACCEPTED: "Przyjmij: otwórz dla niej scenariusz",
      DECLINED: "Odrzuć: nie budować",
      reason: "Uzasadnienie",
      reasonMissing: "Najpierw podaj uzasadnienie.",
      button: "Zapisz decyzję",
      confirmTitle: "Zapisać tę decyzję?",
      confirmText: (choice: string, amounts: string) => `${choice}. Widziana strata: ${amounts}.`,
      confirm: "Tak, zapisz",
      done: "Decyzja została zapisana.",
      decided: "Decyzja jest zapisana. Obowiązuje dla tej straty, dopóki nie zmienią się uwagi.",
    },
    scenario: {
      title: "Scenariusze, które na nią odpowiadają",
      none: "Żaden scenariusz jeszcze na nią nie odpowiada.",
      link: (id: string) => `Otwórz scenariusz ${id}`,
      waiting: "Przyjmij możliwość, zanim otworzysz scenariusz.",
      formTitle: "Otwórz scenariusz",
      language: "Język scenariusza",
      languages: { en: "angielski", pl: "polski" },
      domain: "Dziedzina biznesowa",
      objective: "Cel biznesowy",
      classification: "Klasyfikacja danych",
      classes: { PUBLIC: "Publiczne", INTERNAL: "Wewnętrzne", CONFIDENTIAL: "Poufne", RESTRICTED: "Ściśle poufne" },
      button: "Otwórz scenariusz",
      missing: "Najpierw podaj dziedzinę i cel biznesowy.",
      done: (id: string) =>
        `Scenariusz ${id} jest otwarty. To, co do niego skopiowano, jest propozycją, którą człowiek musi potwierdzić.`,
    },
  },
);
