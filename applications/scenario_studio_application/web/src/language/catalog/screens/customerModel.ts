// The texts of the screen of the terms the scenarios of one customer share.
import { defineCatalog } from "../../catalog";

export const customerModelTexts = defineCatalog(
  {
    title: "Customer model",
    theRecords: "the customer model",
    question: "What do the customer's scenarios mean by the same term, and where do they disagree?",
    next:
      "A person who wrote none of the mappings decides which meaning holds. Until then, neither meaning of a " +
      "disputed term is used.",
    cannotDecide:
      "This screen cannot record that decision: the read of the model does not say which meaning belongs to which " +
      "digest, and the decision names a digest. Use the API, MCP or the command line.",
    emptyTitle: "No term yet",
    emptyText: "A term appears once an approved mapping of a scenario needs it.",
    version: (version: number) => `Model version ${version}`,
    onlyOpen: "Show only the terms still to decide",
    noneOpen: "No term waits for a decision.",
    open: "Waits for a decision: neither meaning is used",
    decided: "Decided by a person",
    agreed: "One meaning",
    key: "Identifies records",
    meanings: "Meanings",
    columns: { meaning: "Meaning", type: "Type of value", units: "Units" },
    none: "none",
    needs: "Scenarios that need the term",
    needColumns: { scenario: "Scenario", meaning: "Digest of the meaning it uses" },
    decidedBy: "Decided by",
    reason: "Reason",
    chosen: "Digest of the chosen meaning",
  },
  {
    title: "Model klienta",
    theRecords: "modelu klienta",
    question: "Co scenariusze klienta rozumieją przez to samo pojęcie i gdzie się różnią?",
    next:
      "Osoba, która nie pisała żadnego z mapowań, decyduje, które znaczenie obowiązuje. Do tego czasu żadne " +
      "znaczenie spornego pojęcia nie jest używane.",
    cannotDecide:
      "Ten ekran nie może zapisać tej decyzji: odczyt modelu nie mówi, które znaczenie ma który skrót, a decyzja " +
      "wskazuje skrót. Użyj API, MCP albo wiersza poleceń.",
    emptyTitle: "Nie ma jeszcze pojęć",
    emptyText: "Pojęcie pojawia się, gdy potrzebuje go zatwierdzone mapowanie scenariusza.",
    version: (version: number) => `Wersja modelu ${version}`,
    onlyOpen: "Pokaż tylko pojęcia czekające na decyzję",
    noneOpen: "Żadne pojęcie nie czeka na decyzję.",
    open: "Czeka na decyzję: żadne znaczenie nie jest używane",
    decided: "Rozstrzygnięte przez osobę",
    agreed: "Jedno znaczenie",
    key: "Identyfikuje rekordy",
    meanings: "Znaczenia",
    columns: { meaning: "Znaczenie", type: "Rodzaj wartości", units: "Jednostki" },
    none: "brak",
    needs: "Scenariusze, które potrzebują pojęcia",
    needColumns: { scenario: "Scenariusz", meaning: "Skrót używanego znaczenia" },
    decidedBy: "Rozstrzygnął(-ęła)",
    reason: "Powód",
    chosen: "Skrót wybranego znaczenia",
  },
);
