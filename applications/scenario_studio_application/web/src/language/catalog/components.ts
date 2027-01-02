// Texts built into the base components.
import { defineCatalog } from "../catalog";

export const componentTexts = defineCatalog(
  {
    generatedNotCertified:
      "Generated code is not a certified scenario. Scenario Factory ends at a sandbox certification or an admission " +
      "dossier.",
    neverL3: "Scenario Factory never grants L3.",
    close: "Close",
    digest: (value: string) => `Digest ${value}`,
    error: (message: string) => `Error: ${message}`,
    why: "Why is this asked?",
    loading: (label: string) => `Loading ${label}…`,
  },
  {
    generatedNotCertified:
      "Wygenerowany kod nie jest certyfikowanym scenariuszem. Praca Scenario Factory kończy się certyfikacją w " +
      "sandboxie albo dossier dopuszczenia.",
    neverL3: "Scenario Factory nigdy nie przyznaje poziomu L3.",
    close: "Zamknij",
    digest: (value: string) => `Skrót ${value}`,
    error: (message: string) => `Błąd: ${message}`,
    why: "Po co ta informacja?",
    loading: (label: string) => `Wczytywanie: ${label}…`,
  },
);
