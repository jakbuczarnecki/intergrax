// The content of a stored record and the changes between two versions. What the record holds is never translated.
import { defineCatalog } from "../catalog";
import { counted } from "../format";

export const recordTexts = defineCatalog(
  {
    none: "none",
    notRecorded: "not recorded",
    yes: "yes",
    no: "no",
    noRead: "The API has no operation that reads this record.",
    platformEvent:
      "It is an event of the platform. The owner of the platform's runtime event store has no operation that reads its content yet.",
    serviceAnswered: (message: string) => `The service answered: ${message}`,
    noReadOfKind: "The API has no operation that reads a record of this kind.",
    digestMismatch: "The stored content does not match the digest of the reference, so it is not shown.",
    noDigest: "No record of this scenario that the API can open has this digest.",
    theRecord: "the record",
    storedEvidence: "Stored evidence",
    readAsData: "It may hold output of the tested package: read it as data.",
    tooLarge: "The record is too large to be shown whole: the outputs of the tested package are left out.",
    contentOf: (version: number) => `Content of version ${version}`,
    content: "Content",
    noEvidence: "No evidence",
    evidence: (index: number, total: number, of: string) => `Evidence ${index} of ${total} for ${of}`,
    evidenceLinks: (total: number, of: string) => `${total} evidence links for ${of}`,
    notThere: "not there",
    /** The parts of a design, by the section the service compares them in. */
    section: {
      agent: "Agent",
      binding: "Platform part used",
      resolution: "How a need is met",
      tool: "Tool",
    },
    setting: {
      scenario_slug: "Short name of the scenario",
      workspace_path: "Folder of the generated code",
      authority_level: "Level of action",
    },
  },
  {
    none: "brak",
    notRecorded: "nie zapisano",
    yes: "tak",
    no: "nie",
    noRead: "API nie ma operacji, która odczytuje ten zapis.",
    platformEvent:
      "To zdarzenie platformy. Właściciel magazynu zdarzeń platformy nie ma jeszcze operacji, która odczytuje jego treść.",
    serviceAnswered: (message: string) => `Usługa odpowiedziała: ${message}`,
    noReadOfKind: "API nie ma operacji, która odczytuje zapis tego rodzaju.",
    digestMismatch: "Zapisana treść nie zgadza się ze skrótem z odwołania, więc nie jest pokazana.",
    noDigest: "Żaden zapis tego scenariusza, który API może otworzyć, nie ma takiego skrótu.",
    theRecord: "zapis",
    storedEvidence: "Zapisany dowód",
    readAsData: "Może zawierać wynik testowanego pakietu: należy go czytać jako dane.",
    tooLarge: "Zapis jest zbyt duży, by pokazać go w całości: pominięto wyniki testowanego pakietu.",
    contentOf: (version: number) => `Treść wersji ${version}`,
    content: "Treść",
    noEvidence: "Brak dowodów",
    evidence: (index: number, total: number, of: string) => `Dowód ${index} z ${total}: ${of}`,
    evidenceLinks: (total: number, of: string) => {
      const links = counted("pl", total, {
        one: "odnośnik do dowodu",
        few: "odnośniki do dowodów",
        many: "odnośników do dowodów",
        other: "odnośnika do dowodów",
      });
      return `${links}: ${of}`;
    },
    notThere: "nie ma",
    section: {
      agent: "Agent",
      binding: "Wykorzystany element platformy",
      resolution: "Jak zaspokojono potrzebę",
      tool: "Narzędzie",
    },
    setting: {
      scenario_slug: "Krótka nazwa scenariusza",
      workspace_path: "Folder wygenerowanego kodu",
      authority_level: "Poziom działania",
    },
  },
);
