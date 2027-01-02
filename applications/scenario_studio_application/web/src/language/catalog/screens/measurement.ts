// The texts of the screen of the measurement plan. The words a person stated are shown as written.
import { defineCatalog } from "../../catalog";

export const measurementTexts = defineCatalog(
  {
    title: "Measurement plan",
    thePlan: "the measurement plan",
    question: "How will we know whether it worked?",
    next:
      "A person states the plan before anything is claimed. A person with the right to approve approves one exact " +
      "version. A later change is a new version with its reason.",
    unknownScenario: "This workspace has no scenario of this ID.",
    emptyTitle: "No measurement plan yet",
    emptyText: "State the measure, its starting value and who owns it before a result is claimed.",
    noClaim: "The plan states how to measure. It is not a result and promises none.",
    fields: {
      metric: "What is measured",
      unit: "Unit",
      baseline: "Starting value",
      start: "Period from",
      end: "Period to",
      source: "Where the numbers come from",
      calculation: "How the value is calculated",
      owner: "Owner (user ID)",
    },
    days: "A day is read as 00:00 UTC.",
    missing: "Fill in every field first.",
    badBaseline: "The starting value is a number, with a dot as the decimal mark.",
    badPeriod: "The period ends after it starts.",
    reason: "Reason of the change",
    reasonMissing: "Give the reason of the change first.",
    propose: { title: "State the plan", button: "Record the plan", done: "Version 1 of the plan is recorded." },
    change: {
      title: "Change the plan",
      button: "Record the change",
      done: (version: number) => `Version ${version} of the plan is recorded. It is not approved.`,
    },
    current: (version: number) => `The current plan, version ${version}`,
    history: "Versions of the plan",
    emptyTable: "No version is recorded.",
    columns: { version: "Version", when: "Recorded", who: "By", why: "Reason of the change", approval: "Approval" },
    first: "the first version",
    approvedBy: (who: string) => `Approved by ${who}`,
    notShown: "no approval shown",
    approval: {
      title: "Approval",
      done: (version: number) => `Version ${version} is approved.`,
      lost:
        "The service gives no list of approvals of plans. After the page is reloaded an approval is not shown " +
        "here.",
    },
  },
  {
    title: "Plan pomiaru",
    thePlan: "planu pomiaru",
    question: "Po czym poznamy, że to zadziałało?",
    next:
      "Człowiek określa plan, zanim cokolwiek zostanie stwierdzone. Osoba z prawem do zatwierdzania zatwierdza jedną " +
      "dokładną wersję. Późniejsza zmiana to nowa wersja z uzasadnieniem.",
    unknownScenario: "W tej przestrzeni roboczej nie ma scenariusza o tym identyfikatorze.",
    emptyTitle: "Nie ma jeszcze planu pomiaru",
    emptyText: "Określ miarę, jej wartość początkową i właściciela, zanim zostanie stwierdzony wynik.",
    noClaim: "Plan mówi, jak mierzyć. Nie jest wynikiem i żadnego nie obiecuje.",
    fields: {
      metric: "Co jest mierzone",
      unit: "Jednostka",
      baseline: "Wartość początkowa",
      start: "Okres od",
      end: "Okres do",
      source: "Skąd pochodzą liczby",
      calculation: "Jak liczona jest wartość",
      owner: "Właściciel (identyfikator użytkownika)",
    },
    days: "Dzień jest liczony od 00:00 UTC.",
    missing: "Najpierw wypełnij wszystkie pola.",
    badBaseline: "Wartość początkowa to liczba, z kropką jako znakiem dziesiętnym.",
    badPeriod: "Okres kończy się po jego początku.",
    reason: "Uzasadnienie zmiany",
    reasonMissing: "Najpierw podaj uzasadnienie zmiany.",
    propose: { title: "Określ plan", button: "Zapisz plan", done: "Wersja 1 planu jest zapisana." },
    change: {
      title: "Zmień plan",
      button: "Zapisz zmianę",
      done: (version: number) => `Wersja ${version} planu jest zapisana. Nie jest zatwierdzona.`,
    },
    current: (version: number) => `Obecny plan, wersja ${version}`,
    history: "Wersje planu",
    emptyTable: "Brak zapisanych wersji.",
    columns: {
      version: "Wersja",
      when: "Zapisano",
      who: "Przez",
      why: "Uzasadnienie zmiany",
      approval: "Zatwierdzenie",
    },
    first: "pierwsza wersja",
    approvedBy: (who: string) => `Zatwierdził(a): ${who}`,
    notShown: "nie widać zatwierdzenia",
    approval: {
      title: "Zatwierdzenie",
      done: (version: number) => `Wersja ${version} jest zatwierdzona.`,
      lost:
        "Usługa nie udostępnia listy zatwierdzeń planów. Po przeładowaniu strony zatwierdzenie nie jest tu widoczne.",
    },
  },
);
