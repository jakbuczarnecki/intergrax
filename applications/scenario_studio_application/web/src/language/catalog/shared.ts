// Parts that more than one screen shows.
import { defineCatalog } from "../catalog";

export const sharedTexts = defineCatalog(
  {
    oldExpired: (label: string) =>
      `What you see of ${label} was read before your token expired and is not current. Sign in again to read it again.`,
    oldFailed: (label: string) => `What you see of ${label} was read earlier and is not current. Reading it again failed.`,
    oldReading: (label: string) =>
      `What you see of ${label} was read earlier and is not current. It is being read again.`,
    tryAgain: "Try again",
    working: "Working…",
    technicalDetails: "Technical details",
    notAvailable: (what: string, why: string) => `${what}: not available. ${why}`,
    version: "version",
    digest: "Digest",
    needsWorkspace: "The service needs a workspace ID. Sign out and sign in again with the workspace ID.",
    sandboxOnly: "Sandbox only",
    records: "Scenario records",
    timeline: "Timeline",
    dossier: "Qualification and dossier",
    proposal: "Proposal",
    measurement: "Measurement plan",
    mission: "Mission",
    status: {
      not_started: "Not started",
      in_progress: "In progress",
      done: "Done",
      blocked: "Blocked",
      invalidated: "Invalidated",
    },
    idOf: (id: string) => `(ID ${id})`,
    noTitleYet: "(no title yet)",
    state: (state: string) => `State: ${state}`,
    stateNotLoaded: "not loaded",
    adviceSignIn: "Sign in again at the top of this page, then repeat what you did. What you typed stays.",
    adviceForbidden: "Your account may not do this. Ask a person who has the authority.",
    adviceConflict: "The record changed elsewhere. Reload it before you change it.",
    adviceUnavailable: "A needed service is not available. Try again later.",
    adviceNoEstimate: "An estimate needs a run whose business result is Passed and all five numbers with their source.",
    adviceCorrect: "Correct the input and try again.",
    toSignIn: "Go to the sign-in",
    details: "Details",
    code: "Code",
    field: "field",
    serviceWrote: "The service wrote:",
    /** What these screens themselves say when a request cannot be made or read, by the code of the error. */
    client: {
      "client.unexpected_response": "The server gave an answer this client cannot read.",
      "client.not_signed_in": "Sign in before using this function.",
      "client.network": "The server could not be reached.",
      "client.failure": "The screen could not do that.",
    },
    noVersion: "The artifact has no version.",
    changedSinceLoad: (kind: string) =>
      `The ${kind} changed after this page was loaded. This attempt saved nothing. The newest version is shown now: check it, then try again.`,
  },
  {
    oldExpired: (label: string) =>
      `Widoczne dane (${label}) odczytano przed wygaśnięciem tokenu i nie są aktualne. ` +
      "Zaloguj się ponownie, aby odczytać je jeszcze raz.",
    oldFailed: (label: string) =>
      `Widoczne dane (${label}) odczytano wcześniej i nie są aktualne. Ponowny odczyt się nie udał.`,
    oldReading: (label: string) =>
      `Widoczne dane (${label}) odczytano wcześniej i nie są aktualne. Trwa ponowny odczyt.`,
    tryAgain: "Spróbuj ponownie",
    working: "Trwa…",
    technicalDetails: "Szczegóły techniczne",
    notAvailable: (what: string, why: string) => `${what}: brak. ${why}`,
    version: "wersja",
    digest: "Skrót",
    needsWorkspace:
      "Usługa wymaga identyfikatora przestrzeni roboczej. Wyloguj się i zaloguj ponownie, podając ten identyfikator.",
    sandboxOnly: "Tylko sandbox",
    records: "Zapisy scenariusza",
    timeline: "Oś czasu",
    dossier: "Kwalifikacja i dossier",
    proposal: "Propozycja",
    measurement: "Plan pomiaru",
    mission: "Misja",
    status: {
      not_started: "Nierozpoczęty",
      in_progress: "W toku",
      done: "Gotowy",
      blocked: "Zablokowany",
      invalidated: "Unieważniony",
    },
    idOf: (id: string) => `(ID ${id})`,
    noTitleYet: "(jeszcze bez tytułu)",
    state: (state: string) => `Stan: ${state}`,
    stateNotLoaded: "nie wczytano",
    adviceSignIn: "Zaloguj się ponownie u góry strony i powtórz czynność. Wpisane dane zostają.",
    adviceForbidden: "To konto nie ma takich uprawnień. Zwróć się do osoby, która je ma.",
    adviceConflict: "Zapis zmienił się w innym miejscu. Przed zmianą wczytaj go ponownie.",
    adviceUnavailable: "Potrzebna usługa jest niedostępna. Spróbuj później.",
    adviceNoEstimate:
      "Do oszacowania potrzebne jest uruchomienie z zaliczonym wynikiem biznesowym i wszystkie pięć liczb ze źródłami.",
    adviceCorrect: "Popraw dane i spróbuj ponownie.",
    toSignIn: "Przejdź do logowania",
    details: "Szczegóły",
    code: "Kod",
    field: "pole",
    serviceWrote: "Komunikat usługi:",
    client: {
      "client.unexpected_response": "Serwer zwrócił odpowiedź, której ta aplikacja nie potrafi odczytać.",
      "client.not_signed_in": "Przed użyciem tej funkcji zaloguj się.",
      "client.network": "Brak połączenia z serwerem.",
      "client.failure": "Ekran nie mógł tego wykonać.",
    },
    noVersion: "Dokument nie ma żadnej wersji.",
    changedSinceLoad: (kind: string) =>
      `Od wczytania strony zmienił się dokument: ${kind}. Ta próba niczego nie zapisała. Widać teraz najnowszą wersję: sprawdź ją i spróbuj ponownie.`,
  },
);
