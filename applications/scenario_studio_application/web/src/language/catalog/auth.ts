// Sign-in.
import { defineCatalog } from "../catalog";

export const authTexts = defineCatalog(
  {
    signIn: "Sign in",
    kept:
      "The token is kept in memory only and is checked by the server on the first call. Reloading the page signs you " +
      "out.",
    token: "Access token",
    workspaceId: "Workspace ID",
    sentWithEveryCall: "Sent with every call.",
    enterToken: "Enter an access token.",
    again: "Sign in again",
    refusedByServer:
      "The server no longer accepts your token. What you typed on this page is kept, and nothing was sent again.",
    newToken: (workspace: string) =>
      `Give a new token of the same person for ${workspace ? `workspace ${workspace}` : "the same workspace"}, then ` +
      "repeat what you did. If you are somebody else, sign out first: what was typed here is not yours.",
    otherPerson:
      "This token does not name the person who was signed in, so it was not used. Sign out to start as somebody else.",
    continue: "Continue",
  },
  {
    signIn: "Zaloguj",
    kept:
      "Token jest przechowywany tylko w pamięci, a serwer sprawdza go przy pierwszym wywołaniu. Odświeżenie strony " +
      "wylogowuje.",
    token: "Token dostępu",
    workspaceId: "Identyfikator przestrzeni roboczej",
    sentWithEveryCall: "Wysyłany z każdym wywołaniem.",
    enterToken: "Wpisz token dostępu.",
    again: "Zaloguj ponownie",
    refusedByServer:
      "Serwer nie przyjmuje już tego tokenu. Dane wpisane na tej stronie zostały i nic nie wysłano ponownie.",
    newToken: (workspace: string) =>
      "Podaj nowy token tej samej osoby dla " +
      `${workspace ? `przestrzeni roboczej ${workspace}` : "tej samej przestrzeni roboczej"} i powtórz czynność. ` +
      "Inna osoba musi się najpierw wylogować: wpisane tu dane nie należą do niej.",
    otherPerson:
      "Ten token nie wskazuje zalogowanej osoby, więc nie został użyty. Aby zacząć jako ktoś inny, wyloguj się.",
    continue: "Dalej",
  },
);
