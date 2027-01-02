// The texts of the shared parts of the operation screens: the question of a screen and the approval of one version.
import { defineCatalog } from "../catalog";

export const partTexts = defineCatalog(
  {
    question: "This screen answers:",
    next: "Who acts next:",
    approve: {
      reason: "Reason",
      reasonMissing: "Give a reason first.",
      reasonTooLong: (limit: number) => `The reason is longer than ${limit} characters.`,
      binds: (version: number) => `The approval binds version ${version} and no other. A later version needs a new one.`,
      button: (version: number) => `Approve version ${version}`,
      confirmTitle: (version: number) => `Approve version ${version}?`,
      confirmText: "You approve exactly this content:",
      final: "The decision is recorded under your name and cannot be withdrawn here.",
      confirm: "Yes, approve it",
    },
  },
  {
    question: "Ten ekran odpowiada na pytanie:",
    next: "Następny ruch:",
    approve: {
      reason: "Uzasadnienie",
      reasonMissing: "Najpierw podaj uzasadnienie.",
      reasonTooLong: (limit: number) => `Uzasadnienie jest dłuższe niż ${limit} znaków.`,
      binds: (version: number) =>
        `Zatwierdzenie dotyczy wersji ${version} i żadnej innej. Nowsza wersja wymaga nowego zatwierdzenia.`,
      button: (version: number) => `Zatwierdź wersję ${version}`,
      confirmTitle: (version: number) => `Zatwierdzić wersję ${version}?`,
      confirmText: "Zatwierdzasz dokładnie tę treść:",
      final: "Decyzja zostaje zapisana pod Twoim nazwiskiem i nie można jej tutaj wycofać.",
      confirm: "Tak, zatwierdź",
    },
  },
);
