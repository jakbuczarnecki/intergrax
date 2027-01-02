/** The languages of the Studio. English is the source of every catalog. */
export const LANGUAGES = ["en", "pl"] as const;

export type Language = (typeof LANGUAGES)[number];

/** A language is offered by its own name, which is the same in every language. */
export const LANGUAGE_NAMES: Record<Language, string> = { en: "English", pl: "Polski" };

export const isLanguage = (value: string): value is Language => LANGUAGES.some((language) => language === value);

/** The start value: the first language of the browser that the Studio has. */
export function browserLanguage(preferred: readonly string[]): Language {
  const codes = preferred.map((tag) => tag.toLowerCase().split("-")[0] ?? "");
  return codes.find(isLanguage) ?? "en";
}
