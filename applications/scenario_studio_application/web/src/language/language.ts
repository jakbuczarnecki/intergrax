/** The languages of the Studio. English is the source of every catalog. */
export const LANGUAGES = ["en", "pl"] as const;

export type Language = (typeof LANGUAGES)[number];

/** The language every catalog is written from, and the one the service writes its sentences in. */
export const SOURCE_LANGUAGE: Language = "en";

export const isLanguage = (value: string): value is Language => LANGUAGES.some((language) => language === value);

/** The start value: the first language of the browser that the Studio has. */
export function browserLanguage(preferred: readonly string[]): Language {
  const codes = preferred.map((tag) => tag.toLowerCase().split("-")[0] ?? "");
  return codes.find(isLanguage) ?? SOURCE_LANGUAGE;
}
