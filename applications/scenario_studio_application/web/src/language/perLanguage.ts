// One value for each language of the Studio, made from `LANGUAGES`, so a new language is never left out by hand.
import { LANGUAGES, type Language } from "./language";

export function perLanguage<T>(make: (language: Language) => T): Record<Language, T> {
  return Object.fromEntries(LANGUAGES.map((language) => [language, make(language)])) as Record<Language, T>;
}
