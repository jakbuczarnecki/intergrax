// The chosen language. It lives in memory only (ADR-SFX-003): a reload starts with the language of the browser.
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { Catalog, Translation } from "./catalog";
import { browserLanguage, type Language } from "./language";

interface Choice {
  language: Language;
  choose: (language: Language) => void;
}

/** Without a provider a single component is shown in English, the source language. */
const LanguageContext = createContext<Choice>({ language: "en", choose: () => undefined });

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [language, choose] = useState<Language>(() => browserLanguage(navigator.languages));
  useEffect(() => {
    document.documentElement.lang = language;
  }, [language]);
  const choice = useMemo(() => ({ language, choose }), [language]);
  return <LanguageContext.Provider value={choice}>{children}</LanguageContext.Provider>;
}

export const useLanguage = () => useContext(LanguageContext);

export function useTexts<T>(catalog: Catalog<T>): Translation<T> {
  return catalog[useLanguage().language];
}
