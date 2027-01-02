// Numbers, counted words and moments, through `Intl`.
import type { Language } from "./language";

const LOCALE: Record<Language, string> = { en: "en-GB", pl: "pl-PL" };

export const formatNumber = (language: Language, value: number) => new Intl.NumberFormat(LOCALE[language]).format(value);

/** The forms of a counted word. English uses `one` and `other`; Polish also `few` (2-4) and `many` (5 and more). */
export interface Forms {
  one: string;
  few?: string;
  many?: string;
  other: string;
}

export function counted(language: Language, count: number, forms: Forms): string {
  const category = new Intl.PluralRules(LOCALE[language]).select(count);
  const form = category === "one" || category === "few" || category === "many" ? forms[category] : undefined;
  return `${formatNumber(language, count)} ${form ?? forms.other}`;
}

/** A server timestamp in UTC. English keeps the sortable form of the records. */
export function formatMoment(language: Language, timestamp: string): string {
  const moment = new Date(timestamp);
  if (language === "en" || Number.isNaN(moment.getTime())) {
    return `${timestamp.slice(0, 16).replace("T", " ")} UTC`;
  }
  const options: Intl.DateTimeFormatOptions = { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" };
  return `${new Intl.DateTimeFormat(LOCALE[language], options).format(moment)} UTC`;
}
