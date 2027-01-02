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

const SPANS = [
  ["day", 86_400],
  ["hour", 3_600],
  ["minute", 60],
] as const;

/** A length of time in the largest unit that holds it whole. */
export function formatDuration(language: Language, seconds: number): string {
  const [unit, size] = SPANS.find(([, length]) => seconds > 0 && seconds % length === 0) ?? ["second", 1];
  return new Intl.NumberFormat(LOCALE[language], { style: "unit", unit, unitDisplay: "long" }).format(seconds / size);
}

/** An amount that the service states in the smallest unit of its currency. */
export function formatMinorUnits(language: Language, amount: number, currency: string): string {
  const format = new Intl.NumberFormat(LOCALE[language], { style: "currency", currency, currencyDisplay: "code" });
  return format.format(amount / 10 ** (format.resolvedOptions().maximumFractionDigits ?? 2));
}
