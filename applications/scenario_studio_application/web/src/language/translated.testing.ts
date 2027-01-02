// Lets one walk through the screens run in every language: a test names a control in English, the catalog
// gives what the chosen language calls it. A screen that is not translated yet still answers to the English name.
import { LANGUAGES, SOURCE_LANGUAGE, type Language } from "./language";

const modules = import.meta.glob<Record<string, unknown>>("./catalog/**/*.ts", { eager: true });

const translations = new Map<string, Set<string>>();

/** A name built around one value, such as "Kind of part: <need>": the two texts around the value. */
const HOLE = "\u0000";
const templates: { en: string[]; other: string[] }[] = [];

function template(en: unknown, other: unknown): void {
  if (typeof en !== "string" || typeof other !== "string") {
    return;
  }
  const [from, to] = [en.split(HOLE), other.split(HOLE)];
  if (from.length === 2 && to.length === 2 && from.join("") !== "") {
    templates.push({ en: from, other: to });
  }
}

function pair(en: unknown, other: unknown): void {
  if (typeof en === "string" && typeof other === "string") {
    const known = translations.get(en) ?? new Set<string>();
    translations.set(en, known.add(other));
  } else if (typeof en === "function" && typeof other === "function" && en.length === 1) {
    template(en(HOLE), other(HOLE));
  } else if (typeof en === "object" && en !== null && typeof other === "object" && other !== null) {
    for (const [key, value] of Object.entries(en)) {
      pair(value, (other as Record<string, unknown>)[key]);
    }
  }
}

for (const exported of Object.values(modules).flatMap((module) => Object.values(module))) {
  const catalog = exported as Partial<Record<Language, unknown>> | null;
  const source = catalog?.[SOURCE_LANGUAGE];
  if (typeof source === "object") {
    for (const language of LANGUAGES.filter((other) => other !== SOURCE_LANGUAGE)) {
      pair(source, catalog?.[language]);
    }
  }
}

const literal = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Matches exactly the English text or a translation of it; `tail` is a pattern allowed after it. */
export function named(english: string, tail = ""): RegExp {
  const built = templates.flatMap(({ en: [head = "", end = ""], other }) =>
    english.length > head.length + end.length && english.startsWith(head) && english.endsWith(end)
      ? [other.join(english.slice(head.length, english.length - end.length))]
      : [],
  );
  const texts = [english, ...(translations.get(english) ?? []), ...built];
  return new RegExp(`^(?:${texts.map(literal).join("|")})${tail}$`);
}
