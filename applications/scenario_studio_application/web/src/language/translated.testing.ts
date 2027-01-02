// Lets one walk through the screens run in every language: a test names a control in English, the catalog
// gives what the chosen language calls it. A screen that is not translated yet still answers to the English name.
const modules = import.meta.glob<Record<string, unknown>>("./catalog/**/*.ts", { eager: true });

const translations = new Map<string, Set<string>>();

function pair(en: unknown, other: unknown): void {
  if (typeof en === "string" && typeof other === "string") {
    const known = translations.get(en) ?? new Set<string>();
    translations.set(en, known.add(other));
  } else if (typeof en === "object" && en !== null && typeof other === "object" && other !== null) {
    for (const [key, value] of Object.entries(en)) {
      pair(value, (other as Record<string, unknown>)[key]);
    }
  }
}

for (const exported of Object.values(modules).flatMap((module) => Object.values(module))) {
  const catalog = exported as { en?: unknown; pl?: unknown };
  if (typeof catalog?.en === "object" && typeof catalog.pl === "object") {
    pair(catalog.en, catalog.pl);
  }
}

const literal = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Matches exactly the English text or a translation of it; `tail` is a pattern allowed after it. */
export function named(english: string, tail = ""): RegExp {
  const texts = [english, ...(translations.get(english) ?? [])];
  return new RegExp(`^(?:${texts.map(literal).join("|")})${tail}$`);
}
