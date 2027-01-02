// The words of the codes that come with a message of the service: a refusal, a notice, an issue.
import { refusalTexts } from "../../language/catalog/refusals";
import type { Language } from "../../language/language";

const FAMILIES = Object.keys(refusalTexts.en).filter((key) => key.endsWith("_"));

/** Nothing when the code has no words; `code` is the whole code, with `sfx.` in front. */
export function refusalWords(language: Language, code: string): string | undefined {
  const texts: Readonly<Record<string, string>> = refusalTexts[language];
  if (!code.startsWith("sfx.")) {
    return undefined;
  }
  const name = code.slice("sfx.".length);
  const key = Object.hasOwn(texts, name) ? name : FAMILIES.find((family) => name.startsWith(family));
  return key === undefined ? undefined : texts[key];
}
