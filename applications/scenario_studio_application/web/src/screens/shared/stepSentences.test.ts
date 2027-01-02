// Every fixed sentence the service writes for a step has a Polish one.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { stepSentenceTexts } from "../../language/catalog/stepSentences";
import { stepSentence } from "./stepSentences";

const SERVICE = resolve(process.cwd(), "../../../agents/scenario_factory/services/steps.py");

/** The double quoted literals of the service file that are sentences; adjacent literals are one sentence. */
function written(): string[] {
  const source = readFileSync(SERVICE, "utf8")
    .replace(/"""[\s\S]*?"""/g, "")
    .replace(/^\s*#.*$/gm, "")
    .replace(/(?<![fr])"\r?\n\s*"/g, "");
  return [...source.matchAll(/(?<![f\w])"([A-Z][^"{}\n]* [^"{}\n]*\.)"/g)].map((found) => found[1] ?? "");
}

describe("the sentences of the steps", () => {
  const known = new Set<string>(Object.values(stepSentenceTexts.en));

  it("finds the sentences in the service", () => {
    expect(written().length).toBeGreaterThan(60);
  });

  it("has every one of them", () => {
    expect(written().filter((sentence) => !known.has(sentence))).toEqual([]);
  });

  it("says them in Polish and keeps an unknown one as the service sent it", () => {
    expect(stepSentence("pl", "No build has been started.")).toBe("Nie rozpoczęto żadnej budowy.");
    expect(stepSentence("en", "No build has been started.")).toBe("No build has been started.");
    expect(stepSentence("pl", "A sentence added later.")).toBe("A sentence added later.");
  });
});
