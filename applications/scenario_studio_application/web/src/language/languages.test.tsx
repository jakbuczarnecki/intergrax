// @vitest-environment jsdom
// Every language of `LANGUAGES` is complete: catalogs, the tables made per language and the chooser.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { codesIn } from "../screens/shared/serverCodes";
import { wordsIn } from "../screens/shared/words";
import { LanguageChoice } from "../shell/LanguageChoice";
import { defineCatalog, type Catalog } from "./catalog";
import { LANGUAGE_NAMES } from "./catalog/languages";
import { formatNumber } from "./format";
import { LANGUAGES, type Language } from "./language";
import { perLanguage } from "./perLanguage";

afterEach(cleanup);

const expected = [...LANGUAGES].sort();
const modules = import.meta.glob<Record<string, unknown>>("./catalog/**/*.ts", { eager: true });
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

/** The exports that hold a catalog: they have the source language as a member. */
const catalogs = Object.entries(modules).flatMap(([path, module]) =>
  Object.entries(module)
    .filter(([, value]) => isObject(value) && isObject(value["en"]))
    .map(([name, value]) => [`${path} ${name}`, value as Record<Language, unknown>] as const),
);

/** The keys of a catalog, by path; a word and a sentence with a value in it are both leaves. */
const shape = (value: unknown, path = ""): string[] =>
  isObject(value)
    ? Object.entries(value).flatMap(([key, inner]) => shape(inner, `${path}.${key}`))
    : [`${path}:${typeof value}`];

describe("every language of the Studio", () => {
  it("is in every catalog, with every word of the source", () => {
    expect(catalogs.length).toBeGreaterThan(20);
    for (const [name, catalog] of catalogs) {
      expect(Object.keys(catalog).sort(), name).toEqual(expected);
      for (const language of LANGUAGES) {
        expect(shape(catalog[language]).sort(), `${name} ${language}`).toEqual(shape(catalog.en).sort());
      }
    }
  });

  it("has a name in the chooser, which offers exactly the languages", () => {
    expect(Object.keys(LANGUAGE_NAMES).sort()).toEqual(expected);
    render(<LanguageChoice />);
    expect(screen.getAllByRole("option").map((option) => (option as HTMLOptionElement).value)).toEqual(LANGUAGES);
  });

  it("has its tables and its number format", () => {
    expect(Object.keys(perLanguage((language) => language)).sort()).toEqual(expected);
    for (const language of LANGUAGES) {
      expect(wordsIn(language).words("RUNNING")).toBeTruthy();
      expect(codesIn(language).UNKNOWN_CODE).toBeTruthy();
      expect(formatNumber(language, 1)).toBe("1");
    }
  });

  it("is not listed by hand in any source: tables per language come from `perLanguage`", () => {
    const sources = join(__dirname, "..");
    const pairs = readdirSync(sources, { recursive: true, encoding: "utf8" })
      .map((path) => path.replaceAll("\\", "/"))
      .filter((path) => /\.tsx?$/.test(path) && !/^language\/|\.(test|testing)\./.test(path))
      .filter((path) => /\ben\s*:[^\n]*\bpl\s*:|"en"\s*\|\s*"pl"/.test(readFileSync(join(sources, path), "utf8")));
    expect(pairs).toEqual([]);
  });

  it("is required by the types: a catalog without a language or a word does not compile", () => {
    // @ts-expect-error a language is missing
    const oneLanguage: Catalog<{ word: string }> = { en: { word: "w" } };
    // @ts-expect-error a word is missing
    const oneWord = defineCatalog({ first: "a", second: "b" }, { first: "a" });
    expect([oneLanguage, oneWord]).toHaveLength(2);
  });
});
