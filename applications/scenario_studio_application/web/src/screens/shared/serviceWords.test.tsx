// @vitest-environment jsdom
// Every code the Python sources can send has words in every language, and a sentence without one is not passed off
// as the words of the Studio.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import { LANGUAGES, SOURCE_LANGUAGE, type Language } from "../../language/language";
import { codesIn } from "./serverCodes";
import { ServiceSentence } from "./ServiceSentence";
import { refusalWords } from "./serviceWords";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const REPOSITORY = join(process.cwd(), "..", "..", "..");
const WRITERS = ["agents/scenario_factory", "applications/scenario_studio_application"];
const NOT_SOURCES = new Set(["tests", "web", "node_modules", "__pycache__", ".venv"]);
/** A code in quotes, alone or before its sentence; a name ending in a version names a schema. */
const CODE = /["'](sfx(?:\.[a-z0-9_]+){2,})(?=["']|: )/g;
const SCHEMA = /\.v\d+$/;

function sources(folder: string): string[] {
  return readdirSync(folder, { withFileTypes: true }).flatMap((entry) => {
    if (entry.isDirectory()) {
      return NOT_SOURCES.has(entry.name) ? [] : sources(join(folder, entry.name));
    }
    return entry.name.endsWith(".py") ? [join(folder, entry.name)] : [];
  });
}

const CODES = [
  ...new Set(
    WRITERS.flatMap((writer) => sources(join(REPOSITORY, writer))).flatMap((file) =>
      [...readFileSync(file, "utf8").matchAll(CODE)].map((found) => found[1] as string),
    ),
  ),
].filter((code) => !SCHEMA.test(code));

const wordsFor = (language: Language, code: string) =>
  codesIn(language).codeWords(code) ?? refusalWords(language, code);

const shown = (language: Language, message: string, code?: string) => {
  vi.spyOn(navigator, "languages", "get").mockReturnValue([language]);
  const rendered = render(
    <LanguageProvider>
      <p>
        <ServiceSentence message={message} code={code} />
      </p>
    </LanguageProvider>,
  );
  return rendered.container;
};

describe("the words of the codes of the service", () => {
  it("has every code of the Python sources in every language", () => {
    expect(CODES.length).toBeGreaterThan(600);
    for (const language of LANGUAGES) {
      expect(CODES.filter((code) => wordsFor(language, code) === undefined)).toEqual([]);
    }
  });

  it("says a sentence with a known code in the chosen language and keeps the text of the service", () => {
    const message = "sfx.links.unknown_input: the summary has no input 'invoices'";
    const container = shown("pl", message);
    expect(container.textContent).toContain(refusalWords("pl", "sfx.links.unknown_input"));
    expect(screen.getByText(message).getAttribute("lang")).toBe(SOURCE_LANGUAGE);
  });

  it("claims no words for a sentence without a code or with an unknown one", () => {
    const container = shown("pl", "Something nobody listed", "sfx.nobody.listed_this");
    expect(container.textContent).toContain("Studio nie ma po polsku słów");
    expect(screen.getByText("Something nobody listed").getAttribute("lang")).toBe(SOURCE_LANGUAGE);
  });

  it("leaves the source language as it was", () => {
    expect(shown(SOURCE_LANGUAGE, "Something nobody listed").textContent).toBe("Something nobody listed");
  });
});
