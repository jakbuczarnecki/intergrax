// @vitest-environment jsdom
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { SessionProvider } from "../auth/session";
import { componentTexts } from "./catalog/components";
import { shellTexts } from "./catalog/shell";
import { LanguageProvider } from "./context";
import { counted, formatMoment, formatNumber } from "./format";
import { browserLanguage } from "./language";
import { visibleTexts } from "./visibleText.testing";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const studio = () =>
  render(
    <LanguageProvider>
      <MemoryRouter>
        <SessionProvider>
          <App />
        </SessionProvider>
      </MemoryRouter>
    </LanguageProvider>,
  );

describe("the language of the interface", () => {
  it("starts with the language of the browser, English when the Studio does not have it", () => {
    expect(browserLanguage(["pl-PL", "en-US"])).toBe("pl");
    expect(browserLanguage(["de-DE", "pl"])).toBe("pl");
    expect(browserLanguage(["fr-FR"])).toBe("en");
    expect(browserLanguage([])).toBe("en");
  });

  it("is chosen by the person by its name, sets `lang` and is kept nowhere", () => {
    const stored = vi.spyOn(Storage.prototype, "setItem");
    studio();
    expect(document.documentElement.lang).toBe("en");

    fireEvent.change(screen.getByLabelText("Language"), { target: { value: "pl" } });

    expect(document.documentElement.lang).toBe("pl");
    expect(screen.getByRole("heading", { name: "Zaloguj" })).toBeTruthy();
    expect(screen.getByLabelText("Token dostępu")).toBeTruthy();
    expect(within(screen.getByRole("banner")).getByRole("link", { name: "Scenariusze" })).toBeTruthy();
    expect(screen.getByRole("option", { name: "English" })).toBeTruthy();
    expect(stored).not.toHaveBeenCalled();
    expect(document.cookie).toBe("");
  });

  it("starts in Polish for a Polish browser", () => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
    studio();
    expect(screen.getByRole("heading", { name: "Zaloguj" })).toBeTruthy();
    expect(screen.getByText("Przejdź do treści")).toBeTruthy();
  });

  it("counts in the forms of Polish and writes numbers and moments through Intl", () => {
    const issues = shellTexts.pl.issues;
    expect([1, 2, 4, 5, 12, 22, 25].map(issues)).toEqual(
      ["1 uwaga", "2 uwagi", "4 uwagi", "5 uwag", "12 uwag", "22 uwagi", "25 uwag"],
    );
    expect(shellTexts.en.issues(1)).toBe("1 issue");
    expect(shellTexts.en.issues(5)).toBe("5 issues");
    expect(counted("pl", 1.5, { one: "dzień", few: "dni", many: "dni", other: "dnia" })).toBe("1,5 dnia");
    expect(formatNumber("en", 12345.5)).toBe("12,345.5");
    expect(formatMoment("en", "2027-01-02T10:05:00Z")).toBe("2027-01-02 10:05 UTC");
    expect(formatMoment("pl", "2027-01-02T10:05:00Z")).toMatch(/^2 sty 2027.*10:05 UTC$/);
    expect(formatMoment("pl", "not a moment")).toBe("not a moment UTC");
  });

  it("keeps what is not a word of the Studio", () => {
    expect(componentTexts.pl.digest("sha256:ab")).toBe("Skrót sha256:ab");
  });
});

/** The screens whose texts are not in the catalog yet. A translated screen is removed; nothing is ever added. */
const NOT_YET_TRANSLATED = [
  "screens/approvals",
  "screens/build-job",
  "screens/cockpit",
  "screens/configure",
  "screens/describe",
  "screens/design",
  "screens/discover",
  "screens/dossier",
  "screens/improve",
  "screens/models",
  "screens/present",
  "screens/resume",
  "screens/run",
  "screens/test",
  "screens/timeline",
  "screens/understand",
];
const SOURCES = join(__dirname, "..");
/** Not shown to a person: the catalog itself, what tests are made of and the generated contract. */
const NOT_A_SOURCE = /^language\/catalog\/|(^|\/)testing\/|\.(test|testing|fixtures)\.|testHarness\.tsx$|\.gen\.ts$|\.d\.ts$/;

const sources = readdirSync(SOURCES, { recursive: true, encoding: "utf8" })
  .map((path) => path.replaceAll("\\", "/"))
  .filter((path) => /\.tsx?$/.test(path) && !NOT_A_SOURCE.test(path));
const inFolder = (folder: string) => sources.filter((path) => path.startsWith(`${folder}/`));

describe("no visible text outside the language catalog", () => {
  it("in any source but the screens still to be translated", () => {
    const checked = sources.filter((path) => !NOT_YET_TRANSLATED.some((folder) => path.startsWith(`${folder}/`)));
    expect(checked).toContain("screens/shared/words.ts");
    const found = checked.map((path) => [path, visibleTexts(path, readFileSync(join(SOURCES, path), "utf8"))] as const);
    expect(found.filter(([, texts]) => texts.length > 0)).toEqual([]);
  });

  it("lists as not translated only folders that exist", () => {
    for (const folder of NOT_YET_TRANSLATED) {
      expect([folder, inFolder(folder).length > 0]).toEqual([folder, true]);
    }
  });

  it.each([
    ["element text", "const a = <p>Saved</p>;"],
    ["a lower-case word in an element", 'const a = <p>{done ? "ready" : null}</p>;'],
    ["an aria label", 'const a = <nav aria-label="main" />;'],
    ["a title", 'const a = <b title={"more"} />;'],
    ["a placeholder", 'const a = <Field placeholder="name" />;'],
    ["a column header", 'const columns = [{ header: "state" }];'],
    ["a word list", 'const words = { open: "Open" };'],
    ["a sentence", 'const why = "the run failed";'],
    ["a template", "const a = (n: number) => `${n} runs done`;"],
    ["a template shown in an element", "const a = <p>{`v ${n}`}</p>;"],
    ["a client message that is not the catalog's", 'new SfxError("client.network", "Something else broke.", 0);'],
  ])("refuses %s", (_, source) => {
    expect(visibleTexts("sample.tsx", source)).not.toEqual([]);
  });

  it("accepts classes, codes, paths and catalog lookups", () => {
    const source =
      'const a = <a className="muted user-text" href="#main" type="text">{t.open} {`${value}`} – </a>;\n' +
      'if (code === "client.network") throw new Error("useSteps needs a StepsProvider");';
    expect(visibleTexts("sample.tsx", source)).toEqual([]);
  });
});
