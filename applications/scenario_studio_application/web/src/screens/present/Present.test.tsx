import { screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { button, click, digest, installDom, notPermitted, refuse, renderSignedIn, store, type, typeRunIds } from "../testHarness";
import { Present } from "./Present";
import { shownCodes } from "../shared/testing/codes";

installDom();

const reads = store({
  "sfx:REF-1:blueprint": {
    artifact_id: "sfx:REF-1:blueprint",
    canonical_digest: digest("6"),
    schema_version: "sfx.scenario_blueprint.v1",
    version: 1,
  },
});

const runReport = () =>
  ({ artifact_id: "sfx:REF-1:run-report", version: 1, evidence_refs: [] }) as unknown as Schemas["ScenarioRunReport"];

const value = {
  basis: "ESTIMATE",
  currency: "EUR",
  assumptions: [{ assumption_id: "cases", source: "ESTIMATED", statement: "100 cases per month" }],
  estimate: { savings_per_month_minor_units: 4200, payback_months: null },
} as unknown as Schemas["ScenarioValueReport"];

function fill() {
  typeRunIds();
  type("Number", "100", 1);
  type("How it is known", "ESTIMATED", 1);
  type("Where it comes from", "team-lead", 1);
}

describe("Report and value", () => {
  it("asks for the run and shows no money before assumptions are stated", async () => {
    renderSignedIn(<Present scenarioId="REF-1" />, reads);
    await screen.findByRole("heading", { name: "Report and value" });

    expect(button("Record the value estimate").getAttribute("aria-disabled")).toBe("true");
    expect(screen.getByText("No value report is loaded.")).toBeTruthy();
  });

  it("requires the source of every number", async () => {
    renderSignedIn(<Present scenarioId="REF-1" />, reads);
    await screen.findByRole("heading", { name: "Report and value" });
    typeRunIds();

    type("Number", "100", 1);

    expect(screen.getByText(/say how the number is known/)).toBeTruthy();
  });

  it("marks an estimate as an estimate with its assumptions", async () => {
    const calls = renderSignedIn(<Present scenarioId="REF-1" />, {
      ...reads,
      run_report: runReport,
      value_estimate: () => value,
    });
    await screen.findByRole("heading", { name: "Report and value" });
    fill();

    click("Record the value estimate");

    expect(await screen.findByText("Estimate, not a measured result")).toBeTruthy();
    expect(screen.getByText("100 cases per month")).toBeTruthy();
    const sent = calls.find((call) => call.operation === "value_estimate")?.body ?? {};
    expect(sent["cases_per_month"]).toEqual({ value: 100, source: "ESTIMATED", reference: "team-lead" });
    expect(sent["cost_per_hour"]).toBeNull();
    expect(sent).not.toHaveProperty("canonical_digest");
    expect(sent).not.toHaveProperty("tenant_id");
    expect(sent["requested_at"]).toMatch(/\.\d{6}Z$/);
  });

  it("hides the estimate when another run is chosen or a number is changed", async () => {
    renderSignedIn(<Present scenarioId="REF-1" />, { ...reads, run_report: runReport, value_estimate: () => value });
    await screen.findByRole("heading", { name: "Report and value" });
    fill();
    click("Record the value estimate");
    await screen.findByText("Estimate, not a measured result");

    type("Candidate ID", "candidate-2");
    expect(screen.queryByText("Estimate, not a measured result")).toBeNull();
    expect(screen.getByText(/The value report read before belongs to run/).textContent).toContain("candidate-1");
    type("Candidate ID", "candidate-1");
    expect(screen.getByText("Estimate, not a measured result")).toBeTruthy();

    type("Number", "101", 1);
    expect(screen.queryByText("Estimate, not a measured result")).toBeNull();
    expect(screen.getByText(/A number was changed after the last estimate/)).toBeTruthy();
  });

  it("shows a refusal and keeps the input", async () => {
    renderSignedIn(<Present scenarioId="REF-1" />, { ...reads, run_report: notPermitted });
    await screen.findByRole("heading", { name: "Report and value" });
    fill();

    click("Record the value estimate");

    expect(await screen.findByText("You may not do this here.")).toBeTruthy();
    expect(screen.queryByText(/An estimate needs a run/)).toBeNull();
    await waitFor(() => expect(screen.getAllByDisplayValue("team-lead")).toHaveLength(1));
  });

  it("says what an estimate needs when the run is not a pass, and shows no money", async () => {
    renderSignedIn(<Present scenarioId="REF-1" />, {
      ...reads,
      run_report: runReport,
      value_estimate: () => refuse("sfx.value.no_estimate", "run run-1: the business result is not PASS", 422),
    });
    await screen.findByRole("heading", { name: "Report and value" });
    fill();

    click("Record the value estimate");

    expect(await screen.findByText(/An estimate needs a run whose business result is Passed/)).toBeTruthy();
    expect(screen.queryByText("Correct the input and try again.")).toBeNull();
    expect(screen.getByText("No value report is loaded.")).toBeTruthy();
  });
});

describe("A value estimate sent again after a lost answer", () => {
  it("is the same request, although time has passed, and a changed number is a new one", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-01-02T03:04:05Z"));
    const calls = renderSignedIn(<Present scenarioId="REF-1" />, {
      ...reads,
      run_report: runReport,
      value_estimate: () => refuse("sfx.port.unavailable", "Not reachable.", 503),
    });
    await screen.findByRole("heading", { name: "Report and value" });
    fill();
    const sent = () => calls.filter((call) => call.operation === "value_estimate").map((call) => call.body);

    for (const count of [1, 2, 3]) {
      if (count === 3) {
        type("Number", "101", 1);
      }
      click("Record the value estimate");
      await waitFor(() => expect(sent()).toHaveLength(count));
      await screen.findByRole("alert");
      vi.setSystemTime(new Date(`2026-01-02T03:1${count}:00Z`));
    }
    vi.useRealTimers();

    expect(sent()[1]).toEqual(sent()[0]);
    expect(sent()[2]?.["requested_at"]).not.toBe(sent()[0]?.["requested_at"]);
  });
});

describe("Report and value with the values the service writes", () => {
  it("shows none of them as a code", async () => {
    renderSignedIn(<Present scenarioId="REF-1" />, { ...reads, run_report: runReport, value_estimate: () => value });
    await screen.findByRole("heading", { name: "Report and value" });
    fill();

    click("Record the value estimate");
    await screen.findByText("Estimate, not a measured result");

    expect(shownCodes()).toEqual([]);
  });
});

describe("Report and value in Polish", () => {
  afterEach(() => vi.restoreAllMocks());

  const openPolish = (overrides: Parameters<typeof renderSignedIn>[1]) => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
    return renderSignedIn(
      <LanguageProvider>
        <Present scenarioId="REF-1" />
      </LanguageProvider>,
      { ...reads, ...overrides },
    );
  };

  const fillPolish = async () => {
    await screen.findByRole("heading", { name: "Raport i wartość" });
    typeRunIds();
    type("Liczba", "100", 1);
    type("Skąd wiadomo", "ESTIMATED", 1);
    type("Źródło liczby", "team-lead", 1);
    click("Zapisz szacunek wartości");
  };

  it("records an estimate with the same numbers as in English", async () => {
    const calls = openPolish({ run_report: runReport, value_estimate: () => value });
    await fillPolish();

    expect(await screen.findByText("Szacunek, nie wynik pomiaru")).toBeTruthy();
    expect(screen.getByText("100 cases per month")).toBeTruthy();
    const sent = calls.find((call) => call.operation === "value_estimate")?.body ?? {};
    expect(sent["cases_per_month"]).toEqual({ value: 100, source: "ESTIMATED", reference: "team-lead" });
  });

  it("says in Polish that the request is refused", async () => {
    openPolish({ run_report: notPermitted });
    await fillPolish();

    const alerts = await screen.findAllByRole("alert");
    expect(alerts[0]?.textContent).toContain("To konto nie ma takich uprawnień.");
    expect(screen.getByText("Nie wczytano raportu o wartości.")).toBeTruthy();
  });
});
