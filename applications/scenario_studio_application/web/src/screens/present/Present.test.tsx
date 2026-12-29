import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../shared/api";
import { seal } from "../shared/api";
import { button, click, digest, installDom, notPermitted, renderSignedIn, store, type, typeRunIds } from "../testHarness";
import { Present } from "./Present";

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
  it("seals a request with the digest the server computes", async () => {
    // Vector computed with agents/scenario_factory canonical_digest.
    const sealed = await seal({ b: null, a: "zażółć \"x\"\n", c: [1, { e: true, d: "€" }] });

    expect(sealed.canonical_digest).toBe("sha256:32b1871586c336a8942fba577c915007cf47518f050596ec711c2b4c2d14d10b");
  });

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
    expect(sent["requested_at"]).toMatch(/\.\d{6}Z$/);
  });

  it("shows a refusal and keeps the input", async () => {
    renderSignedIn(<Present scenarioId="REF-1" />, { ...reads, run_report: notPermitted });
    await screen.findByRole("heading", { name: "Report and value" });
    fill();

    click("Record the value estimate");

    expect(await screen.findByText("You may not do this here.")).toBeTruthy();
    await waitFor(() => expect(screen.getAllByDisplayValue("team-lead")).toHaveLength(1));
  });
});
