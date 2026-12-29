import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../shared/api";
import { click, digest, installDom, refuse, renderSignedIn, store, typeRunIds } from "../testHarness";
import { Run } from "./Run";

installDom();

const blueprint = {
  artifact_id: "sfx:REF-1:blueprint",
  canonical_digest: digest("6"),
  schema_version: "sfx.scenario_blueprint.v1",
  version: 1,
} as Schemas["ScenarioBlueprint"];

const report = (evidence_refs: string[]) =>
  ({
    artifact_id: "sfx:REF-1:run-report",
    canonical_digest: digest("7"),
    version: 1,
    outcome: "SUCCEEDED",
    started_at: "2026-01-02T03:04:05.000000Z",
    finished_at: "2026-01-02T03:05:05.000000Z",
    measurements: {
      cost_minor_units: null,
      currency: null,
      tokens_total: 1234,
      latency_p50_ms: null,
      latency_p95_ms: null,
      throughput_per_minute: null,
    },
    evidence_refs,
    test_results: [],
    package: { package_id: "pkg", package_version: "1.0.0", package_checksum: digest("8") },
  }) as unknown as Schemas["ScenarioRunReport"];

const reads = store({ "sfx:REF-1:blueprint": blueprint });

async function show() {
  typeRunIds();
  click("Make and show the run report");
}

describe("Run results", () => {
  it("shows no number before a report is loaded", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, reads);

    expect(await screen.findByText("No run report is loaded.")).toBeTruthy();
  });

  it("does not show a number that has no evidence", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, { ...reads, run_report: () => report([]) });
    await screen.findByText("No run report is loaded.");

    await show();

    expect(await screen.findByText("No evidence - not shown")).toBeTruthy();
    expect(screen.queryByText("1234")).toBeNull();
  });

  it("opens the content an evidence link names, or says there is none", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, {
      ...reads,
      run_report: () => report(["sandbox-run:run-1"]),
    });
    await screen.findByText("No run report is loaded.");
    await show();
    expect(await screen.findByText("1234")).toBeTruthy();

    click("Evidence 1 of 1 for this run");

    expect(await screen.findByText(/no operation that opens evidence of this kind/)).toBeTruthy();
  });

  it("shows the refusal of the report", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, {
      ...reads,
      run_report: () => refuse("sfx.reporting.unknown_run", "There is no such run.", 404),
    });
    await screen.findByText("No run report is loaded.");

    await show();

    expect(await screen.findByText("There is no such run.")).toBeTruthy();
  });
});
