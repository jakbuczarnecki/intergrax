import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { ScenarioProvider } from "../shared/scenario";
import { shownCodes } from "../shared/testing/codes";
import { click, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { Operation } from "./Operation";

installDom();

const digest = `sha256:${"d".repeat(64)}`;

const schedule = {
  deployment_id: "dep-1",
  created_by: { actor_kind: "HUMAN", principal_id: "ala" },
  package: { package_version: "1.2.0" },
  approval: { approver: { actor_kind: "HUMAN", principal_id: "boss" } },
  limits: {
    max_starts: 4,
    window_seconds: 86_400,
    cost_per_start_minor_units: 250,
    cost_budget_minor_units: 10_000,
    currency: "EUR",
  },
};

const incident = (more: Partial<Schemas["IncidentRecord"]> = {}) => ({
  incident_id: "inc-1",
  deployment_id: "dep-1",
  cause_code: "security-concern",
  suspended_at: "2027-01-02T10:00:00.000000Z",
  suspended_by: { actor_kind: "HUMAN", principal_id: "ala" },
  runs: [{ run_key: "run-1", deployment_id: "dep-1", state: "OUTCOME_UNKNOWN" }],
  writes: [],
  dependents: ["payroll"],
  resumption: null,
  canonical_digest: digest,
  ...more,
});

const artifact = (kind: string, part: string) => ({
  artifact_id: `sfx:inv:${kind}:${part}`,
  kind,
  latest_version: 1,
});

interface Records {
  artifacts: ReturnType<typeof artifact>[];
  versions?: Record<string, unknown>;
}

const DEPLOYED: Records = {
  artifacts: [artifact("deployment-record", "dep-1"), artifact("diagnosis-schedule", "dep-1")],
  versions: { "sfx:inv:diagnosis-schedule:dep-1": schedule },
};

function show({ artifacts, versions = {} }: Records, more: Handlers = {}) {
  return renderSignedIn(
    <LanguageProvider>
      <ScenarioProvider scenarioId="inv">
        <Operation scenarioId="inv" />
      </ScenarioProvider>
    </LanguageProvider>,
    {
      list_scenarios: () => ({
        scenarios: [{ scenario_id: "inv", work_item_id: "wi-1", lifecycle_state: "DRAFT" }],
        next_after_scenario_id: null,
      }),
      list_artifacts: () => ({ artifacts, next_after_artifact_id: null }),
      read_version: (body) => versions[body.artifact_id],
      ...more,
    },
  );
}

describe("what runs", () => {
  it("shows the schedule with its limits and says it runs on synthetic data only", async () => {
    show(DEPLOYED);
    await screen.findByText("1.2.0");
    expect(screen.getByText("A schedule runs only on synthetic data in the laboratory environment.")).toBeDefined();
    expect(screen.getByText("EUR 2.50")).toBeDefined();
    expect(screen.getByText("1 day")).toBeDefined();
    expect(screen.getByText("boss")).toBeDefined();
    expect(screen.getByText(/cannot set a schedule/)).toBeDefined();
    expect(shownCodes()).toEqual([]);
  });

  it("is empty without a deployment and offers no stop", async () => {
    show({ artifacts: [] });
    await screen.findByText("Nothing is deployed");
    expect(screen.queryByRole("button", { name: /Suspend/ })).toBeNull();
  });

  it("stops only after the confirmation and names the scenarios that are hit", async () => {
    const calls = show(DEPLOYED, { stop_diagnosis: () => incident() });
    await screen.findByText("1.2.0");
    click("Stop the diagnosis");
    expect(calls.some((call) => call.operation === "stop_diagnosis")).toBe(false);
    click("Yes, stop it");
    await screen.findByText("The diagnosis is stopped. Scenarios that use this one and are hit: payroll.");
    expect(calls.find((call) => call.operation === "stop_diagnosis")?.body).toEqual({
      workspace_id: "ws-1",
      scenario_id: "inv",
      deployment_id: "dep-1",
    });
  });

  it("says that it is not known who is hit when the links could not be read", async () => {
    show(DEPLOYED, { stop_diagnosis: () => incident({ dependents: null }) });
    await screen.findByText("1.2.0");
    click("Stop the diagnosis");
    click("Yes, stop it");
    await screen.findByText(/so which scenarios are hit is not known/);
  });

  it("does not suspend before a reason is chosen, then sends the chosen one", async () => {
    const calls = show(DEPLOYED, { deployment_suspend: () => incident({ dependents: [] }) });
    await screen.findByText("1.2.0");
    click("Suspend");
    expect(screen.getByText("Choose the reason first.")).toBeDefined();
    expect(screen.queryByRole("button", { name: /Yes, suspend it/ })).toBeNull();
    type("Why", "security-concern");
    click("Suspend");
    click("Yes, suspend it");
    await screen.findByText("The deployment is suspended. No scenario uses this one.");
    expect(calls.find((call) => call.operation === "deployment_suspend")?.body).toMatchObject({
      deployment_id: "dep-1",
      cause_code: "security-concern",
    });
  });

  it("shows a suspension that holds, with who is hit, and offers no second one", async () => {
    show(
      {
        artifacts: [...DEPLOYED.artifacts, artifact("incident-record", "inc-1")],
        versions: { ...DEPLOYED.versions, "sfx:inv:incident-record:inc-1": incident({ cause_code: "odd-one" }) },
      },
    );
    await screen.findByText("Suspended");
    expect(screen.getByText("Scenarios that use this one and are hit: payroll.")).toBeDefined();
    expect(screen.getByText("Another reason")).toBeDefined();
    click("Stop the diagnosis");
    expect(screen.getAllByText("The deployment is suspended already.")).toHaveLength(2);
    expect(screen.queryByRole("button", { name: /Yes, stop it/ })).toBeNull();
    expect(shownCodes()).toEqual([]);
  });

  it("shows the refusal of the service and keeps the deployment", async () => {
    show(DEPLOYED, { stop_diagnosis: () => refuse("sfx.policy.refused", "Only a person stops it.", 403) });
    await screen.findByText("1.2.0");
    click("Stop the diagnosis");
    click("Yes, stop it");
    await screen.findByText(/Only a person stops it\./);
    expect(screen.getByText("Not suspended")).toBeDefined();
  });

  it("shows why the records could not be read", async () => {
    show(DEPLOYED, { read_version: () => refuse("sfx.persistence.integrity", "The record is damaged.", 500) });
    await screen.findByText(/The record is damaged\./);
  });
});
