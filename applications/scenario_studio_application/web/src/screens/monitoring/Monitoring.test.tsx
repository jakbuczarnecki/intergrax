import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { ScenarioProvider } from "../shared/scenario";
import { shownCodes } from "../shared/testing/codes";
import { click, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { Monitoring } from "./Monitoring";

installDom();

const artifact = (kind: string, part: string) => ({
  artifact_id: `sfx:inv:${kind}:${part}`,
  kind,
  latest_version: 1,
});

const plan = {
  deployment_id: "dep-1",
  version: 3,
  detect_within_seconds: 3600,
  sampling: { size: 20, seed: "s", min_pass: 9000 },
  indicators: [
    { indicator_id: "error-rate", kind: "TECHNICAL", bound: "AT_MOST", limit: 5, unit: "%", max_age_seconds: 60 },
    { indicator_id: "matched", kind: "BUSINESS", bound: "AT_LEAST", limit: 90, unit: "%", max_age_seconds: 86_400 },
  ],
};

const evaluation = {
  deployment_id: "dep-1",
  created_at: "2027-01-02T10:00:00.000000Z",
  indicators: [
    { indicator_id: "error-rate", status: "WITHIN", value: 2, measured_at: "2027-01-02T09:00:00.000000Z" },
    { indicator_id: "matched", status: "INDICATOR_MISSING", value: null, measured_at: null },
  ],
  sample: {
    sample_size: 0,
    population_size: 0,
    pass_rate: null,
    min_pass: 9000,
    status: "INDICATOR_MISSING",
    evaluator: { principal: { principal_id: "judge-1" } },
  },
};

const alert = {
  artifact_id: "sfx:inv:production-alert:a1",
  deployment_id: "dep-1",
  subject: "sample-evaluation",
  cause: "LIMIT_BREACHED",
  condition_began_at: null,
  detection_seconds: 7200,
  within_declared_time: false,
};

const replay = {
  artifact_id: "sfx:inv:back-test:r1",
  created_at: "2027-01-02T10:00:00.000000Z",
  dataset_id: "set-1",
  measurement_sha: "a".repeat(40),
  steps: [{}, {}],
  reproducibility: "NOT_REPRODUCIBLE",
  compared_with: { artifact_id: "x" },
  differing_moments: ["2027-01-01"],
};

const ALL = {
  artifacts: [
    artifact("deployment-record", "dep-1"),
    artifact("indicator-plan", "dep-1"),
    artifact("production-evaluation", "dep-1"),
    artifact("production-alert", "a1"),
    artifact("back-test", "r1"),
  ],
  versions: {
    "sfx:inv:indicator-plan:dep-1": plan,
    "sfx:inv:production-evaluation:dep-1": evaluation,
    "sfx:inv:production-alert:a1": alert,
    "sfx:inv:back-test:r1": replay,
  } as Record<string, unknown>,
};

const BARE = { artifacts: [artifact("deployment-record", "dep-1")], versions: {} as Record<string, unknown> };

function show({ artifacts, versions }: typeof ALL | typeof BARE, more: Handlers = {}) {
  return renderSignedIn(
    <LanguageProvider>
      <ScenarioProvider scenarioId="inv">
        <Monitoring scenarioId="inv" />
      </ScenarioProvider>
    </LanguageProvider>,
    {
      list_scenarios: () => ({
        scenarios: [{ scenario_id: "inv", work_item_id: "wi-1", lifecycle_state: "DRAFT" }],
        next_after_scenario_id: null,
      }),
      list_artifacts: () => ({ artifacts, next_after_artifact_id: null }),
      read_version: (body) => (versions as Record<string, unknown>)[body.artifact_id],
      ...more,
    },
  );
}

function fill(prefix: number, name: string) {
  type("Indicator name", name, prefix);
  type("Limit value", "5", prefix);
  type("Unit", "%", prefix);
  type("Oldest accepted measurement, in seconds", "60", prefix);
}

function fillRest() {
  type("Notice a broken limit within, in seconds", "3600");
  type("Sample size", "20");
  type("Seed of the sample", "s1");
  type("Share of the sample that must pass, in percent", "92.5");
}

const sent = (calls: { operation: string }[]) => calls.some((call) => call.operation === "declare_indicator_plan");

describe("monitoring", () => {
  it("shows the limits, the latest measurement, the alerts and the replays without codes", async () => {
    show(ALL);
    await screen.findByText("Declared limits, version 3");
    expect(screen.getByText(/proves nothing about production/)).toBeDefined();
    expect(screen.getByText("At most 5 %")).toBeDefined();
    expect(screen.getByText("A broken limit must be noticed within 1 hour.")).toBeDefined();
    expect(screen.getByText("No measurement")).toBeDefined();
    expect(screen.getByText("Limit broken")).toBeDefined();
    expect(screen.getByText("2 hours, later than declared")).toBeDefined();
    expect(screen.getByText("Not the same result")).toBeDefined();
    expect(screen.getByText(/Share that passed: not measured\. Required: 90%/)).toBeDefined();
    expect(shownCodes()).toEqual([]);
  });

  it("says when nothing is deployed and nothing was replayed", async () => {
    show({ artifacts: [], versions: {} });
    await screen.findByText("Nothing is deployed");
    expect(screen.getByText("No replay on past data is recorded.")).toBeDefined();
  });

  it("does not send an unfinished form", async () => {
    const calls = show(BARE);
    await screen.findByText("No limits are declared yet.");
    click("Declare the limits");
    expect(screen.getByRole("alert").textContent).toBe("Fill in every field of every limit first.");
    expect(sent(calls)).toBe(false);
  });

  it("does not send limits of one kind only or a share above 100", async () => {
    const calls = show(BARE);
    await screen.findByText("No limits are declared yet.");
    fill(0, "error-rate");
    fill(1, "matched");
    fillRest();
    type("Share of the sample that must pass, in percent", "101");
    click("Declare the limits");
    expect(screen.getByRole("alert").textContent).toContain("from 0 to 100");
    type("Kind", "TECHNICAL", 1);
    click("Declare the limits");
    expect(screen.getByRole("alert").textContent).toContain("one technical and one business");
    expect(sent(calls)).toBe(false);
  });

  it("does not send a line of models without a digest", async () => {
    const calls = show(BARE);
    await screen.findByText("No limits are declared yet.");
    fill(0, "error-rate");
    fill(1, "matched");
    fillRest();
    type("Models and instructions that wrote the scenario", "model-a");
    click("Declare the limits");
    expect(screen.getByRole("alert").textContent).toContain("one digest");
    expect(sent(calls)).toBe(false);
  });

  it("declares the limits with the work item of the scenario and the share in basis points", async () => {
    const calls = show(BARE, { declare_indicator_plan: () => ({ version: 1 }) });
    await screen.findByText("No limits are declared yet.");
    fill(0, "error-rate");
    fill(1, "matched");
    fillRest();
    type("Models and instructions that wrote the scenario", `model-a sha256:${"b".repeat(64)}`);
    click("Declare the limits");
    await screen.findByText("Version 1 of the limits is recorded.");
    expect(calls.find((call) => call.operation === "declare_indicator_plan")?.body).toMatchObject({
      work_item_id: "wi-1",
      deployment_id: "dep-1",
      detect_within_seconds: 3600,
      sampling: { size: 20, seed: "s1", min_pass: 9250 },
      authoring_models: [{ model_id: "model-a", instruction_digest: `sha256:${"b".repeat(64)}` }],
    });
  });

  it("keeps what was typed when the service refuses", async () => {
    show(BARE, { declare_indicator_plan: () => refuse("sfx.monitoring.invalid_plan", "Name another one.", 422) });
    await screen.findByText("No limits are declared yet.");
    fill(0, "error-rate");
    fill(1, "matched");
    fillRest();
    click("Declare the limits");
    await screen.findByText(/Name another one\./);
    expect((screen.getAllByLabelText("Indicator name")[0] as HTMLInputElement).value).toBe("error-rate");
  });
});
