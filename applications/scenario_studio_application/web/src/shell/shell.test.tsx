// The stepper, the right rail and the Help page over a fake transport. Fixtures use the reference scenario REF-1.
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { Link, Navigate, Route, Routes } from "react-router";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../screens/shared/api";
import { ScenarioProvider, useScenario } from "../screens/shared/scenario";
import { Help } from "../screens/help/Help";
import { artifacts, digest, installDom, refuse, renderSignedIn, type Handlers } from "../screens/testHarness";
import { RightRail } from "./RightRail";
import { ScenarioShell } from "./ScenarioShell";
import { STEPS } from "../screens/shared/steps";
import { StepsProvider } from "./useSteps";

installDom();

type StepView = Schemas["StepView"];

const steps = (overrides: Partial<Record<StepView["step_id"], Partial<StepView>>> = {}): Schemas["StepListView"] => ({
  api_version: "1.0.0",
  scenario_id: "REF-1",
  lifecycle_state: "BUILT",
  steps: STEPS.map(({ slug, label }) => ({
    step_id: slug,
    title: label,
    purpose: `What ${label} is for.`,
    needed: `What ${label} needs.`,
    status: "not_started",
    reason: `Why ${label} waits.`,
    since: null,
    issues: [],
    evidence: [],
    record_ref: null,
    ...overrides[slug],
  })),
});

const known: Handlers = {
  list_scenarios: () => ({
    workspace_id: "ws-1",
    scenarios: [{ scenario_id: "REF-1", title: "Invoice intake", state: "BUILT", updated_at: "2026-01-02T03:04:05Z" }],
    next_after_scenario_id: null,
  }),
  list_artifacts: artifacts(),
};

const shell = (path: string, handlers: Handlers) =>
  renderSignedIn(
    <>
      <Link to="/scenarios/REF-1/test">to the test</Link>
      <Routes>
        <Route path="/" element={<Navigate to={path} />} />
        <Route path="/scenarios/:scenarioId/:step" element={<ScenarioShell />} />
        <Route path="/scenarios/:scenarioId/:step/v/:version" element={<ScenarioShell />} />
      </Routes>
    </>,
    { ...known, ...handlers },
  );

const rail = () => within(screen.getByRole("complementary", { name: "Context" }));
const stepLine = (name: string) => screen.getByRole("link", { name }).closest("li") as HTMLElement;

describe("the stepper", () => {
  it("shows each status the service gave and never guesses one it did not give", async () => {
    shell("/scenarios/REF-1/build", {
      read_steps: () =>
        steps({
          describe: { status: "done" },
          discover: { status: "in_progress" },
          design: { status: "invalidated" },
          approve: { status: "blocked" },
          test: { status: null, reason: "This host cannot say it." },
        }),
    });

    // The first render of the whole shell is slow on a loaded machine.
    await screen.findByText("Invalidated", {}, { timeout: 4000 });
    expect(stepLine("Describe").textContent).toContain("Done");
    expect(stepLine("Discover").textContent).toContain("In progress");
    expect(stepLine("Understand").textContent).toContain("Not started");
    expect(stepLine("Design").textContent).toContain("Invalidated");
    expect(stepLine("Approve").textContent).toContain("Blocked");
    expect(stepLine("Test").textContent).toContain("Not known");
  });

  it("shows no status when the read is refused, and says so", async () => {
    shell("/scenarios/REF-1/build", { read_steps: () => refuse("sfx.policy.not_permitted", "You may not read it.", 403) });

    await screen.findByText("Step statuses could not be read.");
    expect(stepLine("Describe").textContent).toBe("Describe");
    expect(rail().getByText("The explanation of this step could not be read.")).toBeTruthy();
    expect(rail().getByRole("button", { name: "Read the steps again" })).toBeTruthy();
  });
});

describe("the right rail", () => {
  const blocked = steps({
    understand: {
      status: "blocked",
      reason: "The last specification was refused.",
      issues: [{ message: "No measurable goal is stated.", code: "sfx.spec.no_goal", pointer: "/acceptance_criteria" }],
      evidence: [],
      record_ref: {
        schema_id: "sfx.business_scenario_specification.v1",
        artifact_id: "sfx:REF-1:specification",
        version: 3,
        canonical_digest: digest("2"),
      },
    },
    test: {
      status: "in_progress",
      since: "2026-01-02T03:04:05.000000Z",
      evidence: [{ name: "Test run run-1", artifact_ref: null, evidence_ref: "sfx-run:REF-1:key:sha256" }],
    },
  });

  it("explains the step shown: purpose, need, reason, issues and versions, with codes as a detail", async () => {
    shell("/scenarios/REF-1/understand/v/2", { read_steps: () => blocked });

    await waitFor(() => rail().getByText("The last specification was refused."));
    expect(rail().getByText("What Understand is for.")).toBeTruthy();
    expect(rail().getByText("What Understand needs.")).toBeTruthy();
    expect(rail().getByText("Blocked")).toBeTruthy();
    expect(rail().getByText("No measurable goal is stated.").textContent).not.toContain("sfx.");
    expect(rail().getByText("sfx.spec.no_goal").closest("details")?.open).toBe(false);
    expect(rail().getByText("Version 3 is current.")).toBeTruthy();
    expect(rail().getByText("The link names version 2.")).toBeTruthy();
    expect(rail().getByText("No evidence is stored for this step.")).toBeTruthy();
  });

  it("follows to another step, reads the steps again and opens its evidence", async () => {
    const calls = shell("/scenarios/REF-1/understand", { read_steps: () => blocked });
    await waitFor(() => rail().getByText("The last specification was refused."));
    const before = calls.filter((call) => call.operation === "read_steps").length;

    fireEvent.click(screen.getByRole("link", { name: "to the test" }));

    await waitFor(() => rail().getByText("Since 2026-01-02 03:04 UTC."));
    expect(rail().getByRole("button", { name: /Test run run-1/ })).toBeTruthy();
    await waitFor(() => expect(calls.filter((call) => call.operation === "read_steps").length).toBe(before + 1));
  });

  it("names a missing scenario and asks for no steps", async () => {
    const calls = shell("/scenarios/REF-1/build", {
      list_scenarios: () => ({ workspace_id: "ws-1", scenarios: [], next_after_scenario_id: null }),
      read_steps: () => steps(),
    });

    await waitFor(() => rail().getByText("This workspace has no scenario with this ID."));
    expect(calls.some((call) => call.operation === "read_steps")).toBe(false);
  });

  it("shows the new status after an action read the scenario again", async () => {
    let done = false;
    const Act = () => {
      const { reload } = useScenario();
      return <button onClick={reload}>act</button>;
    };
    renderSignedIn(
      <ScenarioProvider scenarioId="REF-1">
        <StepsProvider step="design">
          <Act />
          <RightRail slug="design" version={undefined} />
        </StepsProvider>
      </ScenarioProvider>,
      { ...known, read_steps: () => steps({ design: { status: done ? "done" : "invalidated" } }) },
    );
    await waitFor(() => rail().getByText("Invalidated"));

    done = true;
    fireEvent.click(screen.getByRole("button", { name: "act" }));

    await waitFor(() => rail().getByText("Done"));
  });
});

describe("the Help page", () => {
  it("lists every step with the texts of the service and what each status means", async () => {
    const calls = renderSignedIn(<Help />, { read_steps: () => steps() });

    await screen.findByText("What Describe is for.");
    for (const { label } of STEPS) {
      expect(screen.getByRole("heading", { name: label, level: 3 })).toBeTruthy();
      expect(screen.getByText(`Needed to go on: What ${label} needs.`)).toBeTruthy();
    }
    for (const status of ["Not started", "In progress", "Done", "Blocked", "Invalidated"]) {
      expect(screen.getByText(status)).toBeTruthy();
    }
    expect(screen.getByText(/1\.0\.0/)).toBeTruthy();
    expect(calls).toEqual([{ operation: "read_steps", body: { workspace_id: "ws-1", scenario_id: null } }]);
  });

  it("says when the steps cannot be read", async () => {
    renderSignedIn(<Help />, { read_steps: () => refuse("sfx.policy.not_permitted", "You may not read it.", 403) });

    await screen.findByText(/You may not read it/);
    expect(screen.getByText("Done")).toBeTruthy();
  });
});
