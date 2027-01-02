import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { digest, installDom, refuse, renderSignedIn, type Handlers } from "../testHarness";
import { ScenarioProvider } from "../shared/scenario";
import { Path } from "./Path";

installDom();

const at = (day: number) => `2026-01-0${day}T03:00:00.000000Z`;
const person = (name: string) => ({ kind: "user", principal_id: name });
const record = (day: number) => ({ created_at: at(day), created_by: person("ann") });
const ref = (artifact_id: string) => ({ artifact_id, version: 1, digest: digest("a") });

const ORDER = ["describe", "discover", "understand", "design", "configure", "approve", "build", "test", "run"];
const steps = (done: number) => ({
  steps: [...ORDER, "present", "improve"].map((step_id, index) => ({
    step_id,
    status: index < done ? "done" : "not_started",
    reason: null,
    needed: null,
    since: null,
    record_ref: index < done ? ref(`record-${index + 1}`) : null,
    issues: [],
    evidence: [],
    title: step_id,
    purpose: "",
  })),
});

const handlers = (done: number, extra: Handlers = {}): Handlers => ({
  list_scenarios: () => ({
    schema_version: "sfx.scenario_page.v1",
    scenarios: [{ scenario_id: "REF-1", title: "Invoices", digest: digest("b") }],
    next_after_scenario_id: null,
  }),
  list_artifacts: () => ({ artifacts: [], next_after_artifact_id: null }),
  list_opportunities: () => ({ entries: [], hypotheses: [], next_after: null }),
  read_steps: () => steps(done) as never,
  read_version: (body) => record(Number(String(body.artifact_id).split("-")[1])) as never,
  links_read: () => ({
    declaration: null,
    declared_for_current: false,
    other_scenarios: [],
    next_after_scenario_id: null,
    specification_ref: null,
  }),
  list_pending_approvals: () => ({ workspace_id: "ws-1", pending: [], next_after_scenario_id: null }),
  read_proposal: () => refuse("sfx.persistence.not_found", "not found", 404),
  read_measurement_plans: () => ({ entries: [], next_after_version: null }) as never,
  ...extra,
});

const show = (given: Handlers) =>
  renderSignedIn(
    <LanguageProvider>
      <ScenarioProvider scenarioId="REF-1">
        <Path scenarioId="REF-1" />
      </ScenarioProvider>
    </LanguageProvider>,
    given,
  );

const row = async (name: string) => {
  const cell = await screen.findByRole("cell", { name });
  return within(cell.closest("tr") as HTMLTableRowElement);
};

describe("Path", () => {
  it("names who acts on the first open step and since when, from the record before it", async () => {
    show(handlers(2));
    const understand = await row("Understand");
    expect(understand.getByText("Waiting")).toBeTruthy();
    expect(understand.getByText("The delivery engineer")).toBeTruthy();
    expect(understand.getByText(/^Waiting since .*2026/)).toBeTruthy();
    expect((await row("Design")).getByText("Not reached")).toBeTruthy();
  });

  it("times a done step from the record of the step before", async () => {
    show(handlers(2));
    const discover = await row("Discover");
    expect(discover.getByText("Done")).toBeTruthy();
    expect(discover.getByText("1 d 0 h after the step before")).toBeTruthy();
  });

  it("links the deployment and monitoring steps to their screens", async () => {
    show(handlers(11));
    for (const [name, slug] of [
      ["Deployment and schedule", "operation"],
      ["Monitoring", "monitoring"],
    ] as const) {
      expect((await row(name)).getByRole("link").getAttribute("href")).toBe(`/scenarios/REF-1/${slug}`);
    }
  });

  it("never shows realized value as reached", async () => {
    show(handlers(11));
    const value = await row("Realized value");
    expect(value.getByText("Not reached")).toBeTruthy();
    expect(value.getByText(/A value estimate and a sandbox run are not realized value\./)).toBeTruthy();
  });

  it("waits for an approver of a composed proposal", async () => {
    show(
      handlers(11, {
        read_proposal: () => ({ package: { ...record(3), version: 2 }, approval: null }) as never,
      }),
    );
    const proposal = await row("Proposal");
    expect(proposal.getByText("A person with the right to approve who did not write it")).toBeTruthy();
    expect(proposal.getByText("Version 2 is composed and has no recorded approval.")).toBeTruthy();
  });
});
