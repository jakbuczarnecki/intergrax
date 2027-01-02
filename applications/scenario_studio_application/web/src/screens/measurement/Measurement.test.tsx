import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { ScenarioProvider } from "../shared/scenario";
import { shownCodes } from "../shared/testing/codes";
import { click, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { Measurement } from "./Measurement";

installDom();

const digest = `sha256:${"d".repeat(64)}`;

const plan: Schemas["MeasurementPlan"] = {
  schema_version: "sfx.measurement_plan.v1",
  artifact_id: "sfx:inv:measurement-plan",
  version: 1,
  canonical_digest: digest,
  created_at: "2027-01-02T10:00:00.000000Z",
  created_by: { actor_kind: "HUMAN", principal_id: "ala" },
  change_reason: null,
  previous_ref: null,
  scenario_id: "inv",
  work_item_id: "wi-1",
  tenant_id: "t-1",
  workspace_id: "ws-1",
  terms: {
    metric: "Invoices paid twice",
    unit: "invoices per month",
    baseline: "12",
    period: { start: "2027-02-01T00:00:00.000000Z", end: "2027-05-01T00:00:00.000000Z" },
    source: "Ledger export",
    calculation: "Count of duplicates",
    owner: { actor_kind: "HUMAN", principal_id: "ola" },
  },
};

const approval = { approved_artifact_digest: digest, approver: { actor_kind: "HUMAN", principal_id: "boss" } };

const page = (entries: unknown[]) => () => ({ entries, next_after_version: null });

const show = (more: Handlers = {}) =>
  renderSignedIn(
    <LanguageProvider>
      <ScenarioProvider scenarioId="inv">
        <Measurement scenarioId="inv" />
      </ScenarioProvider>
    </LanguageProvider>,
    {
      list_scenarios: () => ({
        scenarios: [{ scenario_id: "inv", work_item_id: "wi-1", lifecycle_state: "DRAFT" }],
        next_after_scenario_id: null,
      }),
      list_artifacts: () => ({ artifacts: [], next_after_artifact_id: null }),
      read_measurement_plans: page([{ plan, approval: null }]),
      ...more,
    },
  );

function fillTerms() {
  type("What is measured", "Invoices paid twice");
  type("Unit", "invoices");
  type("Starting value", "12");
  type("Period from", "2027-02-01");
  type("Period to", "2027-05-01");
  type("Where the numbers come from", "Ledger");
  type("How the value is calculated", "Count");
  type("Owner (user ID)", "ola");
}

describe("Measurement plan", () => {
  it("states a first plan with the moments of the days", async () => {
    const calls = show({ read_measurement_plans: page([]), propose_measurement_plan: () => plan });
    expect(await screen.findByRole("heading", { name: "No measurement plan yet" })).toBeTruthy();

    fillTerms();
    click(/Record the plan/);

    expect(await screen.findByText("Version 1 of the plan is recorded.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "propose_measurement_plan")?.body).toMatchObject({
      work_item_id: "wi-1",
      terms: { period: { start: "2027-02-01T00:00:00Z" }, owner: { actor_kind: "HUMAN", principal_id: "ola" } },
    });
  });

  it("does not send a number or a period that cannot be right", async () => {
    const calls = show({ read_measurement_plans: page([]) });
    await screen.findByRole("heading", { name: "No measurement plan yet" });
    fillTerms();

    type("Starting value", "12,5");
    click(/Record the plan/);
    expect(screen.getByText(/with a dot as the decimal mark/)).toBeTruthy();

    type("Starting value", "12.5");
    type("Period to", "2027-01-01");
    click(/Record the plan/);
    expect(screen.getByText("The period ends after it starts.")).toBeTruthy();
    expect(calls.some((call) => call.operation === "propose_measurement_plan")).toBe(false);
  });

  it("changes a plan only with a reason and keeps the recorded moments", async () => {
    const calls = show({ change_measurement_plan: () => ({ ...plan, version: 2 }) });
    await screen.findByRole("heading", { name: "The current plan, version 1" });

    click(/Record the change/);
    expect(screen.getByText("Give the reason of the change first.")).toBeTruthy();
    type("Reason of the change", "the owner changed");
    click(/Record the change/);

    expect(await screen.findByText(/Version 2 of the plan is recorded/)).toBeTruthy();
    expect(calls.find((call) => call.operation === "change_measurement_plan")?.body).toMatchObject({
      reason: "the owner changed",
      terms: { period: plan.terms.period },
    });
    expect(shownCodes()).toEqual([]);
  });

  it("approves the exact version and reads it again with the approval held", async () => {
    let approved = false;
    const calls = show({
      approve_measurement_plan: () => ((approved = true), approval),
      read_measurement_plans: () => ({
        entries: [{ plan, approval: approved ? approval : null }],
        next_after_version: null,
      }),
    });
    await screen.findByRole("heading", { name: "The current plan, version 1" });
    type("Reason", "agreed");
    click(/Approve version 1/);
    click("Yes, approve it");

    expect(await screen.findAllByText("Approved by boss")).not.toHaveLength(0);
    const reads = calls.filter((call) => call.operation === "read_measurement_plans");
    expect(reads.at(-1)?.body).toMatchObject({ approvals: [approval] });
    expect(calls.find((call) => call.operation === "approve_measurement_plan")?.body).toMatchObject({
      reviewed_digest: digest,
    });
  });

  it("shows a refused change and keeps what was typed", async () => {
    show({ change_measurement_plan: () => refuse("sfx.approval.not_permitted", "You may not.", 403) });
    await screen.findByRole("heading", { name: "The current plan, version 1" });
    type("Reason of the change", "mine");
    click(/Record the change/);

    expect((await screen.findByRole("alert")).textContent).toContain("Your account may not do this");
    expect(screen.getByLabelText<HTMLTextAreaElement>("Reason of the change").value).toBe("mine");
  });

  it("shows a refused read", async () => {
    show({ read_measurement_plans: () => refuse("sfx.approval.not_permitted", "You may not read.", 403) });

    expect((await screen.findByRole("alert")).textContent).toContain("Your account may not do this");
    expect(screen.queryByRole("button", { name: /Record the plan/ })).toBeNull();
  });
});
