import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { DraftProvider } from "../shared/drafts";
import { shownCodes } from "../shared/testing/codes";
import { click, digest, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { RegisterScreen } from "./RegisterScreen";

installDom();

const used = (change: Record<string, unknown> = {}) => ({
  system_id: "erp",
  system_name: "Accounting",
  operation_ids: ["read-invoices", "read-payments"],
  connection_ref: "conn-1",
  configuration_version: 2,
  basis: "QUALIFIED_HERE",
  reused_from_scenario_id: null,
  approved: true,
  connection_state: "ACTIVE",
  ...change,
});

const entry = (scenario_id: string, integrations: unknown[], change: Record<string, unknown> = {}) => ({
  scenario_id,
  package_id: "pkg",
  package_version: "1.0.0",
  lifecycle_state: "APPROVED",
  listing_state: "listed",
  retired: false,
  customer_owner: null,
  needs: [{ item_id: "n1", description: "Invoices of the month" }],
  produces: null,
  deployments: [{ deployment_id: "dep-1", environment_class: "LAB" }],
  integrations,
  ...change,
});

const page = (scenarios: unknown[], gaps: unknown[] = []) => ({
  complete: gaps.length === 0,
  scenarios,
  gaps,
  next_after_scenario_id: null,
});

const SOURCE = entry("alpha", [used()]);
const TARGET = entry("beta", []);
const WAITING = entry("beta", [used({ basis: "REUSED", reused_from_scenario_id: "alpha", approved: false })]);

const summary = (scenario_id: string) => ({ scenario_id, work_item_id: `wi-${scenario_id}`, lifecycle_state: "DRAFT" });

function show(register: unknown, more: Handlers = {}) {
  return renderSignedIn(
    <LanguageProvider>
      <DraftProvider>
        <RegisterScreen />
      </DraftProvider>
    </LanguageProvider>,
    {
      register_read: () => register,
      list_scenarios: () => ({ scenarios: [summary("alpha"), summary("beta")], next_after_scenario_id: null }),
      ...more,
    },
  );
}

const qualification = {
  artifact_id: "sfx:alpha:connection-qualification:q1",
  schema_version: "q.v1",
  version: 4,
  canonical_digest: digest("c"),
  system_id: "erp",
  connection_ref: "conn-1",
  data_origin: "SYNTHETIC",
};
const inventory = { schema_version: "i.v1", artifact_id: "sfx:beta:system-inventory", version: 2, canonical_digest: digest("d") };

const stored: Handlers = {
  list_artifacts: (body) => ({
    artifacts:
      body.scenario_id === "alpha"
        ? [{ artifact_id: qualification.artifact_id, kind: "connection-qualification", latest_version: 4 }]
        : [{ artifact_id: inventory.artifact_id, kind: "system-inventory", latest_version: 2 }],
    next_after_artifact_id: null,
  }),
  read_version: (body) => (body.scenario_id === "alpha" ? qualification : inventory),
};

const view = {
  approved: false,
  approval: null,
  use: {
    schema_version: "sfx.integration_use.v1",
    artifact_id: "sfx:beta:integration-use:u1",
    version: 1,
    canonical_digest: digest("e"),
    operation_ids: ["read-invoices"],
    data_origin: "SYNTHETIC",
    connection_ref: "conn-1",
    configuration_version: 2,
  },
};

const bodyOf = (calls: { operation: string; body: unknown }[], operation: string) =>
  calls.find((call) => call.operation === operation)?.body;

describe("register", () => {
  it("shows what the records state and what they do not, without codes", async () => {
    show(page([SOURCE]));
    await screen.findByText("Invoices of the month");
    expect(screen.getByText("Listed")).toBeDefined();
    expect(screen.getAllByText("not stated in the records")).toHaveLength(2);
    expect(screen.getByText("Qualified in this scenario")).toBeDefined();
    expect(shownCodes()).toEqual([]);
  });

  it("says when the register is empty", async () => {
    show(page([]));
    await screen.findByText("The register has no scenario");
  });

  it("says that the register is incomplete and names the gap without its code", async () => {
    const gap = { scenario_id: "gone", source: "STORE", code: "sfx.register.source_unreadable", detail: "artifact x" };
    show(page([SOURCE], [gap]));
    await screen.findByText(/so the register is not complete/);
    expect(screen.getByText("The register has no readable entry of this scenario.")).toBeDefined();
    expect(screen.queryByText(/sfx\.register/)).toBeNull();
  });

  it("records the owner under the work item of the scenario", async () => {
    const calls = show(page([SOURCE]), { register_declare_owner: () => ({}) });
    await screen.findByText("Invoices of the month");
    type("Person ID of the owner at the customer", "kim");
    click("Record the owner");
    await screen.findByText("The owner is recorded.");
    expect(bodyOf(calls, "register_declare_owner")).toMatchObject({
      scenario_id: "alpha",
      work_item_id: "wi-alpha",
      customer_owner_id: "kim",
    });
  });

  it("declares a narrower use with the current inventory and qualification", async () => {
    const calls = show(page([SOURCE, TARGET]), { ...stored, register_declare_use: () => ({}) });
    const boxes = await screen.findAllByLabelText("read-payments");
    (boxes[0] as HTMLInputElement).click();
    click("Declare the use");
    await screen.findByText("The use is declared. It now waits for approval by another person.");
    expect(bodyOf(calls, "register_declare_use")).toMatchObject({
      scenario_id: "beta",
      work_item_id: "wi-beta",
      source_scenario_id: "alpha",
      system_id: "erp",
      operation_ids: ["read-invoices"],
      data_origin: "SYNTHETIC",
      inventory_ref: { artifact_id: inventory.artifact_id, version: 2, schema_id: "i.v1" },
      qualification_ref: { artifact_id: qualification.artifact_id, version: 4, canonical_digest: digest("c") },
    });
  });

  it("does not declare a use when the scenario has no list of systems", async () => {
    const calls = show(page([SOURCE, TARGET]), {
      list_artifacts: () => ({ artifacts: [], next_after_artifact_id: null }),
    });
    await screen.findAllByLabelText("read-payments");
    click("Declare the use");
    await screen.findByText(/has no list of its systems yet/);
    expect(bodyOf(calls, "register_declare_use")).toBeUndefined();
  });

  it("approves exactly the version that was read", async () => {
    const calls = show(page([SOURCE, WAITING]), {
      register_read_use: () => view,
      register_approve_use: () => ({}),
    });
    await screen.findByText("Not approved");
    click("Review this use: erp");
    await screen.findByText(digest("e"));
    type("Reason", "Same data as before.");
    click("Approve version 1");
    click("Yes, approve it");
    await screen.findByText("The use is approved.");
    expect(bodyOf(calls, "register_approve_use")).toMatchObject({
      scenario_id: "beta",
      reviewed_digest: digest("e"),
      use_ref: { artifact_id: view.use.artifact_id, version: 1, canonical_digest: digest("e") },
    });
  });

  it("says when the service refuses the approver", async () => {
    show(page([SOURCE, WAITING]), {
      register_read_use: () => view,
      register_approve_use: () => refuse("sfx.approval.self_approval", "A declarer cannot approve.", 403),
    });
    await screen.findByText("Not approved");
    click("Review this use: erp");
    await screen.findByText(digest("e"));
    type("Reason", "Fine.");
    click("Approve version 1");
    click("Yes, approve it");
    await screen.findByText(/A declarer cannot approve\./);
  });
});
