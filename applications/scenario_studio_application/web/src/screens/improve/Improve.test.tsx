import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../shared/api";
import {
  click,
  digest,
  installDom,
  notPermitted,
  renderSignedIn,
  specification,
  store,
  type,
  type Handlers,
} from "../testHarness";
import { Improve } from "./Improve";

installDom();

function handlers(current: () => Schemas["BusinessScenarioSpecification"]): Handlers {
  const reads = store({ "sfx:REF-1:specification": null });
  return {
    ...reads,
    read_version: (body) => (body.artifact_id === "sfx:REF-1:specification" ? current() : reads.read_version?.(body)),
    list_versions: () => ({
      versions: [
        {
          artifact_ref: {
            schema_id: "s",
            artifact_id: "sfx:REF-1:specification",
            version: 1,
            canonical_digest: digest("2"),
          },
          approval_binding_refs: [],
          created_at: "2026-01-02T03:04:05.000000Z",
          created_by: { actor_kind: "HUMAN", principal_id: "anna" },
        },
      ],
      next_after_version: null,
    }),
    list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
  };
}

const RULE = "Rule R1";

describe("Improve and versions", () => {
  it("names the provenance as recorded", async () => {
    renderSignedIn(
      <Improve scenarioId="REF-1" />,
      handlers(() => specification()),
    );

    await screen.findByLabelText(RULE);

    expect(screen.getByText("You said")).toBeTruthy();
    expect(screen.getByText("The system inferred this")).toBeTruthy();
    expect(screen.getByText("No approval recorded")).toBeTruthy();
  });

  it("says there is no specification", async () => {
    renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...store({}),
      list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
    });

    expect(await screen.findByRole("heading", { name: "No specification yet" })).toBeTruthy();
  });

  it("saves a new version and keeps earlier manual edits", async () => {
    let current = specification();
    const calls = renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...handlers(() => current),
      store_specification: () => {
        current = specification({
          version: 2,
          canonical_digest: digest("b"),
          business_rules: [{ rule_id: "R1", statement: "Over 3000 goes to a person", deterministic: true }],
        });
        return current;
      },
    });
    await screen.findByLabelText(RULE);

    type(RULE, "Over 3000 goes to a person");
    click("Save as a new version");

    expect(await screen.findByText("Saved as specification version 2.")).toBeTruthy();
    expect(screen.getByText(/The earlier approval does not cover it/)).toBeTruthy();
    expect(screen.getByText(/"Over 5000 goes to a person" became "Over 3000 goes to a person"/)).toBeTruthy();
    expect(calls.find((call) => call.operation === "store_specification")?.body["edits"]).toEqual({
      objective: "Route invoices",
      business_rules: [{ rule_id: "R1", statement: "Over 3000 goes to a person", deterministic: true }],
    });
  });

  it("does not save over a version changed elsewhere and keeps the input", async () => {
    let current = specification();
    const calls = renderSignedIn(
      <Improve scenarioId="REF-1" />,
      handlers(() => current),
    );
    await screen.findByLabelText(RULE);
    type(RULE, "Over 3000 goes to a person");
    current = specification({ version: 2, canonical_digest: digest("c") });

    click("Save as a new version");

    expect(await screen.findByText(/Not saved: the specification changed elsewhere/)).toBeTruthy();
    expect(screen.getByDisplayValue("Over 3000 goes to a person")).toBeTruthy();
    expect(calls.some((call) => call.operation === "store_specification")).toBe(false);
  });

  it("shows a refused save", async () => {
    renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...handlers(() => specification()),
      store_specification: notPermitted,
    });
    await screen.findByLabelText(RULE);
    type(RULE, "Changed");

    click("Save as a new version");

    expect(await screen.findByText("You may not do this here.")).toBeTruthy();
  });
});
