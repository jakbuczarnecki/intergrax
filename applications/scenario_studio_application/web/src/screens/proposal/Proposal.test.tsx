import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { ScenarioProvider } from "../shared/scenario";
import { shownCodes } from "../shared/testing/codes";
import { click, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { Proposal } from "./Proposal";

installDom();

const digest = (letter: string) => `sha256:${letter.repeat(64)}`;

const pack: Schemas["ProposalPackage"] = {
  schema_version: "sfx.proposal_package.v1",
  artifact_id: "sfx:inv:proposal-package",
  version: 2,
  canonical_digest: digest("d"),
  created_at: "2027-01-02T10:00:00.000000Z",
  created_by: { actor_kind: "HUMAN", principal_id: "ala" },
  environment_class: "LAB",
  run_id: "run-1",
  scenario_id: "inv",
  work_item_id: "wi-1",
  tenant_id: "t-1",
  workspace_id: "ws-1",
  commitment_notice: "not shown",
  parts: [
    { part: "FINDINGS", present: true, note: "" },
    { part: "ASSESSMENT", present: false, note: "no assessment is recorded" },
  ],
  statements: [
    {
      part: "FINDINGS",
      text: "Invoices were paid twice",
      proof_level: null,
      evidence_refs: ["evidence-1"],
      source_member: "findings[0]",
      source_ref: {
        artifact_id: "sfx:inv:findings",
        version: 1,
        schema_id: "sfx.findings.v1",
        canonical_digest: digest("e"),
      },
      details: [
        { name: "standing", value: "FACT" },
        { name: "recomputed_amount", value: "900" },
      ],
    },
  ],
};

const approval = {
  schema_version: "sfx.proposal_approval_ref.v1",
  approved_artifact_digest: digest("d"),
  approver: { actor_kind: "HUMAN", principal_id: "boss" },
};

const handlers = (more: Handlers = {}): Handlers => ({
  list_scenarios: () => ({
    scenarios: [{ scenario_id: "inv", work_item_id: "wi-1", lifecycle_state: "DRAFT" }],
    next_after_scenario_id: null,
  }),
  list_artifacts: () => ({ artifacts: [], next_after_artifact_id: null }),
  list_opportunities: () => ({
    entries: [
      {
        findings: [
          { scenario_id: "inv", run_id: "run-1" },
          { scenario_id: "other", run_id: "run-9" },
        ],
      },
    ],
    hypotheses_not_listed: 0,
    next_after_id: null,
  }),
  read_proposal: () => ({ package: pack, approval: null }),
  ...more,
});

const show = (more: Handlers = {}) =>
  renderSignedIn(
    <LanguageProvider>
      <ScenarioProvider scenarioId="inv">
        <Proposal scenarioId="inv" />
      </ScenarioProvider>
    </LanguageProvider>,
    handlers(more),
  );

describe("Proposal", () => {
  it("shows the statements as written, the missing part and that nothing is promised", async () => {
    show();

    expect(await screen.findByText("Invoices were paid twice")).toBeTruthy();
    expect(screen.getByText(/commits no price, service level or return/)).toBeTruthy();
    expect(screen.getByText(/No record of the scenario gives this part/)).toBeTruthy();
    expect(screen.getByText("Standing: Fact")).toBeTruthy();
    expect(screen.getByText("Recomputed amount: 900")).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });

  it("still shows the recorded approval after the page is loaded again", async () => {
    show({ read_proposal: () => ({ package: pack, approval }) });

    expect(await screen.findByText("Version 2 is approved by boss.")).toBeTruthy();
    expect(screen.getByRole("button", { name: /Export the approved version/ })).toBeTruthy();
  });

  it("composes from the run of this scenario only", async () => {
    const calls = show({ compose_proposal: () => ({ version: 3 }) });
    const select = await screen.findByLabelText<HTMLSelectElement>("Findings of the diagnostic run");
    expect([...select.options].map((option) => option.value)).toEqual(["", "run-1"]);

    fireEvent.change(select, { target: { value: "run-1" } });
    click(/Compose the proposal/);

    expect(await screen.findByText(/Version 3 of the proposal is composed/)).toBeTruthy();
    expect(calls.find((call) => call.operation === "compose_proposal")?.body).toMatchObject({
      work_item_id: "wi-1",
      run_id: "run-1",
    });
  });

  it("approves the version that was read and exports that version with its approval", async () => {
    const calls = show({
      approve_proposal: () => approval,
      export_proposal: () => ({ package: pack, approval, files: [{ name: "proposal.txt", content: "a b" }] }),
    });
    await screen.findByText("Invoices were paid twice");
    expect(screen.queryByRole("button", { name: /Export the approved version/ })).toBeNull();

    type("Reason", "checked");
    click(/Approve version 2/);
    click("Yes, approve it");

    expect(await screen.findByText("Version 2 is approved by boss.")).toBeTruthy();
    click(/Export the approved version/);
    const link = await screen.findByRole("link", { name: "Save proposal.txt" });
    expect(link.getAttribute("href")).toContain("a%20b");
    expect(calls.find((call) => call.operation === "approve_proposal")?.body).toMatchObject({
      reviewed_digest: digest("d"),
      reason: "checked",
    });
    expect(calls.find((call) => call.operation === "export_proposal")?.body).toMatchObject({ approval });
  });

  it("offers to compose where nothing was composed", async () => {
    show({ read_proposal: () => refuse("sfx.persistence.not_found", "none", 404) });

    expect(await screen.findByRole("heading", { name: "No proposal yet" })).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows a refused approval and keeps the version unapproved", async () => {
    show({ approve_proposal: () => refuse("sfx.approval.self_approval", "another person must approve", 403) });
    await screen.findByText("Invoices were paid twice");
    type("Reason", "mine");
    click(/Approve version 2/);
    click("Yes, approve it");

    expect((await screen.findByRole("alert")).textContent).toContain("another person must approve");
    expect(screen.queryByRole("button", { name: /Export the approved version/ })).toBeNull();
    expect(screen.getByLabelText<HTMLTextAreaElement>("Reason").value).toBe("mine");
  });

  it("shows a refused read", async () => {
    show({ read_proposal: () => refuse("sfx.approval.not_permitted", "You may not read this.", 403) });

    expect((await screen.findByRole("alert")).textContent).toContain("Your account may not do this");
  });
});
