import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { click, digest, installDom, renderSignedIn, type, type Handlers } from "../testHarness";
import { NextStep } from "./NextStep";

installDom();

const candidate = (state: "NEW" | "ACCEPTED", rank = 1) => ({
  rank,
  opportunity_id: `opp-${rank}`,
  state,
  findings: [{ scenario_id: "REF-1", run_id: "run-1", finding_id: "f-1", line_id: "l-1", finding_digest: digest("a") }],
  proof_level: "TECHNICAL",
  evidence_refs: ["evidence-1"],
  amounts: [{ currency: "EUR", amount: "15" }],
  runs_seen: 2,
  first_seen: "2026-01-02T03:00:00.000000Z",
  candidate_links: [
    {
      basis: "FOUND_BY",
      source_scenario_id: "REF-1",
      output_id: "out-1",
      kind: "RESULT",
      meaning: "Matched invoices",
      confirmed: false,
    },
  ],
  unknowns: ["The value is not measured."],
});

const page = (candidates: unknown[], after: number | null = null, proposal = "d") => ({
  schema_version: "sfx.next_step_page.v1",
  proposal_digest: digest(proposal),
  ordering_rule: "Most runs first.",
  statement: "This is not a value claim.",
  candidates,
  next_after_rank: after,
});

const show = (handlers: Handlers) =>
  renderSignedIn(
    <LanguageProvider>
      <NextStep />
    </LanguageProvider>,
    handlers,
  );

describe("NextStep", () => {
  it("shows every page with the finding, the links and what is not known", async () => {
    let calls = 0;
    show({
      list_next_steps: () => (calls++ ? page([candidate("NEW", 2)]) : page([candidate("NEW")], 1)),
    });
    await screen.findByRole("heading", { name: "2. opp-2" });
    expect(screen.getByRole("heading", { name: "1. opp-1" })).toBeTruthy();
    expect(screen.getAllByText(/f-1, found by REF-1 in run run-1/)).toHaveLength(2);
    expect(screen.getAllByText(/REF-1: out-1 \(Result\)\. Matched invoices/)).toHaveLength(2);
    expect(screen.getAllByText("The value is not measured.")).toHaveLength(2);
  });

  it("refuses pages of two different proposals", async () => {
    let calls = 0;
    show({
      list_next_steps: () => (calls++ ? page([], null, "e") : page([candidate("NEW")], 1)),
    });
    await screen.findByText(/changed while they were read/);
  });

  it("records the choice of the shown proposal with the reason, then offers to open the scenario", async () => {
    const chosen: unknown[] = [];
    let state: "NEW" | "ACCEPTED" = "NEW";
    show({
      list_next_steps: () => page([candidate(state)]),
      choose_next_step: (body) => {
        chosen.push(body);
        state = "ACCEPTED";
        return {};
      },
    });
    await screen.findByRole("button", { name: /^Choose opp-1/ });
    click(/^Choose opp-1/);
    expect(chosen).toEqual([]);
    type("Reason for the choice", "Checked");
    click(/^Choose opp-1/);
    await screen.findByRole("button", { name: /^Open the scenario/ });
    expect(chosen).toEqual([
      { workspace_id: "ws-1", proposal_digest: digest("d"), opportunity_id: "opp-1", reason: "Checked" },
    ]);
  });

  it("opens the scenario of a chosen proposal and links to it", async () => {
    let open = true;
    show({
      list_next_steps: () => page(open ? [candidate("ACCEPTED")] : []),
      open_opportunity_scenario: () => {
        open = false;
        return { scenario_id: "REF-2" };
      },
    });
    await screen.findByRole("button", { name: /^Open the scenario/ });
    type("Business domain", "finance");
    type("Business objective", "Check invoices");
    click(/^Open the scenario/);
    const link = await screen.findByRole("link", { name: "Open scenario REF-2" });
    expect(link.getAttribute("href")).toBe("/scenarios/REF-2");
    await screen.findByText("Nothing to propose");
  });

  it("shows a refused read and a refused choice", async () => {
    show({
      list_next_steps: () => page([candidate("NEW")]),
      choose_next_step: () => {
        throw new Error("down");
      },
    });
    await screen.findByRole("button", { name: /^Choose opp-1/ });
    type("Reason for the choice", "Checked");
    click(/^Choose opp-1/);
    await screen.findByRole("alert");
  });
});
