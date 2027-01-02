import { fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { shownCodes } from "../shared/testing/codes";
import { click, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { Opportunities } from "./Opportunities";
import { byValue, type Entry } from "./useOpportunities";

installDom();

const entry = (id: string, amount: string, more: Partial<Entry> = {}): Entry => ({
  opportunity_id: id,
  state: "NEW",
  findings: [
    { scenario_id: "inv", run_id: "run-1", finding_id: "f-1", line_id: "l-1", finding_digest: `sha256:${"a".repeat(64)}` },
  ],
  amounts: [{ currency: "EUR", amount }],
  first_seen: "2027-01-01T10:00:00.000000Z",
  last_seen: "2027-01-02T10:00:00.000000Z",
  assessments: [],
  decision_ref: null,
  changed_since_decision: false,
  loss_keys: [`sha256:${"b".repeat(64)}`],
  history: [
    {
      at: "2027-01-01T10:00:00.000000Z",
      kind: "FOUND",
      amounts: [{ currency: "EUR", amount }],
      choice: null,
      by: null,
    },
  ],
  answered_by: [],
  ...more,
});

const page = (entries: Entry[]): Schemas["OpportunityPageView"] => ({
  schema_version: "sfx.opportunity_page.v1",
  entries,
  described: entries.map((item) => ({ opportunity_id: item.opportunity_id, title: null, options: [] })),
  hypotheses_not_listed: 2,
  statement: "not shown",
  next_after_id: null,
});

const show = (handlers: Handlers, entries = [entry("opp-small", "10"), entry("opp-large", "900")]) =>
  renderSignedIn(
    <LanguageProvider>
      <Opportunities />
    </LanguageProvider>,
    { list_opportunities: () => page(entries), ...handlers },
  );

const rows = () => screen.getAllByRole("row").slice(1).map((row) => row.textContent ?? "");

describe("Opportunities", () => {
  it("puts the largest loss first and says that cost and risk are not measured here", async () => {
    show({});
    await screen.findByRole("table");

    expect(rows()[0]).toContain("opp-large");
    expect(rows()[1]).toContain("opp-small");
    expect(screen.getByText(/Cost and risk are not part of this list/)).toBeTruthy();
    expect(screen.getByText(/2 hypotheses of the runs/)).toBeTruthy();
    expect(screen.getByText("Which loss is worth removing first?")).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });

  it("does not order losses of several currencies", () => {
    const usd = entry("opp-usd", "999", { amounts: [{ currency: "USD", amount: "999" }] });
    const { rows: kept, ordered } = byValue([entry("opp-eur", "1"), usd]);

    expect(ordered).toBe(false);
    expect(kept.map((item) => item.opportunity_id)).toEqual(["opp-eur", "opp-usd"]);
  });

  it("records a decision only after a reason and a confirmation that repeats the loss", async () => {
    const calls = show({ decide_opportunity: () => ({}) });
    await screen.findByRole("table");
    click("Show opp-large");
    const detail = within(screen.getByRole("region", { name: "Opportunity opp-large" }));

    fireEvent.click(detail.getByRole("button", { name: /Record the decision/ }));
    expect(screen.queryByRole("dialog")).toBeNull();

    type("Reason", "checked with the owner");
    fireEvent.click(detail.getByRole("button", { name: /Record the decision/ }));
    expect(screen.getByRole("dialog").textContent).toContain("900 EUR");
    click("Yes, record it");

    expect(await screen.findByText("The decision is recorded.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "decide_opportunity")?.body).toMatchObject({
      opportunity_id: "opp-large",
      choice: "ACCEPTED",
      reason: "checked with the owner",
    });
  });

  it("opens a scenario for an accepted opportunity and links the scenarios that answer it", async () => {
    const accepted = entry("opp-1", "50", {
      state: "ACCEPTED",
      answered_by: [
        {
          scenario_id: "inv-2",
          work_item_id: "wi-2",
          build_entry_ref: {
            artifact_id: "sfx:inv-2:opportunity-build",
            version: 1,
            schema_id: "sfx.opportunity_build_entry.v1",
            canonical_digest: `sha256:${"c".repeat(64)}`,
          },
        },
      ],
    });
    const calls = show({ open_opportunity_scenario: () => ({ scenario_id: "inv-3" }) }, [accepted]);
    await screen.findByRole("table");
    click("Show opp-1");

    expect(screen.getByRole("link", { name: "Open scenario inv-2" }).getAttribute("href")).toBe("/scenarios/inv-2");
    type("Business domain", "accounts payable");
    type("Business objective", "stop double payments");
    click(/Open the scenario/);

    expect(await screen.findByText(/The scenario inv-3 is open/)).toBeTruthy();
    expect(calls.find((call) => call.operation === "open_opportunity_scenario")?.body).toMatchObject({
      opportunity_id: "opp-1",
      domain: "accounts payable",
      data_classification: "INTERNAL",
    });
  });

  it("says when there is nothing yet", async () => {
    show({}, []);
    expect(await screen.findByRole("heading", { name: "No opportunity yet" })).toBeTruthy();
  });

  it("shows a refusal of the list and offers to read it again", async () => {
    show({ list_opportunities: () => refuse("sfx.approval.not_permitted", "You may not read this.", 403) });

    expect((await screen.findByRole("alert")).textContent).toContain("Your account may not do this");
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
    expect(screen.queryByRole("table")).toBeNull();
  });

  it("keeps the reason when the service refuses the decision", async () => {
    show({ decide_opportunity: () => refuse("sfx.approval.self_approval", "another person must decide", 403) });
    await screen.findByRole("table");
    click("Show opp-large");
    type("Reason", "mine");
    click(/Record the decision/);
    click("Yes, record it");

    expect((await screen.findByRole("alert")).textContent).toContain("another person must decide");
    expect(screen.getByLabelText<HTMLTextAreaElement>("Reason").value).toBe("mine");
  });
});
