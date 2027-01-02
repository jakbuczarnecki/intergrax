import { cleanup, fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { click, digest, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import type { Specification } from "../shared/types";
import { Links, linksNeeded, useLinks } from "./Links";

installDom();

const select = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

const summary = {
  canonical_digest: digest("s"),
  version: 2,
  inputs: [{ input_id: "invoice", description: "Invoices" }],
  outputs: [{ output_id: "decision", description: "A decision" }],
} as unknown as Specification;

const reference = { artifact_id: "sfx:a:specification", version: 2, canonical_digest: digest("s") };

const other = (id: string, outputs: [string, "RESULT" | "EVENT"][]) => ({
  scenario_id: id,
  offers: outputs.map(([output_id, kind]) => ({ output_id, kind, meaning: `${output_id} of ${id}` })),
});

const view = (over: Record<string, unknown> = {}) => ({
  schema_version: "sfx.link_declaration_view.v1",
  scenario_id: "a",
  declaration: null,
  specification_ref: reference,
  declared_for_current: false,
  other_scenarios: [other("b", [["booked", "RESULT"], ["paid", "EVENT"]])],
  next_after_scenario_id: null,
  ...over,
});

function Panel() {
  const links = useLinks("a", summary);
  return (
    <>
      <p>{linksNeeded(links.data) ? "needed" : "free"}</p>
      <Links scenarioId="a" summary={summary} links={links} />
    </>
  );
}

const show = (handlers: Handlers) =>
  renderSignedIn(
    <LanguageProvider>
      <Panel />
    </LanguageProvider>,
    { links_propose: () => proposed(), ...handlers },
  );

const proposed = (proposals: unknown[] = []) => ({ scenario_id: "a", specification_ref: reference, proposals });

describe("Links", () => {
  it("asks for nothing of a customer with no other scenario", async () => {
    show({ links_read: () => view({ other_scenarios: [] }) });
    await screen.findByText("free");
    expect(screen.queryByRole("heading", { name: "Links with other scenarios" })).toBeNull();
  });

  it("states that there are none, bound to the version shown, with every page of the others", async () => {
    const sent: unknown[] = [];
    let pages = 0;
    let declared = false;
    show({
      links_read: () =>
        pages++ === 0
          ? view({ next_after_scenario_id: "b" })
          : view({ other_scenarios: [other("c", [])], declared_for_current: declared }),
      links_confirm: (body) => {
        sent.push(body);
        declared = true;
        return {};
      },
    });
    await screen.findByText("c offers no output.");
    expect(screen.getByText("needed")).toBeTruthy();
    click(/^State that there are no links for summary version 2/);
    await screen.findByText("The links of summary version 2 were declared.");
    expect(sent).toEqual([
      {
        workspace_id: "ws-1",
        scenario_id: "a",
        specification_ref: reference,
        offers: [{ output_id: "decision", kind: "RESULT", meaning: "A decision" }],
        uses: [],
        states_no_links: true,
        accepted_dependents: [],
      },
    ]);
  });

  it("declares the chosen uses with the input a result feeds", async () => {
    const sent: Record<string, unknown>[] = [];
    show({
      links_read: () => view(),
      links_confirm: (body) => {
        sent.push(body as Record<string, unknown>);
        return {};
      },
    });
    await screen.findByLabelText("Use of booked of b");
    select("Use of booked of b", "invoice");
    select("Use of paid of b", "used");
    click(/^Declare these links for summary version 2/);
    await screen.findByText("The links of summary version 2 were declared.");
    expect(sent[0]?.["states_no_links"]).toBe(false);
    expect(sent[0]?.["uses"]).toEqual([
      { source_scenario_id: "b", output_id: "booked", kind: "RESULT", meaning: "booked of b", input_id: "invoice" },
      { source_scenario_id: "b", output_id: "paid", kind: "EVENT", meaning: "paid of b", input_id: null },
    ]);
  });

  it("shows a suggestion and takes it into the choice, which a person still declares", async () => {
    const sent: Record<string, unknown>[] = [];
    const link = { source_scenario_id: "b", output_id: "booked", kind: "RESULT", meaning: "booked of b" };
    show({
      links_read: () => view(),
      links_propose: () => proposed([{ ...link, input_id: "invoice" }]),
      links_confirm: (body) => {
        sent.push(body as Record<string, unknown>);
        return {};
      },
    });
    await screen.findByText(/booked of b \(Result\): booked of b/);
    click("Take the suggestion: booked of b");
    expect((screen.getByLabelText("Use of booked of b") as HTMLSelectElement).value).toBe("invoice");
    expect(sent).toEqual([]);
    click(/^Declare these links for summary version 2/);
    await screen.findByText("The links of summary version 2 were declared.");
    expect(sent[0]?.["uses"]).toEqual([{ ...link, input_id: "invoice" }]);
  });

  it("lets a person name the scenarios a refused change breaks", async () => {
    const sent: Record<string, unknown>[] = [];
    show({
      links_read: () => view(),
      links_confirm: (body) => {
        sent.push(body as Record<string, unknown>);
        if (sent.length === 1) {
          return refuse("sfx.links.breaks_dependents", "this change affects b", 409);
        }
        return {};
      },
    });
    await screen.findByRole("button", { name: /^State that there are no links/ });
    click(/^State that there are no links/);
    await screen.findByRole("alert");
    type(/^Scenarios whose links this change breaks/, "b, c");
    click(/^State that there are no links/);
    await screen.findByText("The links of summary version 2 were declared.");
    expect(sent[1]?.["accepted_dependents"]).toEqual(["b", "c"]);
  });

  it("shows a refused read and a scenario without a stored summary", async () => {
    show({ links_read: () => refuse("sfx.links.source_unreadable", "unreadable", 409) });
    await screen.findByRole("alert");
    cleanup();
    show({ links_read: () => view({ specification_ref: null }) });
    await screen.findByText(/no stored summary yet/);
  });
});
