import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../language/context";
import { DraftProvider } from "../shared/drafts";
import { ScenarioProvider } from "../shared/scenario";
import { shownCodes } from "../shared/testing/codes";
import { click, digest, installDom, refuse, renderSignedIn, type, type Handlers } from "../testHarness";
import { Results } from "./Results";

installDom();

const receipt = {
  artifact_id: "sfx:beta:result-receipt:r1",
  scenario_id: "beta",
  source_scenario_id: "inv",
  output_id: "matched",
  result_key: "2027-01",
  outcome: "SOURCE_DELETED",
  reason: "The source was closed.",
  steps: [{ run_id: "run-1", step_id: "book", result_version: 1 }],
};

const result = {
  version: 2,
  output_id: "matched",
  result_key: "2027-01",
  state: "PUBLISHED",
  content_digest: digest("c"),
  media_type: "text/csv",
  data_origin: "SYNTHETIC",
  simulated: true,
  proof_level: null,
  withdrawal_reason: null,
};

const receipts = (rows: unknown[]) => () => ({ scenario_id: "inv", receipts: rows, next_after_artifact_id: null });

function show(more: Handlers = {}) {
  return renderSignedIn(
    <LanguageProvider>
      <DraftProvider>
        <ScenarioProvider scenarioId="inv">
          <Results scenarioId="inv" />
        </ScenarioProvider>
      </DraftProvider>
    </LanguageProvider>,
    {
      list_scenarios: () => ({ scenarios: [], next_after_scenario_id: null }),
      list_artifacts: () => ({ artifacts: [], next_after_artifact_id: null }),
      handover_receipts: receipts([]),
      ...more,
    },
  );
}

const sent = (calls: { operation: string; body: unknown }[], operation: string) =>
  calls.find((call) => call.operation === operation)?.body;

function find() {
  type("Output of the scenario", "matched", 1);
  type("Key of the result", "2027-01", 1);
  click("Find the result");
}

describe("results between scenarios", () => {
  it("shows who received what and which steps used it, without codes", async () => {
    show({ handover_receipts: receipts([receipt]) });
    await screen.findByText("The source was closed.");
    expect(screen.getByText("run-1 book")).toBeDefined();
    expect(shownCodes()).toEqual([]);
  });

  it("says when there is no receipt", async () => {
    show();
    await screen.findByText(/No receiver has asked/);
  });

  it("publishes the bytes of the file as a simulated result", async () => {
    const calls = show({ handover_publish: () => ({ version: 1 }) });
    await screen.findByText(/No receiver has asked/);
    type("Output of the scenario", "matched", 0);
    type("Key of the result", "2027-01", 0);
    const file = new File(["a,b"], "out.csv", { type: "text/csv" });
    // jsdom has no File.arrayBuffer; browsers do.
    Object.assign(file, { arrayBuffer: async () => new TextEncoder().encode("a,b").buffer });
    fireEvent.change(screen.getByLabelText("File with the result"), { target: { files: [file] } });
    click("Publish the result");
    await screen.findByText("Version 1 of the result is published.");
    expect(sent(calls, "handover_publish")).toMatchObject({
      output_id: "matched",
      content_base64: "YSxi",
      media_type: "text/csv",
      data_origin: "SYNTHETIC",
      simulated: true,
      replaces_version: null,
    });
  });

  it("does not publish without a file", async () => {
    const calls = show();
    await screen.findByText(/No receiver has asked/);
    type("Output of the scenario", "matched", 0);
    type("Key of the result", "2027-01", 0);
    click("Publish the result");
    expect(sent(calls, "handover_publish")).toBeUndefined();
  });

  it("says when nothing is published under the key", async () => {
    show({ handover_read_result: () => refuse("sfx.persistence.not_found", "x", 404) });
    await screen.findByText(/No receiver has asked/);
    find();
    await screen.findByText(/has no result|No result of this scenario is published/);
  });

  it("withdraws only with a reason and shows who had used the result", async () => {
    const calls = show({
      handover_read_result: () => result,
      handover_withdraw: () => ({
        scenario_id: "inv",
        output_id: "matched",
        result_key: "2027-01",
        dependents: [{ scenario_id: "beta", steps: [{ run_id: "run-1", step_id: "book" }], recorded_effects: [] }],
      }),
    });
    await screen.findByText(/No receiver has asked/);
    find();
    await screen.findByText("Result, version 2");
    click("Withdraw the result");
    expect(screen.queryByRole("dialog")).toBeNull();
    type("Why", "Wrong month.");
    click("Withdraw the result");
    fireEvent.click(screen.getAllByRole("button", { name: /Withdraw the result/ }).at(-1) as HTMLElement);
    await screen.findByText("The result is withdrawn.");
    expect(screen.getByText("no effect recorded")).toBeDefined();
    expect(sent(calls, "handover_withdraw")).toEqual({
      workspace_id: "ws-1",
      scenario_id: "inv",
      output_id: "matched",
      result_key: "2027-01",
      reason: "Wrong month.",
    });
  });

  it("keeps the result shown when the service refuses the withdrawal", async () => {
    show({
      handover_read_result: () => result,
      handover_withdraw: () => refuse("sfx.handover.not_source", "Only the source withdraws.", 403),
    });
    await screen.findByText(/No receiver has asked/);
    find();
    await screen.findByText("Result, version 2");
    type("Why", "Wrong month.");
    click("Withdraw the result");
    fireEvent.click(screen.getAllByRole("button", { name: /Withdraw the result/ }).at(-1) as HTMLElement);
    await screen.findByText(/Only the source withdraws\./);
    expect(screen.getByText("Result, version 2")).toBeDefined();
  });
});
