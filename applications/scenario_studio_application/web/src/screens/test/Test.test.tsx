import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../shared/api";
import { click, digest, installDom, renderSignedIn, store, typeRunIds } from "../testHarness";
import { Test } from "./Test";

installDom();

const plan = {
  artifact_id: "sfx:REF-1:test-plan",
  canonical_digest: digest("5"),
  schema_version: "sfx.scenario_test_plan.v1",
  version: 1,
  test_cases: [
    { test_id: "T1", kind: "POSITIVE", description: "A normal invoice", expected_outcome: "Routed" },
    { test_id: "T2", kind: "NEGATIVE", description: "A changed bank account", expected_outcome: "Sent to a person" },
  ],
} as Schemas["ScenarioTestPlan"];

const verdict: Schemas["ScenarioEvaluationVerdict"] = {
  ...({} as Schemas["ScenarioEvaluationVerdict"]),
  overall: "FAIL",
  criteria: [
    { criterion_id: "AC-1", result: "PASS", evidence_refs: [] },
    { criterion_id: "AC-2", result: "FAIL", evidence_refs: [] },
  ],
};

const run = {
  run_id: "run-1",
  code_verdict: "PASSED",
  blocked_reason: null,
  result_label: null,
  observations: [{ case_id: "T1", status: "COMPLETED", failure: null, finding: null, evidence_refs: [] }],
} as unknown as Schemas["SandboxRunResult"];

const records = { "sfx:REF-1:test-plan": plan, "sfx:REF-1:engineering-job:job-1": {} };

describe("Sandbox tests", () => {
  it("says not tested and offers no success before a run", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, store(records));

    expect(await screen.findByText("Not tested yet.")).toBeTruthy();
    expect(screen.getByText(/nothing here counts as a success/)).toBeTruthy();
    expect(screen.getByText("A changed bank account")).toBeTruthy();
  });

  it("says there is no test plan", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, store({}));

    expect(await screen.findByRole("heading", { name: "No test plan yet" })).toBeTruthy();
  });

  it("never presents a failed business result as a success", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      run_sandbox: () => run,
      show_verdict: () => verdict,
    });
    await screen.findByText("Not tested yet.");
    typeRunIds();

    click("Run sandbox tests");
    expect(await screen.findByText("Technical: the code run passed")).toBeTruthy();
    expect(screen.getByText("No result in this run")).toBeTruthy();
    click("Read the business result");

    expect((await screen.findByRole("alert")).textContent).toContain("This run is not a success");
    const rows = screen.getAllByRole("row").map((row) => row.textContent);
    expect(rows.findIndex((text) => text?.startsWith("AC-2"))).toBeLessThan(
      rows.findIndex((text) => text?.startsWith("AC-1")),
    );
    expect(screen.queryByText(/all exceptions/i)).toBeNull();
    expect(document.querySelectorAll(".tone-ok .chip, .chip.tone-ok")).toHaveLength(1);
  });
});
