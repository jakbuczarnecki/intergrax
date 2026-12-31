import { screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Schemas } from "../shared/api";
import {
  click,
  digest,
  installDom,
  recordedRun,
  refuse,
  renderSignedIn,
  rule,
  ruleChecks,
  store,
  type,
  typeRunIds,
} from "../testHarness";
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
    expect(screen.getByText(/^The 2 cases run one after another/)).toBeTruthy();
  });

  const started = (state: "IN_PROGRESS" | "STOPPED") => ({
    list_sandbox_runs: () => ({
      scenario_id: "REF-1",
      runs: [],
      unfinished: [{ run_id: "run-9", job_id: "job-1", started_at: "2026-12-29T10:15:30.000000Z", state }],
      next_after_id: null,
    }),
  });

  it("shows after a reload since when a run goes on and offers no second start", async () => {
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, { ...store(records), ...started("IN_PROGRESS") });

    expect(await screen.findByText(/in progress since 2026-12-29 10:15 UTC/)).toBeTruthy();
    expect(screen.getByText("A run of this package is in progress.")).toBeTruthy();
    click("Run sandbox tests");
    expect(calls.some((call) => call.operation === "run_sandbox")).toBe(false);
  });

  it("never shows a stopped run as finished and lets the tests start again", async () => {
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      ...started("STOPPED"),
      run_sandbox: () => run,
    });

    expect(await screen.findByText(/stopped before it had a result/)).toBeTruthy();
    expect(screen.getByText("Not tested yet.")).toBeTruthy();
    click("Run sandbox tests");
    expect(await screen.findByText("Technical: the code run passed")).toBeTruthy();
    expect(calls.filter((call) => call.operation === "run_sandbox")).toHaveLength(1);
  });

  it("reads the state again when another door has started the run", async () => {
    let list = store(records).list_sandbox_runs;
    renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      list_sandbox_runs: (body) => list?.(body),
      run_sandbox: () => {
        list = started("IN_PROGRESS").list_sandbox_runs;
        return refuse("sfx.execution.run_in_progress", "run run-9 of this package is in progress", 409);
      },
    });
    await screen.findByText("Not tested yet.");

    click("Run sandbox tests");

    expect(await screen.findByText(/in progress since 2026-12-29 10:15 UTC/)).toBeTruthy();
    expect(screen.getByText("A run of this package is in progress.")).toBeTruthy();
  });

  it("says when the server cannot tell whether a run goes on", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [], unfinished: null, next_after_id: null }),
    });

    expect(await screen.findByText(/cannot tell whether a run of this package is in progress/)).toBeTruthy();
  });

  it("says there is no test plan", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, store({}));

    expect(await screen.findByRole("heading", { name: "No test plan yet" })).toBeTruthy();
    expect(screen.queryByText(/run one after another/)).toBeNull();
  });

  it("names the rules a recorded run did not check, apart from the business result", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [recordedRun()], unfinished: [], next_after_id: null }),
      read_rule_checks: () =>
        ruleChecks([
          { rule: rule(), results: [], run_note: "not checked by this run" },
          {
            rule: rule({ requirement_id: "R2", text: "Totals agree", binding_status: "REUSE", capability_id: "cap", test_ids: ["T1"], test_note: null }),
            results: [{ test_id: "T1", observed_status: "COMPLETED", result: null }],
            run_note: null,
          },
        ]),
    });
    await screen.findByRole("option", { name: /code run passed/ });

    type("Sandbox run", "run-7");

    const warning = (await screen.findByText(/not checked by this run\. Nothing in this run/)).parentElement;
    expect(warning?.textContent).toContain("Over 5000 goes to a person - not checked by this run");
    expect(warning?.textContent).not.toContain("Totals agree");
    expect(screen.getByText("nothing carries out this rule yet")).toBeTruthy();
    expect(screen.getByText(/no evaluation judged this case/)).toBeTruthy();
  });

  it("never presents a failed business result as a success", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      run_sandbox: () => run,
      show_verdict: () => verdict,
    });
    await screen.findByText("Not tested yet.");

    click("Run sandbox tests");
    expect(await screen.findByText("Technical: the code run passed")).toBeTruthy();
    expect(screen.getByText("No result in this run")).toBeTruthy();
    // A new run starts without a chosen evaluation, so the ids are typed after it.
    typeRunIds();
    click("Read the business result");

    expect((await screen.findByRole("alert")).textContent).toContain("This run is not a success");
    const rows = screen.getAllByRole("row").map((row) => row.textContent);
    expect(rows.findIndex((text) => text?.includes("(AC-2)"))).toBeLessThan(
      rows.findIndex((text) => text?.includes("(AC-1)")),
    );
    expect(screen.queryByText(/all exceptions/i)).toBeNull();
    expect(document.querySelectorAll(".tone-ok .chip, .chip.tone-ok")).toHaveLength(1);
  });
});

describe("The ID of a new sandbox run", () => {
  it("is the same on a second attempt after a lost answer, although time has passed", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-01-02T03:04:05Z"));
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      run_sandbox: () => refuse("sfx.port.unavailable", "Not reachable.", 503),
    });
    await screen.findByText("Not tested yet.");

    click("Run sandbox tests");
    // Time passes while the answer is awaited, so the next render proposes another ID.
    vi.setSystemTime(new Date("2026-01-02T03:09:05Z"));
    await screen.findByRole("alert");
    click("Run sandbox tests");
    await waitFor(() => expect(calls.filter((call) => call.operation === "run_sandbox")).toHaveLength(2));
    vi.useRealTimers();

    const sent = calls.filter((call) => call.operation === "run_sandbox").map((call) => call.body["run_id"]);
    expect(sent).toEqual(["run-20260102030405", "run-20260102030405"]);
  });
});
