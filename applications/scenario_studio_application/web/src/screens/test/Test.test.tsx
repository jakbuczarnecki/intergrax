import { screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi, afterEach, beforeEach } from "vitest";
import { LanguageProvider } from "../../language/context";
import { Button } from "../../components/Button";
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
  specification,
  store,
  type,
  typeRunIds,
  type Handlers,
} from "../testHarness";
import { approvedDesign, caller } from "../buildPath.fixtures";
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
  test_plan_ref: {
    schema_id: "sfx.scenario_test_plan.v1",
    artifact_id: "sfx:REF-1:test-plan",
    version: 1,
    canonical_digest: digest("5"),
  },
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
      unfinished: [{ run_id: "run-9", job_id: "job-2", job_ids: ["job-1", "job-2"], started_at: "2026-12-29T10:15:30.000000Z", state }],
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
    expect(await screen.findByText("No result in this run")).toBeTruthy();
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

describe("A run made from an older design", () => {
  const summaryOf = (version: number, statement: string) =>
    specification({ version, acceptance_criteria: [{ criterion_id: "AC-1", statement }] as never });
  const reads = (blueprint_version: number | null) => ({
    ...store({ ...records, "sfx:REF-1:blueprint": {}, "sfx:REF-1:specification": {} }),
    read_version: (body: Record<string, unknown>) => {
      switch (body["artifact_id"]) {
        case "sfx:REF-1:blueprint":
          return { specification_ref: { artifact_id: "sfx:REF-1:specification", version: body["version"] } };
        case "sfx:REF-1:specification":
          return body["version"] === 2 ? summaryOf(2, "Words of the run") : summaryOf(3, "Newest words");
        default:
          return body["version"] === 4 ? { ...plan, version: 4, test_cases: [{ ...plan.test_cases[0], description: "The case it ran" }] } : plan;
      }
    },
    list_sandbox_runs: () => ({
      scenario_id: "REF-1",
      runs: [recordedRun({ run_id: "run-1", blueprint_version })],
      unfinished: [],
      next_after_id: null,
    }),
    show_verdict: () => verdict,
  });

  it("names the criteria in the words that run was judged by", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, reads(2));
    await screen.findByRole("option", { name: /code run passed/ });
    typeRunIds();
    click("Read the business result");

    expect(await screen.findByText(/Words of the run/)).toBeTruthy();
    expect(screen.queryByText(/Newest words/)).toBeNull();
    expect(screen.getByText(/Not named in the summary/)).toBeTruthy();
  });

  it("gives no words when the design of the run is not recorded", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, reads(null));
    await screen.findByRole("option", { name: /code run passed/ });
    typeRunIds();
    click("Read the business result");

    expect(await screen.findByText(/The design version of this run is not recorded/)).toBeTruthy();
    expect(screen.getAllByText(/Words not shown/)).toHaveLength(2);
    expect(screen.queryByText(/Newest words/)).toBeNull();
  });

  it("shows the cases of the plan the run executed", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, {
      ...reads(2),
      list_sandbox_runs: store(records).list_sandbox_runs,
      run_sandbox: () => ({ ...run, test_plan_ref: { ...run.test_plan_ref, version: 4 } }),
    } as Handlers);
    await screen.findByText("Not tested yet.");

    click("Run sandbox tests");

    expect(await screen.findByText("1 case results for 1 planned cases.")).toBeTruthy();
    expect(screen.queryByText("No result in this run")).toBeNull();
  });
});

describe("The business result of another run", () => {
  it("is not shown when its answer comes after the choice was changed", async () => {
    let answer: (value: unknown) => void = () => {};
    renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      show_verdict: () => new Promise((done) => (answer = done)),
    });
    await screen.findByText("Not tested yet.");
    typeRunIds();
    click("Read the business result");
    await screen.findByRole("button", { name: /^Read the business result/ });

    type("Run ID", "run-2");
    answer({ ...verdict, overall: "PASS" });

    expect(await screen.findByText("Evaluation record read.")).toBeTruthy();
    expect(screen.queryByText("Business result: passed")).toBeNull();
    expect(screen.getByText(/The business result read before belongs to run/).textContent).toContain("run-1");
    expect(screen.getByText(/nothing here counts as a success/)).toBeTruthy();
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

describe("A run whose first answer was lost", () => {
  it("shows the recorded run of that ID instead of refusing it for ever", async () => {
    let listed = false;
    // A newer job delivered the same package, so the run names both.
    const recorded = recordedRun({ run_id: "run-again", job_id: "job-2", job_ids: ["job-1", "job-2"] });
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      // As the service does: a run record is read as evidence, not as a version.
      read_version: (body) =>
        String(body.artifact_id).endsWith(":sandbox-run")
          ? refuse("sfx.request.invalid", "This kind is not read by version.", 422)
          : store(records).read_version?.(body),
      read_evidence: () => ({ text_untrusted: JSON.stringify({ run }), outputs_omitted: true }),
      list_sandbox_runs: () => ({
        scenario_id: "REF-1",
        runs: listed ? [recorded] : [],
        unfinished: [],
        next_after_id: null,
      }),
      run_sandbox: () => {
        listed = true;
        return refuse("sfx.execution.run_recorded", "This run is already recorded.", 409);
      },
    });
    await screen.findByText("Not tested yet.");
    type("ID of the new run", "run-again");

    click("Run sandbox tests");

    expect(await screen.findByText("This run was already recorded. Its result is shown below.")).toBeTruthy();
    expect(screen.getByText(/the outputs of the tested package are left out/)).toBeTruthy();
    expect((screen.getByLabelText("ID of the new run") as HTMLInputElement).value).not.toBe("run-again");
    expect(calls.filter((call) => call.operation === "run_sandbox")).toHaveLength(1);
    expect(calls.find((call) => call.operation === "read_evidence")?.body.evidence_ref).toBe(recorded.evidence_ref);
  });
});

describe("A run ID already used by another build job", () => {
  it("does not show the run of that job as this one", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, {
      ...store(records),
      list_sandbox_runs: () => ({
        scenario_id: "REF-1",
        runs: [recordedRun({ run_id: "run-again", job_id: "job-0", job_ids: ["job-0"] })],
        unfinished: [],
        next_after_id: null,
      }),
      run_sandbox: () => refuse("sfx.execution.run_recorded", "This run is already recorded.", 409),
    });
    await screen.findByRole("option", { name: /code run passed/ });
    type("ID of the new run", "run-again");

    click("Run sandbox tests");

    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.queryByText(/^Technical result of run/)).toBeNull();
    expect(screen.queryByText(/This run was already recorded/)).toBeNull();
  });
});

describe("Making the test plan of an approved design", () => {
  it("sends the cases the person wrote, and asks for one that must be refused", async () => {
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, approvedDesign(false, { plan_tests: () => ({}) }));
    await screen.findByRole("heading", { name: "Make the test plan" });
    type("Main case: kind of case", "POSITIVE");
    type("Main case: what happens", "A normal invoice");
    type("Main case: what must come out", "Routed");
    expect(screen.getByText("Add at least one case that must be refused.")).toBeTruthy();
    type("Refused case: kind of case", "NEGATIVE");
    type("Refused case: what happens", "A changed bank account");
    type("Refused case: what must come out", "Sent to a person");

    click("Make the test plan");

    expect(await screen.findByText("The test plan is recorded.")).toBeTruthy();
    const body = calls.find((call) => call.operation === "plan_tests")?.body;
    expect(body).toMatchObject({ approval_ref: "bind-1", planning: { created_by: caller, version: 1 } });
    expect(JSON.stringify(body)).toContain('"case_id":"refused","kind":"NEGATIVE"');
  });

  it("asks for the rest of a refused case that names only its input", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, approvedDesign(false));
    await screen.findByRole("heading", { name: "Make the test plan" });
    type("Main case: kind of case", "NEGATIVE");
    type("Main case: what happens", "A changed bank account");
    type("Main case: what must come out", "Sent to a person");
    expect(screen.queryByText(/every refused case you started/)).toBeNull();
    type("Refused case: released input it uses (optional)", "fixture-1");
    expect(screen.getAllByText(/every refused case you started/).length).toBeGreaterThan(0);
  });

  it("keeps the cases closed when the person leaves and returns while they are being sent", async () => {
    let finish = () => {};
    const planned = new Promise<void>((resolve) => (finish = resolve));
    function Screen() {
      const [away, setAway] = useState(false);
      return (
        <>
          <Button onClick={() => setAway(!away)}>Leave or return</Button>
          {away ? null : <Test scenarioId="REF-1" />}
        </>
      );
    }
    const calls = renderSignedIn(<Screen />, approvedDesign(false, { plan_tests: () => planned.then(() => ({})) }));
    const leavingIsSafe = () => window.dispatchEvent(new Event("beforeunload", { cancelable: true }));
    await screen.findByRole("heading", { name: "Make the test plan" });
    type("Main case: kind of case", "NEGATIVE");
    type("Main case: what happens", "A changed bank account");
    type("Main case: what must come out", "Sent to a person");
    click("Make the test plan");
    await waitFor(() => expect(calls.some((call) => call.operation === "plan_tests")).toBe(true));
    click("Leave or return");
    click("Leave or return");

    const field = await screen.findByLabelText("Main case: what happens");
    expect(field.closest("fieldset:disabled")).not.toBeNull();
    expect(screen.getByText(/These cases are being sent/)).toBeTruthy();
    expect(leavingIsSafe()).toBe(false);
    const reads = calls.filter((call) => call.operation === "list_missions").length;
    finish();
    expect(await screen.findByText("You already sent the cases; the same ones are sent again.")).toBeTruthy();
    await waitFor(() => expect(leavingIsSafe()).toBe(true));
    await waitFor(() =>
      expect(calls.filter((call) => call.operation === "list_missions").length).toBeGreaterThan(reads),
    );
  });

  it("opens the cases again when the service refused them while the person was away", async () => {
    let finish = () => {};
    const planned = new Promise<void>((resolve) => (finish = resolve));
    function Screen() {
      const [away, setAway] = useState(false);
      return (
        <>
          <Button onClick={() => setAway(!away)}>Leave or return</Button>
          {away ? null : <Test scenarioId="REF-1" />}
        </>
      );
    }
    const refused = () => planned.then(() => refuse("sfx.port.unavailable", "Not reachable.", 503));
    const calls = renderSignedIn(<Screen />, approvedDesign(false, { plan_tests: refused }));
    await screen.findByRole("heading", { name: "Make the test plan" });
    type("Main case: kind of case", "NEGATIVE");
    type("Main case: what happens", "A changed bank account");
    type("Main case: what must come out", "Sent to a person");
    click("Make the test plan");
    await waitFor(() => expect(calls.some((call) => call.operation === "plan_tests")).toBe(true));
    click("Leave or return");
    finish();
    click("Leave or return");

    const field = async () => (await screen.findByLabelText("Main case: what happens")) as HTMLInputElement;
    await waitFor(async () => expect((await field()).closest("fieldset:disabled")).toBeNull());
    expect((await field()).value).toBe("A changed bank account");
  });

  it("takes no further text while the cases are being sent", async () => {
    let finish = () => {};
    const planned = new Promise<void>((resolve) => (finish = resolve));
    renderSignedIn(<Test scenarioId="REF-1" />, approvedDesign(false, { plan_tests: () => planned.then(() => ({})) }));
    await screen.findByRole("heading", { name: "Make the test plan" });
    type("Main case: kind of case", "POSITIVE");
    type("Main case: what happens", "A normal invoice");
    type("Main case: what must come out", "Routed");
    type("Refused case: kind of case", "NEGATIVE");
    type("Refused case: what happens", "A changed bank account");
    type("Refused case: what must come out", "Sent to a person");
    const closed = () => screen.getByLabelText("Main case: what happens").closest("fieldset:disabled");
    expect(closed()).toBeNull();

    click("Make the test plan");

    await waitFor(() => expect(closed()).not.toBeNull());
    finish();
    expect(await screen.findByText("The test plan is recorded.")).toBeTruthy();
  });
});

describe("Sandbox tests in Polish", () => {
  beforeEach(() => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  const polish = (handlers: Handlers) =>
    renderSignedIn(
      <LanguageProvider>
        <Test scenarioId="REF-1" />
      </LanguageProvider>,
      handlers,
    );

  it("shows the plan and says nothing was tested", async () => {
    polish(store(records));

    expect(await screen.findByText("Jeszcze nie przetestowano.")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Uruchomienie testów w sandboxie" })).toBeTruthy();
    expect(screen.getByText("A changed bank account")).toBeTruthy();
    expect(screen.getByText(/^Liczba przypadków: 2\./)).toBeTruthy();
  });

  it("shows why the run was refused", async () => {
    const calls = polish({
      ...store(records),
      run_sandbox: () => refuse("sfx.policy.not_permitted", "You may not run this.", 403),
    });
    await screen.findByText(/^Liczba przypadków: 2\./);

    click("Uruchom testy w sandboxie");

    expect(await screen.findByText("You may not run this.")).toBeTruthy();
    expect(calls.some((call) => call.operation === "run_sandbox")).toBe(true);
  });
});
