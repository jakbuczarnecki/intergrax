import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Schemas } from "../shared/api";
import { approvedDesign } from "../buildPath.fixtures";
import {
  button,
  click,
  digest,
  installDom,
  recordedRun,
  refuse,
  renderSignedIn,
  type,
  typeRunIds,
  type Handlers,
} from "../testHarness";
import { FILE_LIMIT, readCases } from "./Evaluate";
import { Test } from "./Test";

installDom();

const mission = {
  mission_id: "mission-1",
  goal_digest: digest("2"),
  execution_mode: "MANUAL",
  phase: "GOAL_LOCKED",
  candidate_phase: null,
  created_at: "2026-01-02T03:04:05.000000Z",
  updated_at: "2026-01-02T03:04:05.000000Z",
  blueprint_version: null,
  champion_candidate_id: null,
  job_id: null,
} as Schemas["MissionSummary"];

const missions = (...items: Schemas["MissionSummary"][]) => ({
  list_missions: () => ({ scenario_id: "REF-1", missions: items, next_after_id: null }),
});

const jobs = (extra: Handlers = {}): Handlers => ({
  ...approvedDesign(true, extra),
  list_artifacts: () => ({
    scenario_id: "REF-1",
    artifacts: ["lifecycle", "blueprint", "specification", "test-plan", "engineering-job:job-1"].map((part) => ({
      artifact_id: `sfx:REF-1:${part}`,
      kind: part.split(":")[0] as string,
      latest_version: 1,
    })),
    next_after_artifact_id: null,
  }),
});

function stateCases() {
  for (const [title, kind] of [
    ["Main case", "POSITIVE"],
    ["Refused case", "NEGATIVE"],
  ] as const) {
    type(`${title}: kind of case`, kind);
    type(`${title}: what happens`, "An invoice");
    type(`${title}: what must come out`, "Routed");
  }
}

describe("Locking the mission", () => {
  it("locks the cases only after a confirmation and sends the plan the same ones", async () => {
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, {
      ...approvedDesign(false, { plan_tests: () => ({}), store_mission: () => ({}) }),
    });
    await screen.findByRole("heading", { name: "Lock the mission" });
    stateCases();
    type("How the work is led", "MANUAL");
    click("Lock the mission");
    expect(calls.some((call) => call.operation === "store_mission")).toBe(false);
    expect(screen.getByText(/cannot be changed afterwards. Save the file of the cases first/)).toBeTruthy();
    fireEvent.click(screen.getByRole("checkbox"));
    click("Lock goal and cases");
    await screen.findByRole("button", { name: /^Make the test plan/ });
    await waitFor(() => expect(calls.some((call) => call.operation === "store_mission")).toBe(true));
    await screen.findByText("You already sent the cases; the same ones are sent again.");
    click("Make the test plan");
    await waitFor(() => expect(calls.some((call) => call.operation === "plan_tests")).toBe(true));
    const locked = calls.find((call) => call.operation === "store_mission")?.body as Record<string, unknown>;
    const planned = calls.find((call) => call.operation === "plan_tests")?.body as { planning: Record<string, unknown> };
    expect(locked.execution_mode).toBe("MANUAL");
    expect(planned.planning.acceptance_truth).toEqual(locked.acceptance_truth);
  });

  const lock = () => {
    click("Lock the mission");
    fireEvent.click(screen.getByRole("checkbox"));
    click("Lock goal and cases");
  };
  const sentLocks = (calls: { operation: string; body: Record<string, unknown> }[]) =>
    calls.filter((call) => call.operation === "store_mission").map((call) => call.body);

  it("names the same mission for the same cases and a new one for changed cases", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-01-02T03:04:05Z"));
    const calls = renderSignedIn(
      <Test scenarioId="REF-1" />,
      approvedDesign(true, { store_mission: () => refuse("sfx.port.unavailable", "Not reachable.", 503) }),
    );
    await screen.findByRole("heading", { name: "Lock the mission" });
    stateCases();
    type("How the work is led", "MANUAL");
    for (const count of [1, 2, 3]) {
      if (count === 3) {
        type("Main case: what must come out", "Sent to a person");
      }
      lock();
      await waitFor(() => expect(sentLocks(calls)).toHaveLength(count));
      await screen.findByRole("alert");
      vi.setSystemTime(new Date(`2026-01-02T03:1${count}:00Z`));
    }
    vi.useRealTimers();

    const [first, again, changed] = sentLocks(calls);
    expect(again).toEqual(first);
    expect(changed?.["mission_id"]).not.toBe(first?.["mission_id"]);
  });

  it("never says that changed cases are locked when an earlier lock was recorded", async () => {
    let recorded: Record<string, unknown> | undefined;
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, {
      ...approvedDesign(true, {
        store_mission: (body) => {
          recorded = body;
          return refuse("sfx.port.unavailable", "Not reachable.", 503);
        },
        plan_tests: () => ({}),
      }),
      list_missions: () => ({
        scenario_id: "REF-1",
        missions: recorded ? [{ ...mission, mission_id: recorded["mission_id"] }] : [],
        next_after_id: null,
      }),
    });
    await screen.findByRole("heading", { name: "Lock the mission" });
    stateCases();
    type("How the work is led", "MANUAL");
    lock();
    await screen.findByRole("alert");
    type("Main case: what must come out", "Sent to a person");
    lock();

    expect(await screen.findByText(/had already locked the mission, with the cases you sent then/)).toBeTruthy();
    expect(sentLocks(calls)).toHaveLength(1);
    expect(await screen.findByText(/The mission is locked: its goal/)).toBeTruthy();
    expect(screen.getByText("You already sent the cases; the same ones are sent again.")).toBeTruthy();
  });

  it("saves the cases as a file made in the browser, without a request", async () => {
    const blobs: Blob[] = [];
    URL.createObjectURL = vi.fn((blob: Blob) => (blobs.push(blob), "blob:cases"));
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, approvedDesign(true));
    await screen.findByRole("heading", { name: "Lock the mission" });
    stateCases();
    const before = calls.length;
    click("Save the acceptance cases as a file");

    expect(calls.length).toBe(before);
    const saved = await new Promise<string>((done) => {
      const reader = new FileReader();
      reader.onload = () => done(reader.result as string);
      reader.readAsText(blobs[0] as Blob);
    });
    expect(JSON.parse(saved)).toMatchObject({ criteria: [{ criterion_id: "AC-1" }] });
  });

  it("says the mission is locked and offers no second lock", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, { ...approvedDesign(true), ...missions(mission) });

    expect(await screen.findByText(/The mission is locked/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Lock the mission/ })).toBeNull();
  });
});

describe("Recording the iteration", () => {
  it("names the attempt for the chosen mission and delivered job", async () => {
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, {
      ...jobs({ record_iteration: () => ({}) }),
      ...missions(mission),
    });
    await screen.findByLabelText("Name of the new attempt");
    click("Record the iteration");

    expect(await screen.findByText("The iteration is recorded.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "record_iteration")?.body).toMatchObject({
      mission_id: "mission-1",
      job_id: "job-1",
      candidate_id: "candidate-1",
      improvement_hypothesis: null,
    });
  });

  it("is disabled until a mission is locked", async () => {
    renderSignedIn(<Test scenarioId="REF-1" />, jobs());

    expect((await screen.findAllByText("Lock the mission first.")).length).toBeGreaterThan(0);
    expect(button("Record the iteration").getAttribute("aria-disabled")).toBe("true");
  });
});

const truth = { specification_ref: { canonical_digest: digest("2") }, criteria: [] };

const casesFile = (content: string) => {
  const file = new File([content], "cases.json", { type: "application/json" });
  // jsdom has no File.text; browsers do.
  Object.assign(file, { text: async () => content });
  return file;
};

describe("Evaluating a recorded run", () => {
  const host = (extra: Handlers) => ({
    ...jobs(extra),
    list_sandbox_runs: () => ({
      scenario_id: "REF-1",
      runs: [recordedRun({ run_id: "run-1", job_id: "job-1", evaluations: [] })],
      unfinished: [],
      next_after_id: null,
    }),
  });
  const choose = async (content: string) => {
    await screen.findByLabelText("File of the acceptance cases");
    typeRunIds();
    fireEvent.change(screen.getByLabelText("File of the acceptance cases"), {
      target: { files: [casesFile(content)] },
    });
  };

  it("sends the cases of the chosen file for the chosen run", async () => {
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, host({ evaluate_run: () => ({ overall: "PASS", criteria: [] }) }));
    await choose(JSON.stringify(truth));
    await waitFor(() => expect(button("Evaluate this run").getAttribute("aria-disabled")).not.toBe("true"));
    click("Evaluate this run");

    expect(await screen.findByText("The run is evaluated.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "evaluate_run")?.body).toMatchObject({
      job_id: "job-1",
      run_id: "run-1",
      mission_id: "mission-1",
      candidate_id: "candidate-1",
      acceptance_truth: truth,
    });
  });

  it("says in plain words that the cases are not the locked ones", async () => {
    renderSignedIn(
      <Test scenarioId="REF-1" />,
      host({ evaluate_run: () => refuse("sfx.policy.acceptance_suite_mismatch", "not the suite", 409) }),
    );
    await choose(JSON.stringify(truth));
    await waitFor(() => expect(button("Evaluate this run").getAttribute("aria-disabled")).not.toBe("true"));
    click("Evaluate this run");

    expect(await screen.findByText(/These are not the acceptance cases this mission locked/)).toBeTruthy();
  });

  it("refuses a file that is not such a document, before any request", async () => {
    const calls = renderSignedIn(<Test scenarioId="REF-1" />, host({}));
    await choose('{"name":"x"}');

    expect(await screen.findByText(/not a saved acceptance cases document/)).toBeTruthy();
    expect(button("Evaluate this run").getAttribute("aria-disabled")).toBe("true");
    expect(calls.some((call) => call.operation === "evaluate_run")).toBe(false);
    expect(await readCases(new File(["x".repeat(FILE_LIMIT + 1)], "big.json"))).toMatch(/too large/);
  });
});
