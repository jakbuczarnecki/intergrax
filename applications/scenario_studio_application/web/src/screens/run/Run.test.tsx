import { screen } from "@testing-library/react";
import { describe, expect, it, afterEach, beforeEach, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import type { Schemas } from "../shared/api";
import { artifact, click, digest, installDom, recordedRun, refuse, renderSignedIn, store, type, typeRunIds } from "../testHarness";
import { Run } from "./Run";
import { shownCodes } from "../shared/testing/codes";

installDom();

const blueprint = {
  artifact_id: "sfx:REF-1:blueprint",
  canonical_digest: digest("6"),
  schema_version: "sfx.scenario_blueprint.v1",
  version: 1,
} as Schemas["ScenarioBlueprint"];

const report = (evidence_refs: string[]) =>
  ({
    artifact_id: "sfx:REF-1:run-report",
    canonical_digest: digest("7"),
    version: 1,
    outcome: "SUCCEEDED",
    started_at: "2026-01-02T03:04:05.000000Z",
    finished_at: "2026-01-02T03:05:05.000000Z",
    measurements: {
      cost_minor_units: null,
      currency: null,
      tokens_total: 1234,
      latency_p50_ms: null,
      latency_p95_ms: null,
      throughput_per_minute: null,
    },
    evidence_refs,
    test_results: [],
    package: { package_id: "pkg", package_version: "1.0.0", package_checksum: digest("8") },
  }) as unknown as Schemas["ScenarioRunReport"];

const reads = store({ "sfx:REF-1:blueprint": blueprint });

async function show() {
  typeRunIds();
  click("Make and show the run report");
}

describe("Run results", () => {
  it("shows no number before a report is loaded", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, reads);

    expect(await screen.findByText("No run report is loaded.")).toBeTruthy();
  });

  it("does not show a number that has no evidence", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, { ...reads, run_report: () => report([]) });
    await screen.findByText("No run report is loaded.");

    await show();

    expect(await screen.findByText("No evidence - not shown")).toBeTruthy();
    expect(screen.queryByText("1234")).toBeNull();
  });

  it("takes the run and its evaluation from a list, without a typed ID", async () => {
    const calls = renderSignedIn(<Run scenarioId="REF-1" />, {
      ...reads,
      list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [recordedRun()], unfinished: [], next_after_id: null }),
      run_report: () => report(["sandbox-run:run-7"]),
    });
    await screen.findByRole("option", { name: /2026-01-02 03:05:05 UTC, code run passed/ });

    type("Sandbox run", "run-7");
    click("Make and show the run report");

    expect(await screen.findByText("1234")).toBeTruthy();
    expect(calls.find((call) => call.operation === "run_report")?.body).toMatchObject({
      run_id: "run-7",
      mission_id: "mission-7",
      candidate_id: "candidate-7",
    });
  });

  it("hides a report as soon as another run is chosen and shows it again for its own run", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, { ...reads, run_report: () => report(["sandbox-run:run-1"]) });
    await screen.findByText("No run report is loaded.");
    await show();
    await screen.findByText("1234");
    expect(screen.getByText(/^The run report of run/).textContent).toContain("run-1, attempt candidate-1, mission mission-1");

    type("Run ID", "run-2");

    expect(screen.queryByText("1234")).toBeNull();
    expect(screen.getByText(/The run report read before belongs to run/).textContent).toContain("run-1");
    expect(screen.getByText("No run report is loaded.")).toBeTruthy();
    type("Run ID", "run-1");
    expect(screen.getByText("1234")).toBeTruthy();
  });

  it("asks for the candidate when no evaluation of the run is recorded", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, {
      ...reads,
      list_sandbox_runs: () => ({
        scenario_id: "REF-1",
        runs: [recordedRun({ evaluations: [] })],
        next_after_id: null,
      }),
    });
    await screen.findByRole("option", { name: /code run passed/ });

    type("Sandbox run", "run-7");

    expect(await screen.findByText(/No mission is recorded for this scenario/)).toBeTruthy();
  });

  it.each([
    [null, "This run was executed on the Studio host, not in a platform sandbox."],
    [
      { provider_id: "e2b", isolation_tier: "cloud" as const },
      "This run was executed in the platform sandbox e2b (cloud), which attested that outgoing network traffic is denied.",
    ],
  ])("says where the chosen run was executed: %o", async (isolation, text) => {
    renderSignedIn(<Run scenarioId="REF-1" />, {
      ...reads,
      list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [recordedRun({ isolation })], unfinished: [], next_after_id: null }),
    });
    await screen.findByRole("option", { name: /code run passed/ });
    type("Sandbox run", "run-7");
    expect(await screen.findByText(text)).toBeTruthy();
  });

  it("says who owns the read of a platform event", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, { ...reads, run_report: () => report(["intergrax-run:run_1"]) });
    await screen.findByText("No run report is loaded.");
    await show();
    await screen.findByText("1234");

    click("Evidence 1 of 1 for this run");

    expect(await screen.findByText(/runtime event store has no operation that reads its content/)).toBeTruthy();
  });

  it("folds a long list of evidence and keeps a short one open", async () => {
    const many = Array.from({ length: 6 }, (_, index) => `intergrax-run:run_${index}`);
    renderSignedIn(<Run scenarioId="REF-1" />, { ...reads, run_report: () => report(many) });
    await screen.findByText("No run report is loaded.");
    await show();

    const summary = await screen.findByText("6 evidence links for this run");
    expect(summary.closest("details")?.open).toBe(false);
    expect(screen.getByText(/Started 2026-01-02 03:04 UTC, finished 2026-01-02 03:05 UTC/)).toBeTruthy();
  });

  it.each([false, true])("opens the evidence of a link as text; outputs left out: %s", async (omitted) => {
    renderSignedIn(<Run scenarioId="REF-1" />, {
      ...reads,
      run_report: () => report(["sandbox-run:run-1"]),
      read_evidence: () => ({
        scenario_id: "REF-1",
        evidence_ref: "sandbox-run:run-1",
        content_digest: digest("c"),
        media_type: "application/json",
        text_untrusted: "<b>recorded</b>",
        outputs_omitted: omitted,
      }),
    });
    await screen.findByText("No run report is loaded.");
    await show();
    expect(await screen.findByText("1234")).toBeTruthy();

    expect(screen.queryByText(/evidence links for this run/)).toBeNull();
    click("Evidence 1 of 1 for this run");

    expect(await screen.findByText("<b>recorded</b>")).toBeTruthy();
    expect(Boolean(screen.queryByText(/outputs of the tested package are left out/))).toBe(omitted);
  });

  it("shows the refusal of the report", async () => {
    renderSignedIn(<Run scenarioId="REF-1" />, {
      ...reads,
      run_report: () => refuse("sfx.reporting.unknown_run", "There is no such run.", 404),
    });
    await screen.findByText("No run report is loaded.");

    await show();

    expect(await screen.findByText("There is no such run.")).toBeTruthy();
  });
});

describe("Run results of an older run", () => {
  const plan = (version: number, description: string) =>
    ({ test_cases: [{ test_id: "T1", description }], version }) as unknown as Schemas["ScenarioTestPlan"];
  const planRef = (version: number) => ({
    artifact_id: "sfx:REF-1:test-plan",
    version,
    schema_id: "sfx.scenario_test_plan.v1",
    canonical_digest: digest("5"),
  });

  it("names its cases from the plan version it executed, not from a newer plan", async () => {
    const reading = store({ "sfx:REF-1:blueprint": blueprint, "sfx:REF-1:test-plan": plan(2, "A newer case") });
    renderSignedIn(<Run scenarioId="REF-1" />, {
      ...reading,
      list_artifacts: () => ({
        scenario_id: "REF-1",
        artifacts: [artifact("blueprint"), artifact("test-plan", 2)],
        next_after_artifact_id: null,
      }),
      read_version: (body) =>
        body.artifact_id === "sfx:REF-1:test-plan" && body.version === 1
          ? plan(1, "The case that ran")
          : reading.read_version?.(body),
      list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [recordedRun()], unfinished: [], next_after_id: null }),
      read_evidence: () => ({ text_untrusted: JSON.stringify({ run: { test_plan_ref: planRef(1) } }) }),
      run_report: () => ({
        ...report(["sandbox-run:run-7"]),
        test_results: [{ test_id: "T1", status: "PASS", evidence_ref: null, failure: null }],
      }),
    });
    await screen.findByRole("option", { name: /code run passed/ });

    type("Sandbox run", "run-7");
    click("Make and show the run report");

    expect(await screen.findByText(/The case that ran/)).toBeTruthy();
    expect(screen.queryByText(/A newer case/)).toBeNull();
  });
});

describe("Run results with the values the service writes", () => {
  it("shows none of them as a code", async () => {
    const real = {
      ...report(["sandbox-run:run-1"]),
      outcome: "INSUFFICIENT_EVIDENCE",
      test_results: [{ test_id: "T1", result: "INSUFFICIENT_EVIDENCE", evidence_ref: "evaluation:T1" }],
    };
    renderSignedIn(<Run scenarioId="REF-1" />, { ...reads, run_report: () => real });
    await screen.findByText("No run report is loaded.");

    await show();
    await screen.findByText("1234");

    expect(shownCodes()).toEqual([]);
  });
});

describe("Run results in Polish", () => {
  beforeEach(() => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  const polish = (handlers: Parameters<typeof renderSignedIn>[1]) =>
    renderSignedIn(
      <LanguageProvider>
        <Run scenarioId="REF-1" />
      </LanguageProvider>,
      handlers,
    );

  async function make() {
    await screen.findByText("Nie wczytano raportu z uruchomienia.");
    type("Identyfikator misji", "mission-1");
    type("Identyfikator kandydata", "candidate-1");
    type("Identyfikator uruchomienia", "run-1");
    click("Utwórz i pokaż raport z uruchomienia");
  }

  it("makes the report and shows its measurements", async () => {
    polish({ ...reads, run_report: () => report(["sandbox-run:run-1"]) });

    await make();

    expect(await screen.findByText("Tokeny modelu")).toBeTruthy();
    expect(screen.getByText("1234")).toBeTruthy();
    expect(screen.getAllByText("nie zmierzono").length).toBeGreaterThan(0);
  });

  it("shows why the report was refused", async () => {
    polish({ ...reads, run_report: () => refuse("sfx.policy.not_permitted", "You may not report.", 403) });

    await make();

    expect(await screen.findByText("You may not report.")).toBeTruthy();
    expect(screen.getByText("Nie wczytano raportu z uruchomienia.")).toBeTruthy();
  });
});
