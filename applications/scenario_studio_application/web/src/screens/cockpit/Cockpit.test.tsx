import { useState } from "react";
import { screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, test, vi } from "vitest";
import { LanguageProvider } from "../../language/context";
import { Button } from "../../components/Button";
import type { Schemas } from "../shared/api";
import {
  button,
  click,
  digest,
  installDom,
  lifecycle,
  NEVER,
  recordedRun,
  refuse,
  renderSignedIn,
  specification,
  store,
  type,
  type Handlers,
} from "../testHarness";
import { Cockpit } from "./Cockpit";
import { shownCodes } from "../shared/testing/codes";

installDom();

const person = { actor_kind: "HUMAN", principal_id: "anna" } as const;

const mission = (overrides: Partial<Schemas["MissionSummary"]> = {}): Schemas["MissionSummary"] => ({
  mission_id: "mission-7",
  execution_mode: "MANUAL",
  phase: "ITERATING",
  candidate_phase: "EVALUATED",
  champion_candidate_id: "candidate-7",
  blueprint_version: 1,
  job_id: null,
  goal_digest: digest("2"),
  created_at: "2026-01-02T03:00:00.000000Z",
  updated_at: "2026-01-02T04:00:00.000000Z",
  ...overrides,
});

const candidate = (id: string, job: string | null): Schemas["CandidateSummary"] => ({
  candidate_id: id,
  candidate_revision: 1,
  mission_id: "mission-7",
  phase: "EVALUATED",
  job_id: job,
  blueprint_version: null,
  blueprint_digest: null,
  improvement_hypothesis: null,
  cost_counters: null,
  created_at: "2026-01-02T03:01:00.000000Z",
  updated_at: "2026-01-02T03:02:00.000000Z",
});

const status = (overrides: Partial<Schemas["MissionStatusView"]> = {}): Schemas["MissionStatusView"] => ({
  schema_version: "sfx.mission_status.v1",
  canonical_digest: digest("5"),
  tenant_id: "tenant-1",
  scenario_id: "REF-1",
  mission_id: "mission-7",
  state: "ACTIVE",
  stop_code: null,
  reason: null,
  interventions: [],
  ...overrides,
});

const grant = (overrides: Partial<Schemas["SfxGrantRecord"]> = {}) =>
  ({
    schema_version: "sfx.autonomy_grant_record.v1",
    canonical_digest: digest("8"),
    tenant_id: "tenant-1",
    mission_id: "mission-7",
    scenario_id: "REF-1",
    state: "ACTIVE",
    recorded_at: "2026-01-02T03:00:00.000000Z",
    recorded_by: person,
    expires_at: "2026-01-02T07:00:00.000000Z",
    revoked_at: null,
    revoked_by: null,
    revocation_reason: null,
    envelope: {
      goal_digest: digest("2"),
      max_iterations: 3,
      max_parallel_candidates: 2,
      cost_budget: { currency: "PLN", max_amount: 100 },
      mission_deadline: "2026-01-02T11:00:00.000000Z",
      allowed_effect_classes: ["SANDBOX_RUN"],
    },
    uses: [
      {
        use_id: "use-1",
        candidate_id: "candidate-7",
        iteration_id: "iteration-1",
        effect_class: "SANDBOX_RUN",
        state: "SETTLED",
        reserved_cost: 20,
        measured_cost: 12,
      },
    ],
    ...overrides,
  }) as Schemas["SfxGrantRecord"];

const grantStatus = (overrides: Partial<Schemas["GrantStatus"]> = {}): Schemas["GrantStatus"] => ({
  schema_version: "sfx.autonomy_grant_status.v1",
  canonical_digest: digest("7"),
  tenant_id: "tenant-1",
  scenario_id: "REF-1",
  mission_id: "mission-7",
  envelope_digest: digest("4"),
  at: "2026-01-02T05:00:00.000000Z",
  state: "ACTIVE",
  activated: false,
  consumption_known: true,
  iterations_used: 1,
  cost_charged: 12,
  open_candidates: 0,
  ...overrides,
});

const criteria = [
  { criterion_id: "A1", statement: "Doubtful invoices go to a person", measured_by: "test" },
  { criterion_id: "A2", statement: "Every invoice is answered", measured_by: "test" },
];

const evaluation = {
  cases: [{ test_id: "T1", criterion_id: "A1", result: "FAIL", reason: "outcome_mismatch", kind: "NEGATIVE" }],
};

const declaration = (
  overrides: Partial<Schemas["MetricDeclarationSummary"]> = {},
): Schemas["MetricDeclarationSummary"] => ({
  mission_id: "mission-7",
  declaration_ref: {
    artifact_id: "sfx:REF-1:metric-declaration",
    version: 2,
    schema_id: "sfx.metric_declaration.v1",
    canonical_digest: digest("e"),
  },
  declaration_digest: digest("d"),
  rules: [{ metric: "runtime_ms_p50", direction: "LOWER_IS_BETTER", threshold: 900 }],
  declared_at: "2026-01-02T03:00:00.000000Z",
  declared_by: person,
  confirmed: true,
  ...overrides,
});

const noGrant = () => refuse("sfx.autonomy.no_grant", "the mission has no grant in this scope", 404);

function handlers(overrides: Handlers = {}): Handlers {
  const run = recordedRun();
  return {
    ...store({
      "sfx:REF-1:specification": specification({ acceptance_criteria: criteria }),
      "sfx:REF-1:evaluation-report": evaluation,
    }),
    list_missions: () => ({ scenario_id: "REF-1", missions: [mission()], next_after_id: null }),
    list_candidates: () => ({
      scenario_id: "REF-1",
      candidates: [candidate("candidate-7", "job-7"), candidate("candidate-8", null)],
      next_after_id: null,
    }),
    list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [run], unfinished: [], next_after_id: null }),
    list_versions: () => ({
      scenario_id: "REF-1",
      artifact_id: "sfx:REF-1:specification",
      versions: [
        {
          artifact_ref: {
            artifact_id: "sfx:REF-1:specification",
            version: 1,
            schema_id: "sfx.business_scenario_specification.v1",
            canonical_digest: digest("2"),
          },
          created_at: lifecycle.created_at,
          created_by: person,
          approval_binding_refs: [],
        },
      ],
      next_after_version: null,
    }),
    mission_status: () => status(),
    autonomy_read: () => grant(),
    autonomy_status: () => grantStatus(),
    list_metric_declarations: () => ({ scenario_id: "REF-1", declarations: [declaration()], next_after_id: null }),
    list_comparisons: () => ({ scenario_id: "REF-1", comparisons: [], next_after_id: null }),
    ...overrides,
  };
}

const open = (overrides: Handlers = {}) => renderSignedIn(<Cockpit scenarioId="REF-1" />, handlers(overrides));
const part = (name: string) => screen.findByRole("region", { name });
const loaded = () => screen.findByRole("table", { name: "How success is measured" }, { timeout: 5000 });

/** Fills the reason of one control, asks and confirms. */
function order(name: string, confirm: string) {
  type(`Reason (required): ${name.toLowerCase()}`, "Checked by a person");
  click(name);
  click(confirm);
}

describe("what the page shows", () => {
  test("a running mission: state, mode, goal, limits, criteria and candidates of the server", async () => {
    open();
    await loaded();
    expect(screen.getAllByText("SANDBOX / NOT PRODUCTION").length).toBeGreaterThan(0);
    expect(within(await part("Mission state")).getByText("Active")).toBeTruthy();
    expect(within(await part("Mission state")).getByText(/Goal of this mission/)).toBeTruthy();

    const mode = await part("Working mode");
    expect(within(mode).getByText("Manual").closest("li")?.getAttribute("aria-current")).toBe("true");
    const bounded = within(mode).getByText("Bounded autonomous").closest("li") as HTMLElement;
    expect(bounded.textContent).toMatch(/Disabled.*Off in this release/);

    const limits = await part("Grant and limits");
    expect(within(limits).getByText(/1 of 3/)).toBeTruthy();
    expect(within(limits).getByRole("meter", { name: "Cost" }).getAttribute("value")).toBe("12");
    expect(within(limits).getByText(/autonomous work switched off/)).toBeTruthy();

    const checklist = await part("Acceptance checklist");
    expect(within(checklist).getByText(/the goal this mission is locked to/)).toBeTruthy();
    expect(within(checklist).getByRole("row", { name: /Doubtful invoices/ }).textContent).toContain(
      "Failed: The result differs from the expected one",
    );
    expect(within(checklist).getByRole("row", { name: /Every invoice/ }).textContent).toContain("Not recorded");
  });

  test("a manual mission stays at its goal, and the candidate says how far the work is", async () => {
    open({
      list_missions: () => ({
        scenario_id: "REF-1",
        missions: [mission({ phase: "GOAL_LOCKED", champion_candidate_id: null })],
        next_after_id: null,
      }),
    });
    await loaded();
    const state = await part("Mission state");
    expect(within(state).getByText(/Phase: Goal fixed, last candidate: evaluated\./)).toBeTruthy();
    expect(within(state).getByText(/In this mode the mission stays at "Goal fixed"/)).toBeTruthy();
    expect(state.textContent).not.toContain("GOAL_LOCKED");
  });

  test("a mission without a candidate says so and claims no progress", async () => {
    open({
      list_missions: () => ({
        scenario_id: "REF-1",
        missions: [mission({ phase: "GOAL_LOCKED", champion_candidate_id: null, candidate_phase: null })],
        next_after_id: null,
      }),
    });
    await loaded();
    expect(within(await part("Mission state")).getByText(/Phase: Goal fixed, no candidate yet\./)).toBeTruthy();
  });

  test("the champion is marked, and a cost nobody recorded is not zero", async () => {
    open();
    await loaded();
    const [first, second] = within(screen.getByRole("table", { name: "Candidates of this mission" }))
      .getAllByRole("row")
      .slice(1) as [HTMLElement, HTMLElement];
    expect(first.textContent).toMatch(/Champion.*job-7.*Failed.*Sandbox run: 12 PLN/);
    expect(second.textContent).not.toContain("Champion");
    expect(within(second).getAllByText("Not recorded")).toHaveLength(5);
    expect(second.textContent).not.toMatch(/\b0\b(?!\d)/);
    expect(second.textContent).toMatch(/Run time: not recorded.*Total cost, smallest unit: not recorded/);
  });

  test("a champion the newest comparison ruled out is not shown as a good champion", async () => {
    open({
      list_comparisons: () => ({
        scenario_id: "REF-1",
        comparisons: [
          {
            comparison_id: "comparison-1",
            compared_at: "2026-01-02T04:00:00.000000Z",
            compared_by: person,
            decision: "CHAMPION_KEPT",
          } as Schemas["ComparisonSummary"],
        ],
        next_after_id: null,
      }),
      read_comparison: () => ({
        scenario_id: "REF-1",
        comparison: { candidates: [] },
        report: { findings: [{ candidate_id: "candidate-7", status: "DISQUALIFIED", reasons: [] }] },
      }),
    });
    await loaded();
    const table = screen.getByRole("table", { name: "Candidates of this mission" });
    const chip = within(table).getByText("Champion - ruled out");
    expect(chip.closest(".tone-danger")).toBeTruthy();
    expect(within(table).queryByText("Champion")).toBeNull();
  });

  test("the hypothesis and the counters of the iteration are shown, a missing counter is not zero", async () => {
    open({
      list_candidates: () => ({
        scenario_id: "REF-1",
        candidates: [
          {
            ...candidate("candidate-7", null),
            improvement_hypothesis: "Ask a person about unknown suppliers",
            cost_counters: { runtime_ms_p50: 840 },
          },
        ],
        next_after_id: null,
      }),
    });
    await loaded();
    const table = screen.getByRole("table", { name: "Candidates of this mission" });
    expect(table.textContent).toContain("Ask a person about unknown suppliers");
    expect(table.textContent).toMatch(/Run time: 840 ms.*Total cost, smallest unit: not recorded/);
  });

  test("unmeasured use is not recorded and has no meter", async () => {
    open({ autonomy_status: () => grantStatus({ consumption_known: false, iterations_used: 0, cost_charged: 0 }) });
    const limits = await part("Grant and limits");
    expect(await within(limits).findAllByText(/used so far: not recorded/)).toHaveLength(2);
    expect(within(limits).queryByRole("meter", { name: "Iterations" })).toBeNull();
    expect(within(limits).queryByRole("meter", { name: "Cost" })).toBeNull();
  });

  test("a paused mission says why and since when", async () => {
    open({
      mission_status: () =>
        status({
          state: "PAUSED",
          reason: "Checked by a person",
          interventions: [
            {
              mission_version: 3,
              raised_at: "2026-01-02T04:30:00.000000Z",
              reason_code: "STOP-SCOPE",
              requested_by: "agent-1",
              resolved_at: null,
              resolved_by: null,
              state: "PAUSED",
            },
          ],
        }),
    });
    const state = await part("Mission state");
    expect(await within(state).findAllByText("Paused")).toHaveLength(2);
    expect(within(state).getByText(/Recorded reason: Checked by a person/)).toBeTruthy();
    expect(within(state).getByRole("table", { name: "When the mission was held or ended" }).textContent).toContain(
      "The next step was outside the grantStill in this state",
    );
  });

  test.each(["cost", "scope", "Holiday", "deadline"])("the reason %s that a person gave stays as it was typed", async (reason) => {
    open({
      mission_status: () => status({ state: "PAUSED", stop_code: null, reason }),
      mission_pause: () => status({ state: "PAUSED", stop_code: null, reason }),
    });
    expect(await within(await part("Mission state")).findByText(new RegExp(`Recorded reason: ${reason}`))).toBeTruthy();
    await loaded();
    type("Reason (required): pause the mission", reason);
    click("Pause the mission");
    click("Yes, pause it");
    expect(await screen.findByText(`The server answered: Paused. Recorded reason: ${reason}.`)).toBeTruthy();
  });

  test("a stopped mission", async () => {
    open({ mission_status: () => status({ state: "STOPPED", reason: "Wrong goal" }) });
    expect(await screen.findByText("Stopped for good")).toBeTruthy();
  });

  test("a revoked grant names who and when", async () => {
    open({
      mission_status: () => status({ state: "PAUSED", stop_code: "STOP-REVOKE", reason: "grant_revoked" }),
      autonomy_read: () =>
        grant({
          state: "REVOKED",
          revoked_at: "2026-01-02T04:00:00.000000Z",
          revoked_by: person,
          revocation_reason: "Too costly",
        }),
      autonomy_status: () => grantStatus({ state: "REVOKED" }),
    });
    const limits = await part("Grant and limits");
    expect(await within(limits).findByText("Withdrawn")).toBeTruthy();
    expect(within(limits).getByText(/Reason: Too costly/)).toBeTruthy();
  });

  test("an expired grant is expired although its record is still active", async () => {
    open({ autonomy_status: () => grantStatus({ state: "EXPIRED" }) });
    const limits = await part("Grant and limits");
    expect(await within(limits).findByText("Expired")).toBeTruthy();
    expect(within(limits).queryByText("In force")).toBeNull();
  });

  test("no grant: no limits are invented, the goal of the mission still shows", async () => {
    open({ autonomy_read: noGrant });
    await loaded();
    expect(screen.getByText(/No grant is recorded for this mission/)).toBeTruthy();
    expect(screen.queryByRole("meter")).toBeNull();
    expect(within(await part("Mission state")).getByText(/Goal of this mission/)).toBeTruthy();
    expect(screen.getByText(/the goal this mission is locked to/)).toBeTruthy();
  });

  test("a mission without a locked goal says so", async () => {
    open({
      list_missions: () => ({ scenario_id: "REF-1", missions: [mission({ goal_digest: null })], next_after_id: null }),
    });
    await loaded();
    expect(screen.getByText("Goal of this mission: not recorded")).toBeTruthy();
    expect(screen.getByText(/The mission has not locked a goal/)).toBeTruthy();
  });

  test("a grant that cannot be read is an error, not a missing grant", async () => {
    open({ autonomy_read: () => refuse("sfx.port.unavailable", "The grant store is not available.", 503) });
    const limits = await part("Grant and limits");
    expect(await within(limits).findByText("The grant store is not available.")).toBeTruthy();
    expect(screen.queryByText(/No grant is recorded/)).toBeNull();
  });

  test("no mission: no state and no control", async () => {
    open({ list_missions: () => ({ scenario_id: "REF-1", missions: [], next_after_id: null }) });
    expect(await screen.findByText("No mission is recorded for this scenario yet.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /mission/i })).toBeNull();
    expect(screen.getByText("SANDBOX / NOT PRODUCTION")).toBeTruthy();
  });

  test("several missions: a person chooses one", async () => {
    open({
      list_missions: () => ({
        scenario_id: "REF-1",
        missions: [mission(), mission({ mission_id: "mission-8" })],
        next_after_id: null,
      }),
    });
    await screen.findByRole("combobox", { name: "Mission" });
    expect(screen.queryByRole("table")).toBeNull();
    type("Mission", "mission-8");
    await loaded();
    expect(screen.getByText("Active")).toBeTruthy();
  });
});

describe("controls", () => {
  test("each says whether it can be undone and needs a reason", async () => {
    const calls = open();
    await loaded();
    for (const name of ["Pause the mission", "Stop the mission", "Withdraw the grant", "Ask to resume the mission"]) {
      expect(within(await part(name)).getByText("Can it be undone?")).toBeTruthy();
      expect(button(name).getAttribute("aria-disabled")).toBe("true");
      click(name);
    }
    expect(calls.filter((call) => /pause|stop|revoke|resume/.test(call.operation))).toHaveLength(0);
  });

  test("nothing is sent before the confirmation; then the state of the server is shown, not the asked one", async () => {
    // The mission had ended meanwhile, so the server answers with that state.
    const calls = open({ mission_pause: () => status({ state: "STOPPED", reason: "Wrong goal" }) });
    await loaded();
    type("Reason (required): pause the mission", "Checked by a person");
    click("Pause the mission");
    expect(within(screen.getByRole("dialog")).getByText("SANDBOX / NOT PRODUCTION")).toBeTruthy();
    expect(calls.some((call) => call.operation === "mission_pause")).toBe(false);
    click("Yes, pause it");
    expect(await screen.findByText(/The server answered: Stopped for good/)).toBeTruthy();
    expect(screen.queryByText(/The server answered: Paused/)).toBeNull();

    const sent = calls.find((call) => call.operation === "mission_pause")?.body;
    expect(sent).toMatchObject({ work_item_id: "work-1", mission_id: "mission-7", reason: "Checked by a person" });
    await waitFor(() => expect(calls.filter((call) => call.operation === "mission_status")).toHaveLength(2));
  });

  test("a refusal stands next to the control and changes nothing", async () => {
    const calls = open({
      mission_revoke_grant: () => refuse("sfx.mission.not_human", "only an authenticated human may do this", 403),
    });
    await loaded();
    order("Withdraw the grant", "Yes, withdraw the grant");
    const control = await part("Withdraw the grant");
    expect(await within(control).findByText("only an authenticated human may do this")).toBeTruthy();
    expect(within(await part("Grant and limits")).getByText("In force")).toBeTruthy();
    expect(calls.filter((call) => call.operation === "mission_status")).toHaveLength(1);
  });

  test("what was read stays, marked as old, when reading it again after an order fails", async () => {
    let down = false;
    const unless = <T,>(answer: T) =>
      down ? refuse("sfx.port.unavailable", "The store is not available.", 503) : answer;
    open({
      mission_pause: () => {
        down = true;
        return status({ state: "PAUSED" });
      },
      mission_status: () => unless(status()),
      autonomy_read: () => unless(grant()),
      list_metric_declarations: () =>
        unless({ scenario_id: "REF-1", declarations: [declaration()], next_after_id: null }),
    });
    await loaded();

    order("Pause the mission", "Yes, pause it");

    for (const what of ["the mission state", "the grant"]) {
      await screen.findByText(new RegExp(`What you see of ${what} was read earlier and is not current`));
    }
    expect(within(await part("Grant and limits")).getByText("In force")).toBeTruthy();
    const compare = await part("Compare candidates");
    await waitFor(() => expect(within(compare).getAllByText(/is not current/).length).toBeGreaterThan(0));
    expect(within(compare).getByRole("option", { name: /^Declared 2026-01-02/ })).toBeTruthy();
    expect(within(compare).queryByText("The declared measures are not read yet.")).toBeNull();
  });

  test("resume shows the refusal of the server", async () => {
    open({
      mission_resume: () =>
        refuse("sfx.mission.grant_not_active", "the grant does not allow the mission to continue", 409),
    });
    await loaded();
    order("Ask to resume the mission", "Send the request");
    const control = await part("Ask to resume the mission");
    expect(await within(control).findByText("the grant does not allow the mission to continue")).toBeTruthy();
    expect(within(control).getByText(/expect a refusal/)).toBeTruthy();
  });

  test("a second click during a request sends nothing, and the mission can still be stopped", async () => {
    const calls = open({ mission_pause: () => NEVER, mission_stop: () => status({ state: "STOPPED" }) });
    await loaded();
    order("Pause the mission", "Yes, pause it");
    await waitFor(() => expect(calls.some((call) => call.operation === "mission_pause")).toBe(true));
    expect(button("Pause the mission").getAttribute("aria-disabled")).toBe("true");
    click("Pause the mission");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(calls.filter((call) => call.operation === "mission_pause")).toHaveLength(1);

    order("Stop the mission", "Yes, stop it for good");
    expect(await screen.findByText(/The server answered: Stopped for good/)).toBeTruthy();
  });
});

describe("comparison", () => {
  const reference = (kind: string): Schemas["ArtifactVersionRef"] => ({
    artifact_id: `sfx:REF-1:${kind}`,
    version: 1,
    schema_id: `sfx.${kind}.v1`,
    canonical_digest: digest("a"),
  });
  const report: Partial<Schemas["CandidateComparisonReport"]> = {
    comparison_id: "comparison-1",
    canonical_digest: digest("c"),
    decision: "CHAMPION_REPLACED",
    champion_before: "candidate-7",
    champion_after: "candidate-9",
    not_evaluated: ["candidate-8"],
    findings: [
      {
        candidate_id: "candidate-7",
        status: "DISQUALIFIED",
        reasons: ["policy_regression", "security_regression"],
        verdict_digest: null,
        evaluation_report_ref: reference("evaluation-report"),
        safety_report_ref: null,
      },
      {
        candidate_id: "candidate-9",
        status: "ELIGIBLE",
        reasons: [],
        verdict_digest: null,
        evaluation_report_ref: reference("evaluation-report"),
        safety_report_ref: reference("safety-report"),
      },
    ],
  };

  test("the findings of the server become a table in its order", async () => {
    const calls = open({
      compare_candidates: () => report,
      read_comparison: () => ({ scenario_id: "REF-1", comparison: { candidates: [] }, report }),
    });
    await loaded();
    await screen.findByRole("table", { name: "Declared measures of this mission" });
    click("Compare the evaluated candidates");
    click("Yes, compare and record");
    const table = await screen.findByRole("table", { name: /Findings for each candidate/ });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows[0]?.textContent).toMatch(
      /candidate-7.*Ruled out.*blocked by policy.*A security test case failed.*Safety report: not recorded/,
    );
    expect(rows[0]?.textContent).not.toMatch(/than in the champion/);
    expect(rows[1]?.textContent).toMatch(/candidate-9.*May be the champion.*No reason against it/);
    expect(screen.getByText(/Not compared.*candidate-8/)).toBeTruthy();
    expect(calls.find((call) => call.operation === "compare_candidates")?.body).toMatchObject({
      declaration_digest: digest("d"),
      mission_id: "mission-7",
    });
  });

  test("a second try after a lost answer repeats the same comparison", async () => {
    const calls = open({ compare_candidates: () => refuse("sfx.port.unavailable", "Not reachable.", 503) });
    await loaded();
    await screen.findByRole("table", { name: "Declared measures of this mission" });
    for (const count of [1, 2]) {
      click("Compare the evaluated candidates");
      click("Yes, compare and record");
      await waitFor(() => expect(calls.filter((call) => call.operation === "compare_candidates")).toHaveLength(count));
      await screen.findByText("Not reachable.");
    }
    const ids = calls
      .filter((call) => call.operation === "compare_candidates")
      .map((call) => call.body["comparison_id"]);
    expect(new Set(ids).size).toBe(1);
  });

  test("a second try after leaving the screen still repeats the same comparison", async () => {
    function Leavable() {
      const [shown, setShown] = useState(true);
      return (
        <>
          <Button onClick={() => setShown(!shown)}>Leave or come back</Button>
          {shown ? <Cockpit scenarioId="REF-1" /> : null}
        </>
      );
    }
    const calls = renderSignedIn(
      <Leavable />,
      handlers({ compare_candidates: () => refuse("sfx.port.unavailable", "Not reachable.", 503) }),
    );
    const sent = () => calls.filter((call) => call.operation === "compare_candidates").map((call) => call.body);
    for (const count of [1, 2]) {
      await loaded();
      await screen.findByRole("table", { name: "Declared measures of this mission" });
      click("Compare the evaluated candidates");
      click("Yes, compare and record");
      await screen.findByText("Not reachable.");
      expect(sent()).toHaveLength(count);
      click("Leave or come back");
      click("Leave or come back");
    }
    expect(sent()[1]).toEqual(sent()[0]);
  });

  test("a champion ruled out by the server is marked wherever it is named", async () => {
    const ruled = { ...report, champion_after: "candidate-7" } as Schemas["CandidateComparisonReport"];
    open({
      list_missions: () => ({
        scenario_id: "REF-1",
        missions: [mission({ champion_candidate_id: "candidate-7" })],
        next_after_id: null,
      }),
      list_comparisons: () => ({
        scenario_id: "REF-1",
        comparisons: [
          {
            mission_id: "mission-7",
            comparison_id: "comparison-1",
            compared_at: "2026-01-02T05:00:00.000000Z",
            compared_by: person,
            decision: "NO_CHAMPION",
            champion_before: "candidate-7",
            champion_after: "candidate-7",
            declaration_ref: reference("metric-declaration"),
            report_ref: reference("candidate-comparison-report"),
          },
        ],
        next_after_id: null,
      }),
      read_comparison: () => ({ scenario_id: "REF-1", comparison: { candidates: [] }, report: ruled }),
    });
    await loaded();
    const list = await screen.findByRole("table", { name: /Recorded comparisons of this mission/ });
    await waitFor(() => expect(list.textContent).toContain("Champion - ruled out"));
    click(/^Show/);
    const findings = await screen.findByRole("table", { name: /Findings for each candidate/ });
    expect(findings.parentElement?.parentElement?.textContent).toContain("Champion - ruled out");
  });

  test("earlier comparisons are listed and opened with their measured values", async () => {
    const calls = open({
      list_comparisons: () => ({
        scenario_id: "REF-1",
        comparisons: [
          {
            mission_id: "mission-7",
            comparison_id: "comparison-1",
            compared_at: "2026-01-02T05:00:00.000000Z",
            compared_by: person,
            decision: "CHAMPION_REPLACED",
            champion_before: "candidate-7",
            champion_after: "candidate-9",
            declaration_ref: reference("metric-declaration"),
            report_ref: reference("candidate-comparison-report"),
          },
        ],
        next_after_id: null,
      }),
      read_comparison: () => ({
        scenario_id: "REF-1",
        comparison: { candidates: [{ candidate_id: "candidate-9", business_metrics: { runtime_ms_p50: 840 } }] },
        report,
      }),
    });
    await loaded();
    const list = await screen.findByRole("table", { name: /Recorded comparisons of this mission/ });
    expect(list.textContent).toContain("candidate-9");
    click(/^Show/);
    const values = await screen.findByRole("table", { name: "Measured values of the compared candidates" });
    expect(within(values).getByRole("row", { name: /candidate-9/ }).textContent).toBe(
      "candidate-9Not recorded840 msNot recorded",
    );
    expect(calls.find((call) => call.operation === "read_comparison")?.body).toMatchObject({
      mission_id: "mission-7",
      comparison_id: "comparison-1",
    });
  });
});

describe("declaring the measures", () => {
  const none = () => ({ scenario_id: "REF-1", declarations: [], next_after_id: null });

  function add(metric: string, direction: string, threshold: string) {
    type("Measure", metric);
    type("Direction", direction);
    type("Threshold", threshold);
    click("Add the measure");
  }

  test("nothing is preset; the added rules are sent in their order after a warning", async () => {
    let declared = false;
    const calls = open({
      list_metric_declarations: () => (declared ? { ...none(), declarations: [declaration()] } : none()),
      declare_metrics: () => {
        declared = true;
        return {};
      },
    });
    await loaded();
    await screen.findByText("No measures are declared for this mission.");
    expect((screen.getByRole("textbox", { name: "Threshold" }) as HTMLInputElement).value).toBe("");
    expect((screen.getByRole("combobox", { name: "Measure" }) as HTMLSelectElement).value).toBe("");
    add("cost_total_minor", "LOWER_IS_BETTER", "500");
    add("acceptance_pass_rate_bp", "HIGHER_IS_BETTER", "9000");
    expect(screen.getByText(/The declaration cannot be changed afterwards/)).toBeTruthy();
    click("Declare the measures");
    expect(calls.some((call) => call.operation === "declare_metrics")).toBe(false);
    click("Yes, declare them for good");
    await screen.findByRole("table", { name: "Declared measures of this mission" });
    expect(screen.queryByRole("button", { name: "Declare the measures" })).toBeNull();
    expect(calls.find((call) => call.operation === "declare_metrics")?.body).toMatchObject({
      mission_id: "mission-7",
      work_item_id: lifecycle.work_item_id,
      rules: [
        { metric: "cost_total_minor", direction: "LOWER_IS_BETTER", threshold: 500 },
        { metric: "acceptance_pass_rate_bp", direction: "HIGHER_IS_BETTER", threshold: 9000 },
      ],
    });
  });

  test("a refusal of the server stands next to the form", async () => {
    open({
      list_metric_declarations: none,
      declare_metrics: () => refuse("sfx.candidate.late_declaration", "A result exists already.", 409),
    });
    await loaded();
    await screen.findByText("No measures are declared for this mission.");
    add("runtime_ms_p50", "LOWER_IS_BETTER", "900");
    click("Declare the measures");
    click("Yes, declare them for good");
    expect(await screen.findByText("A result exists already.")).toBeTruthy();
  });

  test("declared measures are shown and offer no second declaration", async () => {
    open();
    await loaded();
    const table = await screen.findByRole("table", { name: "Declared measures of this mission" });
    expect(table.textContent).toContain("900");
    expect(screen.queryByRole("button", { name: "Declare the measures" })).toBeNull();
  });
});

describe("the codes the server writes for a mission", () => {
  test.each([
    ["STOPPED", "STOP-SAFE", "safety_gates_rejected,security_regression", "grant_refused:no_grant"],
    ["ESCALATED", "STOP-SAFE", "state_unreadable:safety_verdict", "state_unreadable:grant_state"],
    ["BOUND_REACHED", "STOP-STAGNATE", "no_metric_delta", "max_iterations"],
    ["STOPPED", "STOP-REVOKE", "grant_revoked", "grant_expired"],
  ] as const)("%s %s is said in words", async (state, stopCode, reason, reasonCode) => {
    open({
      mission_status: () =>
        status({
          state,
          stop_code: stopCode,
          reason,
          interventions: [
            {
              mission_version: 3,
              state,
              reason_code: reasonCode,
              raised_at: "2026-01-02T04:00:00.000000Z",
              requested_by: "anna",
              resolved_at: null,
              resolved_by: null,
            },
          ],
        }),
    });
    await loaded();
    expect(shownCodes()).toEqual([]);
  });

  test("a comparison and an evaluation show every reason in words; an unknown one stays a detail", async () => {
    const reasons = [
      "metric_missing:runtime_ms_p50",
      "threshold_missed:cost_total_minor",
      "safety_unreadable",
      "safety_foreign",
      "a_reason_added_later",
    ];
    const report = {
      comparison_id: "comparison-1",
      canonical_digest: digest("c"),
      decision: "NO_CHAMPION",
      champion_before: null,
      champion_after: null,
      not_evaluated: [],
      findings: [
        {
          candidate_id: "candidate-7",
          status: "DISQUALIFIED",
          reasons,
          verdict_digest: null,
          evaluation_report_ref: null,
          safety_report_ref: null,
        },
      ],
    };
    open({
      list_comparisons: () => ({
        scenario_id: "REF-1",
        comparisons: [
          {
            comparison_id: "comparison-1",
            compared_at: "2026-01-02T04:00:00.000000Z",
            compared_by: person,
            decision: "NO_CHAMPION",
          },
        ],
        next_after_id: null,
      }),
      read_comparison: () => ({ scenario_id: "REF-1", comparison: { candidates: [] }, report }),
    });
    await loaded();
    click("Show the comparison of 2026-01-02 04:00 UTC");

    const table = await screen.findByRole("table", { name: /Findings for each candidate/ });
    expect(table.textContent).toContain("No measure of the typical run time");
    expect(table.textContent).toContain("Below the limit set for the total cost");
    expect(within(table).getByText("a_reason_added_later").closest("details")).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });
});

describe("in Polish", () => {
  afterEach(() => vi.restoreAllMocks());
  const openPolish = (overrides: Handlers = {}) => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
    return renderSignedIn(
      <LanguageProvider>
        <Cockpit scenarioId="REF-1" />
      </LanguageProvider>,
      handlers(overrides),
    );
  };

  test("the mission is read and paused, with the same request as in English", async () => {
    const calls = openPolish({ mission_pause: () => status({ state: "PAUSED", reason: "Wrong goal" }) });
    await screen.findByRole("table", { name: "Jak mierzyć sukces" }, { timeout: 5000 });
    expect(screen.getByRole("heading", { level: 1, name: "Misja" })).toBeTruthy();
    expect(within(await part("Stan misji")).getByText("Aktywna")).toBeTruthy();
    expect(screen.getAllByText("SANDBOX / NIE PRODUKCJA").length).toBeGreaterThan(0);
    type("Powód (wymagany): wstrzymanie misji", "Checked by a person");
    click("Wstrzymaj misję");
    click("Tak, wstrzymaj");
    expect(await screen.findByText("Odpowiedź serwera: Wstrzymana. Zapisany powód: Wrong goal.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "mission_pause")?.body).toMatchObject({
      reason: "Checked by a person",
    });
    expect(calls.find((call) => call.operation === "mission_status")?.body).toMatchObject({
      reason: "Read by the Studio",
    });
  });

  test("a grant that cannot be read is an error in the language of the person", async () => {
    openPolish({ autonomy_read: () => refuse("sfx.port.unavailable", "The grant store is not available.", 503) });
    const limits = await part("Upoważnienie i limity");
    expect(await within(limits).findByRole("button", { name: "Spróbuj ponownie" })).toBeTruthy();
  });
});
