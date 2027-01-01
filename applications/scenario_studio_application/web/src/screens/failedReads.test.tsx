// A read that is asked for again: what may stay is marked as old, what was refused never comes back.
import { act, renderHook, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import { Navigate, Route, Routes } from "react-router";
import { SfxError } from "../api/errors";
import { SessionProvider, useSession } from "../auth/session";
import { Button } from "../components/Button";
import { ScenarioShell } from "../shell/ScenarioShell";
import { Submit } from "./build-job/Submit";
import { Help } from "./help/Help";
import { Improve } from "./improve/Improve";
import { useLoad, useScope } from "./shared/hooks";
import { KnownFailures } from "./shared/Preview";
import { RunChooser } from "./shared/runIds";
import { Iteration } from "./test/Iteration";
import {
  artifacts,
  click,
  digest,
  installDom,
  lifecycle,
  NEVER,
  preview,
  recordedRun,
  refuse,
  renderSignedIn,
  specification,
  store,
  type,
  type Handlers,
} from "./testHarness";

installDom();

const down = () => refuse("sfx.test.down", "The service is down.", 503);
const forbidden = () => refuse("sfx.test.forbidden", "You may not see this.", 403);

type Settle = { resolve: (value: string) => void; reject: (error: SfxError) => void };

function hook() {
  const reads: Settle[] = [];
  const load = () => new Promise<string>((resolve, reject) => reads.push({ resolve, reject }));
  const view = renderHook(({ of, again }) => useLoad(of, load, again), {
    wrapper: SessionProvider,
    initialProps: { of: "a", again: 0 },
  });
  const settle = (index: number, how: (read: Settle) => void) => act(async () => how(reads[index] as Settle));
  const answer = (index: number, value: string) => settle(index, (read) => read.resolve(value));
  const fail = (index: number, status: number) =>
    settle(index, (read) => read.reject(new SfxError("sfx.test", "No.", status)));
  return { view, answer, fail, state: () => view.result.current };
}

describe("useLoad", () => {
  it("drops the content of another key and keeps that of the same key while it is read again", async () => {
    const { view, answer, state } = hook();
    await answer(0, "one");

    view.rerender({ of: "a", again: 1 });
    expect([state().loading, state().kept]).toEqual([true, "one"]);
    await answer(1, "two");

    view.rerender({ of: "b", again: 1 });
    expect([state().loading, state().kept, state().data]).toEqual([true, undefined, undefined]);
  });

  it.each([401, 429, 500, 503, 0])("keeps the content of the key after a failure of status %i", async (status) => {
    const { view, answer, fail, state } = hook();
    await answer(0, "one");

    view.rerender({ of: "a", again: 1 });
    await fail(1, status);

    expect([state().kept, state().stale, state().error?.status]).toEqual(["one", true, status]);
    act(() => state().reload());
    expect([state().loading, state().kept, state().stale]).toEqual([true, "one", true]);
  });

  it.each([403, 404])(
    "takes the content away after a refusal of status %i, also while it is tried again",
    async (status) => {
      const { view, answer, fail, state } = hook();
      await answer(0, "one");

      view.rerender({ of: "a", again: 1 });
      await fail(1, status);
      expect(state().kept).toBeUndefined();

      act(() => state().reload());
      expect([state().loading, state().kept, state().data]).toEqual([true, undefined, undefined]);
      await fail(2, 503);
      expect(state().kept).toBeUndefined();
    },
  );

  it("ignores the late answer of an earlier read", async () => {
    const { view, answer, state } = hook();

    view.rerender({ of: "a", again: 1 });
    await answer(1, "newer");
    await answer(0, "older");

    expect(state().data).toBe("newer");
  });
});

/** Answers from `handlers` until the returned switch is given a failure. */
function switchable(handlers: Handlers) {
  const host: { failure: (() => unknown) | undefined } = { failure: undefined };
  const wrapped = Object.fromEntries(
    Object.entries(handlers).map(([name, handler]) => [
      name,
      (body: never) => (host.failure ? host.failure() : (handler as (body: never) => unknown)(body)),
    ]),
  ) as Handlers;
  return { host, wrapped };
}

const old = (what: string) => new RegExp(`What you see of ${what} was read earlier and is not current`);

function Counted({ children }: { children: (turn: number) => React.ReactNode }) {
  const [turn, setTurn] = useState(0);
  return (
    <>
      <Button onClick={() => setTurn(turn + 1)}>Do something</Button>
      {children(turn)}
    </>
  );
}

const mission = {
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
};

const missions = { scenario_id: "REF-1", missions: [mission], next_after_id: null };

describe("a screen that reads again after an action", () => {
  it("keeps the runs and says they are old when reading them again fails", async () => {
    const { host, wrapped } = switchable({
      list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [recordedRun()], unfinished: [], next_after_id: null }),
    });
    const ids = { missionId: "", candidateId: "", runId: "" };
    renderSignedIn(
      <Counted>{(turn) => <RunChooser scenarioId="REF-1" ids={ids} turn={turn} onChange={() => {}} />}</Counted>,
      wrapped,
    );
    await screen.findByRole("option", { name: /code run passed/ });

    host.failure = down;
    click("Do something");

    await screen.findByText(/is not current. Reading it again failed/);
    expect(screen.getByRole("option", { name: /code run passed/ })).toBeTruthy();
  });

  it("keeps what can be submitted when reading it again fails", async () => {
    const { host, wrapped } = switchable({
      ...store({}),
      lifecycle_read: () => ({ events: [{ ...lifecycle, to: "SPECIFIED" }], specification_validations: [] }),
    });
    const scopeOf = (turn: number) => <SubmitHere turn={turn} />;
    renderSignedIn(<Counted>{scopeOf}</Counted>, wrapped);
    await screen.findByText(/A person submits an approved design/);

    host.failure = down;
    click("Do something");

    await screen.findByText(old("what can be submitted"));
    expect(screen.getByText(/A person submits an approved design/)).toBeTruthy();
  });

  it("never shows attempts that were not read as none", async () => {
    renderSignedIn(<IterationHere />, { list_missions: () => missions, list_candidates: () => forbidden() });

    await screen.findByText("You may not see this.");

    expect(screen.queryByLabelText("Attempt")).toBeNull();
  });

  it("keeps the attempts and the missions when reading them again fails", async () => {
    const { host, wrapped } = switchable({
      list_missions: () => missions,
      list_candidates: () => ({ scenario_id: "REF-1", candidates: [], next_after_id: null }),
    });
    renderSignedIn(<Counted>{(turn) => <IterationHere turn={turn} />}</Counted>, wrapped);
    await screen.findByLabelText("Attempt");

    host.failure = down;
    click("Do something");

    await screen.findByText(old("the missions"));
    expect(screen.getByLabelText("Attempt")).toBeTruthy();
  });
});

function SubmitHere({ turn }: { turn: number }) {
  return <Submit scope={useScope("REF-1")} turn={turn} onSubmitted={() => {}} />;
}

function IterationHere({ turn = 0 }: { turn?: number }) {
  return <Iteration scope={useScope("REF-1")} jobs={["job-7"]} turn={turn} onRecorded={() => {}} />;
}

describe("the versions to improve", () => {
  it("are not shown again while a refused read is tried again", async () => {
    let failure: (() => unknown) | undefined;
    const reads = store({ "sfx:REF-1:specification": specification() });
    renderSignedIn(<Improve scenarioId="REF-1" />, {
      ...reads,
      list_versions: () => (failure ? failure() : { versions: [], next_after_version: null }),
      list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
      store_specification: () => {
        failure = forbidden;
        return specification({ version: 2, canonical_digest: digest("b") });
      },
    });
    await screen.findByLabelText("Rule R1");

    type("Rule R1", "Over 3000 goes to a person");
    click("Save as a new version");
    await screen.findByText("You may not see this.");
    failure = () => NEVER;
    click("Try again");

    expect(screen.queryByLabelText("Rule R1")).toBeNull();
    expect(screen.getByText(/Loading versions/)).toBeTruthy();
  });
});

describe("the failures of the last run", () => {
  it("stay and are marked old when they cannot be read again", async () => {
    const host: { failure?: () => unknown } = {};
    const Here = () => {
      const { client, workspace } = useScope("REF-1");
      const [edits, setEdits] = useState({ objective: "One" });
      return (
        <>
          <Button onClick={() => setEdits({ objective: "Two" })}>Change</Button>
          <KnownFailures door={{ client, workspace }} scenarioId="REF-1" slug="invoices" edits={edits} />
        </>
      );
    };
    const calls = renderSignedIn(<Here />, {
      preview_specification: () => (host.failure ? host.failure() : preview()),
    });
    await waitFor(() => expect(calls).toHaveLength(1));
    await act(async () => {});

    host.failure = down;
    click("Change");

    await screen.findByText("The failures of the last run could not be read.");
    expect(screen.getByText(old("the failures of the last run"))).toBeTruthy();
  });
});

const stepList = {
  api_version: "1.0.0",
  scenario_id: "REF-1",
  lifecycle_state: "BUILT",
  steps: [
    {
      step_id: "understand",
      title: "Understand",
      purpose: "What was understood.",
      needed: "A stored summary.",
      status: "done",
      reason: null,
      since: null,
      issues: [],
      evidence: [],
      record_ref: null,
    },
  ],
};

/** A second sign-in: every read of the workspace is asked for again. */
function SignInAgain() {
  const { signIn } = useSession();
  return <Button onClick={() => signIn("unit-token", "ws-2")}>Read again</Button>;
}

describe("the help and the frame of a scenario", () => {
  it("say that the steps are old when reading them again fails", async () => {
    const { host, wrapped } = switchable({ read_steps: () => stepList });
    renderSignedIn(
      <>
        <SignInAgain />
        <Help />
      </>,
      wrapped,
    );
    await screen.findByText("What was understood.");
    expect(screen.queryByText(old("the steps"))).toBeNull();

    host.failure = down;
    click("Read again");

    await screen.findByText(old("the steps"));
    expect(screen.getByText("What was understood.")).toBeTruthy();
  });

  it("say that the scenario, the statuses and the explanation are old when reading them again fails", async () => {
    const { host, wrapped } = switchable({
      list_scenarios: () => ({
        workspace_id: "ws-1",
        scenarios: [
          { scenario_id: "REF-1", title: "Invoice intake", state: "BUILT", updated_at: "2026-01-02T03:04:05Z" },
        ],
        next_after_scenario_id: null,
      }),
      list_artifacts: artifacts(),
      read_steps: () => stepList,
    });
    renderSignedIn(
      <>
        <SignInAgain />
        <Routes>
          <Route path="*" element={<Navigate to="/scenarios/REF-1/understand" />} />
          <Route path="/scenarios/:scenarioId/:step" element={<ScenarioShell />} />
        </Routes>
      </>,
      wrapped,
    );
    const rail = () => within(screen.getByRole("complementary", { name: "Context" }));
    await waitFor(() => rail().getByText("What was understood."));

    host.failure = down;
    click("Read again");

    await screen.findAllByText(old("the scenario"));
    await screen.findByText(old("the step statuses"));
    await waitFor(() => rail().getByText(old("the explanation of this step")));
    expect(rail().getByText("What was understood.")).toBeTruthy();
  });
});
