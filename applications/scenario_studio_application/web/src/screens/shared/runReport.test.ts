import { describe, expect, it } from "vitest";
import { SfxError } from "../../api/errors";
import { digest, recordedRun, store } from "../testHarness";
import type { Scope } from "./api";
import { makeRunReport } from "./runReport";

const ids = { missionId: "mission-1", candidateId: "candidate-1", runId: "run-7", blueprintVersion: 1 };
const plan = { test_cases: [{ test_id: "T1", description: "A normal invoice" }] };
const reads = store({
  "sfx:REF-1:blueprint": { artifact_id: "sfx:REF-1:blueprint", version: 1, schema_version: "s", canonical_digest: digest("6") },
  "sfx:REF-1:test-plan": plan,
});
const run = { test_plan_ref: { artifact_id: "sfx:REF-1:test-plan", version: 1 } };
const answers: Record<string, (body: never) => unknown> = {
  ...(reads as Record<string, (body: never) => unknown>),
  run_report: () => ({ artifact_id: "report", version: 1 }),
  list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [recordedRun()], unfinished: [], next_after_id: null }),
  read_evidence: () => ({ text_untrusted: JSON.stringify({ run }) }),
};
const refused = () => {
  throw new SfxError("client.network", "The server could not be reached.", 0);
};
const scope = (extra: typeof answers = {}) =>
  ({
    workspace: "ws-1",
    scenarioId: "REF-1",
    client: {
      call: async (name: string, body: never) => ({
        schema_id: "sfx.test.v1",
        canonical_digest: digest("a"),
        record: { ...answers, ...extra }[name]?.(body),
      }),
    },
  }) as unknown as Scope;

describe("The descriptions of a stored run report", () => {
  it("come from the plan of the run", async () => {
    const made = await makeRunReport(scope(), ids);
    expect("cases" in made && [...made.cases]).toEqual([["T1", "A normal invoice"]]);
  });

  it.each(["list_sandbox_runs", "read_evidence"])("are left out when %s fails, and the report is kept", async (name) => {
    const made = await makeRunReport(scope({ [name]: refused }), ids);
    expect("report" in made && made.report.artifact_id).toBe("report");
    expect("cases" in made && made.cases.size).toBe(0);
  });

  it("are left out when the plan cannot be read", async () => {
    const read = answers["read_version"] as (body: { artifact_id: string }) => unknown;
    const made = await makeRunReport(
      scope({ read_version: (body: { artifact_id: string }) => (body.artifact_id.endsWith("test-plan") ? refused() : read(body)) }),
      ids,
    );
    expect("cases" in made && made.cases.size).toBe(0);
  });
});
