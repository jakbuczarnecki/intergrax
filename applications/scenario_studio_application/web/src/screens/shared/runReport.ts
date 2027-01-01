// `sfx.run_report` returns the report of one evaluated run and the reference other requests need.
import { SfxError } from "../../api/errors";
import { listArtifacts, ofKind, readVersion, type Schemas, type Scope, type VersionRef } from "./api";
import { listRuns, type RunIds } from "./runIds";

export interface RunReport {
  /** Descriptions of the planned cases, by test code. */
  cases: ReadonlyMap<string, string>;
  report: Schemas["ScenarioRunReport"];
  ref: VersionRef;
}

export async function makeRunReport(scope: Scope, ids: RunIds): Promise<RunReport | { blocked: string }> {
  const artifacts = await listArtifacts(scope);
  // The design the run executed; the newest one only when the server recorded no version for the run.
  const [design] = ofKind(artifacts, "blueprint");
  const blueprint =
    design &&
    (await readVersion<Schemas["ScenarioBlueprint"]>(
      scope,
      design.artifact_id,
      ids.blueprintVersion ?? design.latest_version,
    ));
  if (!blueprint) {
    return { blocked: "The scenario has no blueprint, so no run report can be made." };
  }
  const answer = await scope.client.call(
    "run_report",
    {
      workspace_id: scope.workspace,
      scenario_id: scope.scenarioId,
      mission_id: ids.missionId.trim(),
      candidate_id: ids.candidateId.trim(),
      run_id: ids.runId.trim(),
      blueprint_ref: {
        schema_id: blueprint.schema_version,
        artifact_id: blueprint.artifact_id,
        version: blueprint.version,
        canonical_digest: blueprint.canonical_digest,
      },
    },
    { workspace: scope.workspace },
  );
  const plan = await planOfRun(scope, ids.runId.trim());
  return {
    cases: new Map(plan?.test_cases.map((item) => [item.test_id, item.description])),
    report: answer.record,
    ref: {
      schema_id: answer.schema_id,
      artifact_id: answer.record.artifact_id,
      version: answer.record.version,
      canonical_digest: answer.canonical_digest,
    },
  };
}

export interface ReadRun {
  run: Schemas["SandboxRunResult"];
  /** The record was too large, so the service left the outputs of the tested package out. */
  outputsOmitted: boolean;
}

/** The record of one run. `sfx.read_version` does not answer for run records; the evidence read does. */
export async function readRun(scope: Scope, evidenceRef: string): Promise<ReadRun> {
  const { record } = await scope.client.call(
    "read_evidence",
    { workspace_id: scope.workspace, scenario_id: scope.scenarioId, evidence_ref: evidenceRef },
    { workspace: scope.workspace },
  );
  const { run } = JSON.parse(record.text_untrusted) as { run: Schemas["SandboxRunResult"] };
  return { run, outputsOmitted: record.outputs_omitted };
}

/** The plan version the run executed; none when the service does not give it, never the newest one. */
async function planOfRun(scope: Scope, runId: string): Promise<Schemas["ScenarioTestPlan"] | undefined> {
  try {
    const summary = (await listRuns(scope)).find((item) => item.run_id === runId);
    if (!summary) {
      return undefined;
    }
    const { run } = await readRun(scope, summary.evidence_ref);
    return await readVersion<Schemas["ScenarioTestPlan"]>(scope, run.test_plan_ref.artifact_id, run.test_plan_ref.version);
  } catch (error) {
    // The report is already stored and the descriptions are an extra: a read that fails only leaves them out.
    if (error instanceof SfxError || error instanceof SyntaxError) {
      return undefined;
    }
    throw error;
  }
}
