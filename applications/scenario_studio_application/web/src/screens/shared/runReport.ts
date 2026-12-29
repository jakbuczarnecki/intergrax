// `sfx.run_report` returns the report of one evaluated run and the reference other requests need.
import { latestOfKind, listArtifacts, type Schemas, type Scope, type VersionRef } from "./api";
import type { RunIds } from "./runIds";

export interface RunReport {
  report: Schemas["ScenarioRunReport"];
  ref: VersionRef;
}

export async function makeRunReport(scope: Scope, ids: RunIds): Promise<RunReport | { blocked: string }> {
  const [blueprint] = await latestOfKind<Schemas["ScenarioBlueprint"]>(scope, await listArtifacts(scope), "blueprint");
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
  return {
    report: answer.record,
    ref: {
      schema_id: answer.schema_id,
      artifact_id: answer.record.artifact_id,
      version: answer.record.version,
      canonical_digest: answer.canonical_digest,
    },
  };
}
