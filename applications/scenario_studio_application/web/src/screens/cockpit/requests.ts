// Every request of the cockpit. The mission and grant operations are registered without the server filling in the
// tenant and the request digest (`services/registration.py`), so both are sent here, with the helper of the dossier.
// When the server derives them, drop `seal` and `tenant_id` in this file; nothing else depends on it.
import { SfxError } from "../../api/errors";
import { seal } from "../dossier/sealed";
import { listArtifacts, latestOfKind, lifecycleHead, listVersions, ofKind, readVersion, type Schemas, type Scope } from "../shared/api";
import { listCandidates, listMissions, listRuns, type RunSummary } from "../shared/runIds";

export type Mission = Schemas["MissionSummary"];
export type MissionStatus = Schemas["MissionStatusView"];
export type GrantStatus = Schemas["GrantStatus"];
export type Grant = Schemas["SfxGrantRecord"];
export type Comparison = Schemas["CandidateComparisonReport"];
type Specification = Schemas["BusinessScenarioSpecification"];
type EvaluationReport = Schemas["ScenarioEvaluationReport"];

export interface MissionAddress {
  tenantId: string;
  workItemId: string;
  missionId: string;
}

export interface Opening {
  missions: Mission[];
  /** `null` when no lifecycle record names the tenant and the work item. */
  owner: { tenantId: string; workItemId: string } | null;
}

export async function openCockpit(scope: Scope): Promise<Opening> {
  const missions = await listMissions(scope);
  const head = missions.length > 0 ? await lifecycleHead(scope) : null;
  return { missions, owner: head ? { tenantId: head.tenant_id, workItemId: head.work_item_id } : null };
}

type MissionOperation = "mission_status" | "mission_pause" | "mission_stop" | "mission_resume" | "mission_revoke_grant";

export async function sendMission(
  scope: Scope,
  address: MissionAddress,
  operation: MissionOperation,
  reason: string,
): Promise<MissionStatus> {
  const command = await seal({
    schema_version: "sfx.mission_command.v1" as const,
    tenant_id: address.tenantId,
    scenario_id: scope.scenarioId,
    mission_id: address.missionId,
    work_item_id: address.workItemId,
    reason,
  });
  const { record } = await scope.client.call(operation, command, { workspace: scope.workspace });
  return record;
}

/** The grant and its state at the server's time, or `null` when the mission has none. */
export async function readGrant(scope: Scope, address: MissionAddress): Promise<{ status: GrantStatus; grant: Grant } | null> {
  const query = await seal({
    schema_version: "sfx.autonomy_grant_query.v1" as const,
    tenant_id: address.tenantId,
    scenario_id: scope.scenarioId,
    mission_id: address.missionId,
  });
  const options = { workspace: scope.workspace };
  try {
    const { record: grant } = await scope.client.call("autonomy_read", query, options);
    const { record: status } = await scope.client.call("autonomy_status", query, options);
    return { status, grant };
  } catch (error) {
    if (error instanceof SfxError && error.code === "sfx.autonomy.no_grant") {
      return null;
    }
    throw error;
  }
}

export interface Progress {
  mission: Mission;
  candidates: Schemas["CandidateSummary"][];
  runs: RunSummary[];
}

export async function readProgress(scope: Scope, known: Mission): Promise<Progress> {
  const mission = (await listMissions(scope)).find((item) => item.mission_id === known.mission_id) ?? known;
  return { mission, candidates: await listCandidates(scope, mission.mission_id), runs: await listRuns(scope) };
}

export interface Evaluated {
  run: RunSummary;
  evaluation: Schemas["EvaluationSummary"];
}

/** The recorded evaluations of one candidate, newest run first. */
export function evaluationsOf(progress: Progress, candidateId: string): Evaluated[] {
  return progress.runs
    .flatMap((run) => run.evaluations.map((evaluation) => ({ run, evaluation })))
    .filter(
      ({ evaluation }) =>
        evaluation.mission_id === progress.mission.mission_id && evaluation.candidate_id === candidateId,
    )
    .sort((left, right) => right.run.finished_at.localeCompare(left.run.finished_at));
}

export interface Checklist {
  specification: Specification;
  /** True when the version is the one whose digest the grant pins as the goal. */
  pinned: boolean;
  report: { record: EvaluationReport; finishedAt: string } | null;
}

/** The criteria of the pinned goal when a grant names it, else of the newest specification, and the champion's results. */
export async function readChecklist(scope: Scope, progress: Progress, goal: string | null): Promise<Checklist | null> {
  const artifacts = await listArtifacts(scope);
  const [artifact] = ofKind(artifacts, "specification");
  if (!artifact) {
    return null;
  }
  const match = goal
    ? (await listVersions(scope, artifact.artifact_id)).find((item) => item.artifact_ref.canonical_digest === goal)
    : undefined;
  const [newest] = match
    ? [await readVersion<Specification>(scope, artifact.artifact_id, match.artifact_ref.version)]
    : await latestOfKind<Specification>(scope, artifacts, "specification");
  if (!newest) {
    return null;
  }
  const champion = progress.mission.champion_candidate_id;
  const last = champion ? evaluationsOf(progress, champion)[0] : undefined;
  const ref = last?.evaluation.report_ref;
  return {
    specification: newest,
    pinned: Boolean(match),
    report:
      last && ref
        ? {
            record: await readVersion<EvaluationReport>(scope, ref.artifact_id, ref.version),
            finishedAt: last.run.finished_at,
          }
        : null,
  };
}

export async function compare(
  scope: Scope,
  address: MissionAddress,
  comparisonId: string,
  declarationDigest: string,
): Promise<Comparison> {
  const { record } = await scope.client.call(
    "compare_candidates",
    {
      workspace_id: scope.workspace,
      scenario_id: scope.scenarioId,
      mission_id: address.missionId,
      work_item_id: address.workItemId,
      comparison_id: comparisonId,
      declaration_digest: declarationDigest,
    },
    { workspace: scope.workspace },
  );
  return record;
}
