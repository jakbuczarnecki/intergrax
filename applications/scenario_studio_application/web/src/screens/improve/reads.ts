import { latestOfKind, listArtifacts, listVersions, ofKind, type Schemas, type Scope } from "../shared/api";
import { interviewState, readSources, type InterviewState } from "../shared/statements";

export type Spec = Schemas["BusinessScenarioSpecification"];

export type Version = Schemas["VersionSummary"] & { document: string };

export async function listApprovals({ client, workspace, scenarioId }: Scope): Promise<Schemas["ApprovalSummary"][]> {
  const found: Schemas["ApprovalSummary"][] = [];
  let after: string | null = null;
  do {
    const { record }: { record: Schemas["ApprovalListView"] } = await client.call(
      "list_approvals",
      { workspace_id: workspace, scenario_id: scenarioId, after_binding_id: after, limit: 100 },
      { workspace },
    );
    found.push(...record.approvals);
    after = record.next_after_binding_id;
  } while (after);
  return found;
}

/** The interview as it is stored now, `null` when there is none. */
async function readInterview(scope: Scope, artifacts: Awaited<ReturnType<typeof listArtifacts>>) {
  const [record] = await latestOfKind<Schemas["DiscoveryRecord"]>(scope, artifacts, "discovery");
  return interviewState(record);
}

export async function latestBase(scope: Scope): Promise<{ digest: string | undefined; interview: InterviewState | null }> {
  const artifacts = await listArtifacts(scope);
  const [spec] = await latestOfKind<Spec>(scope, artifacts, "specification");
  return { digest: spec?.canonical_digest, interview: await readInterview(scope, artifacts) };
}

export async function readImprove(scope: Scope) {
  const artifacts = await listArtifacts(scope);
  const versions: Version[] = [];
  for (const [kind, document] of [
    ["specification", "Specification"],
    ["blueprint", "Blueprint"],
  ] as const) {
    for (const artifact of ofKind(artifacts, kind)) {
      versions.push(...(await listVersions(scope, artifact.artifact_id)).map((item) => ({ ...item, document })));
    }
  }
  const [spec] = await latestOfKind<Spec>(scope, artifacts, "specification");
  return {
    spec,
    interview: await readInterview(scope, artifacts),
    sources: spec ? await readSources(scope, scope.scenarioId, spec.version, spec.discovery_record_ref) : null,
    versions,
    approvals: await listApprovals(scope),
  };
}
