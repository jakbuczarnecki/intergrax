import { listApprovals } from "../shared/approvals";
import { latestOfKind, listArtifacts, listVersions, ofKind, type Schemas, type Scope } from "../shared/api";
import { kindWords, label } from "../shared/words";
import { interviewState, readSources, type InterviewState } from "../shared/statements";

export type Spec = Schemas["BusinessScenarioSpecification"];

export const DOCUMENTS = ["specification", "blueprint"] as const;

export type Version = Schemas["VersionSummary"] & { kind: (typeof DOCUMENTS)[number]; document: string };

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
  for (const kind of DOCUMENTS) {
    for (const artifact of ofKind(artifacts, kind)) {
      const document = label(kindWords(kind));
      versions.push(...(await listVersions(scope, artifact.artifact_id)).map((item) => ({ ...item, kind, document })));
    }
  }
  const [spec] = await latestOfKind<Spec>(scope, artifacts, "specification");
  return {
    spec,
    interview: await readInterview(scope, artifacts),
    sources: spec ? await readSources(scope, scope.scenarioId, spec.version, spec.discovery_record_ref) : null,
    versions,
    approvals: await listApprovals(scope, scope.scenarioId),
  };
}
