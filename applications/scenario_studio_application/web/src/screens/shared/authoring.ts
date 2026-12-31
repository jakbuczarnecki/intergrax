// What the forms of the build path read before they send. Every value is the server's; none is derived here.
import { designApproval, readPackage } from "../approvals/reads";
import { latestOfKind, listArtifacts, ofKind, readVersion, type Schemas, type Scope } from "./api";

export type Caller = Schemas["PrincipalRef"];

/**
 * The person signed in, as the service names them. The preview of a summary writes nothing and names its caller as the
 * author of the document it would store.
 */
export async function readCaller(scope: Scope, specification: Schemas["BusinessScenarioSpecification"]): Promise<Caller> {
  const { record } = await scope.client.call(
    "preview_specification",
    {
      workspace_id: scope.workspace,
      scenario_id: scope.scenarioId,
      scenario_slug: specification.scenario_slug,
      edits: null,
    },
    { workspace: scope.workspace },
  );
  return record.document["created_by"] as unknown as Caller;
}

export interface ApprovedDesign {
  blueprint: Schemas["ScenarioBlueprint"];
  specification: Schemas["BusinessScenarioSpecification"];
  /** `undefined` while the newest version has no confirmed approval. */
  approval: Schemas["ApprovalSummary"] | undefined;
  testPlan: Schemas["ScenarioTestPlan"] | undefined;
  /** The number of the next version of the test plan. */
  nextPlanVersion: number;
}

export async function readApprovedDesign(scope: Scope): Promise<ApprovedDesign | null> {
  const artifacts = await listArtifacts(scope);
  const [blueprint] = await latestOfKind<Schemas["ScenarioBlueprint"]>(scope, artifacts, "blueprint");
  if (!blueprint) {
    return null;
  }
  const spec = blueprint.specification_ref;
  const [testPlan] = await latestOfKind<Schemas["ScenarioTestPlan"]>(scope, artifacts, "test-plan");
  return {
    blueprint,
    specification: await readVersion(scope, spec.artifact_id, spec.version),
    approval: designApproval(await readPackage(scope, scope.scenarioId, blueprint.version)),
    testPlan,
    nextPlanVersion: (ofKind(artifacts, "test-plan")[0]?.latest_version ?? 0) + 1,
  };
}

export const versionRef = (record: {
  schema_version: string;
  artifact_id: string;
  version: number;
  canonical_digest: string;
}): Schemas["ArtifactVersionRef"] => ({
  schema_id: record.schema_version,
  artifact_id: record.artifact_id,
  version: record.version,
  canonical_digest: record.canonical_digest,
});
