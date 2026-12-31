// Reads of the approval operations. No rule of the domain is applied here.
import { readVersion, type Door } from "../common-c/reads";
import { readSources, type Sources } from "../common-c/statements";
import type {
  ApprovalPackage,
  Blueprint,
  BlueprintDiff,
  Decision,
  PendingApproval,
  Rejection,
  Specification,
} from "../common-c/types";

export async function readPackage(door: Door, scenarioId: string, version: number): Promise<ApprovalPackage> {
  const { record } = await door.client.call(
    "read_approval_package",
    { workspace_id: door.workspace, scenario_id: scenarioId, version },
    { workspace: door.workspace },
  );
  return record;
}

export interface Reviewed {
  pack: ApprovalPackage;
  specification: Specification;
  blueprint: Blueprint;
  sources: Sources;
  diff: BlueprintDiff | null;
}

/** The package and the records it names: the summary of exactly this design and the changes since the approved one. */
export async function readReviewed(door: Door, scenarioId: string, version: number): Promise<Reviewed> {
  const pack = await readPackage(door, scenarioId, version);
  const blueprint = await readVersion<Blueprint>(door, scenarioId, pack.artifact_ref.artifact_id, version);
  const spec = blueprint.specification_ref;
  const specification = await readVersion<Specification>(door, scenarioId, spec.artifact_id, spec.version);
  const sources = await readSources(door, scenarioId, spec.version, specification.discovery_record_ref);
  let diff: BlueprintDiff | null = null;
  if (pack.previous_approved_ref) {
    const { record } = await door.client.call(
      "diff_blueprint",
      {
        workspace_id: door.workspace,
        scenario_id: scenarioId,
        from_version: pack.previous_approved_ref.version,
        to_version: version,
      },
      { workspace: door.workspace },
    );
    diff = record;
  }
  return { pack, specification, blueprint, sources, diff };
}

const PAGE = 100;

export async function listPending(door: Door): Promise<PendingApproval[]> {
  const found: PendingApproval[] = [];
  let after: string | null = null;
  do {
    const { record }: { record: { pending: PendingApproval[]; next_after_scenario_id: string | null } } =
      await door.client.call(
        "list_pending_approvals",
        { workspace_id: door.workspace, after_scenario_id: after, limit: PAGE },
        { workspace: door.workspace },
      );
    found.push(...record.pending);
    after = record.next_after_scenario_id;
  } while (after);
  return found;
}

export async function listDesignApprovals(door: Door): Promise<Decision[]> {
  const found: Decision[] = [];
  let after: string | null = null;
  do {
    const { record }: { record: { approvals: Decision[]; next_after_binding_id: string | null } } =
      await door.client.call(
        "list_approvals",
        { workspace_id: door.workspace, scenario_id: null, after_binding_id: after, limit: PAGE },
        { workspace: door.workspace },
      );
    found.push(...record.approvals);
    after = record.next_after_binding_id;
  } while (after);
  return found.filter((item) => item.approval_kind === "BLUEPRINT_APPROVAL");
}

export async function listRejections(door: Door): Promise<Rejection[]> {
  const found: Rejection[] = [];
  let after: string | null = null;
  do {
    const { record }: { record: { rejections: Rejection[]; next_after_rejection_id: string | null } } =
      await door.client.call(
        "list_rejections",
        { workspace_id: door.workspace, scenario_id: null, after_rejection_id: after, limit: PAGE },
        { workspace: door.workspace },
      );
    found.push(...record.rejections);
    after = record.next_after_rejection_id;
  } while (after);
  return found;
}

const designBindings = (pack: ApprovalPackage) =>
  pack.approvals.filter((item) => item.approval_kind === "BLUEPRINT_APPROVAL");

/** Only a binding the decision records confirm is an approval. */
export const designApproval = (pack: ApprovalPackage) =>
  designBindings(pack).find((item) => item.verdict === "APPROVED");

export const unverifiedApproval = (pack: ApprovalPackage) =>
  designApproval(pack) ? undefined : designBindings(pack)[0];

/** A version can be decided once, and only while it is the newest one. */
export const isOpen = (pack: ApprovalPackage) =>
  pack.status === "CURRENT" && !pack.rejection && !designApproval(pack);
