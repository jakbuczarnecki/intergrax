// Reads of the approvals of a scenario that more than one screen needs. No rule of the domain is applied here.
import type { Door } from "./reads";
import type { ApprovalPackage, Decision } from "./types";

const PAGE = 100;

/** Every recorded approval of one scenario, or with `null` of the whole workspace. */
export async function listApprovals(door: Door, scenarioId: string | null): Promise<Decision[]> {
  const found: Decision[] = [];
  let after: string | null = null;
  do {
    const { record }: { record: { approvals: Decision[]; next_after_binding_id: string | null } } =
      await door.client.call(
        "list_approvals",
        { workspace_id: door.workspace, scenario_id: scenarioId, after_binding_id: after, limit: PAGE },
        { workspace: door.workspace },
      );
    found.push(...record.approvals);
    after = record.next_after_binding_id;
  } while (after);
  return found;
}

export async function readPackage(door: Door, scenarioId: string, version: number): Promise<ApprovalPackage> {
  const { record } = await door.client.call(
    "read_approval_package",
    { workspace_id: door.workspace, scenario_id: scenarioId, version },
    { workspace: door.workspace },
  );
  return record;
}

export const designBindings = (pack: ApprovalPackage) =>
  pack.approvals.filter((item) => item.approval_kind === "BLUEPRINT_APPROVAL");

/** Only a binding the decision records confirm is an approval. */
export const designApproval = (pack: ApprovalPackage) =>
  designBindings(pack).find((item) => item.verdict === "APPROVED");
