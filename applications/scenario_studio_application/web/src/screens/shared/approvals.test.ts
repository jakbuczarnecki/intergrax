import { describe, expect, it } from "vitest";
import { designApproval, listApprovals } from "./approvals";
import type { Door } from "./reads";
import type { ApprovalPackage, Decision } from "./types";

const binding = (binding_id: string, approval_kind: string, verdict: string) =>
  ({ binding_id, approval_kind, verdict }) as unknown as Decision;

describe("reads of approvals", () => {
  it("read every page, for one scenario or for the workspace", async () => {
    const asked: unknown[] = [];
    const call = async (_operation: string, body: { scenario_id: string | null; after_binding_id: string | null }) => {
      asked.push([body.scenario_id, body.after_binding_id]);
      return body.after_binding_id
        ? { record: { approvals: [binding("b2", "DOSSIER_EXPORT", "APPROVED")], next_after_binding_id: null } }
        : { record: { approvals: [binding("b1", "BLUEPRINT_APPROVAL", "APPROVED")], next_after_binding_id: "b1" } };
    };
    const door = { client: { call }, workspace: "w" } as unknown as Door;

    const found = await listApprovals(door, null);
    expect(found.map((item) => item.binding_id)).toEqual(["b1", "b2"]);
    await listApprovals(door, "REF-1");
    expect(asked).toEqual([
      [null, null],
      [null, "b1"],
      ["REF-1", null],
      ["REF-1", "b1"],
    ]);
  });

  it("take only a confirmed approval of the design for its approval", () => {
    const pack = (approvals: Decision[]) => ({ approvals }) as unknown as ApprovalPackage;
    const unverified = binding("b1", "BLUEPRINT_APPROVAL", "UNVERIFIED");
    const exported = binding("b2", "DOSSIER_EXPORT", "APPROVED");
    const approved = binding("b3", "BLUEPRINT_APPROVAL", "APPROVED");

    expect(designApproval(pack([unverified, exported]))).toBeUndefined();
    expect(designApproval(pack([unverified, exported, approved]))).toBe(approved);
  });
});
