// Test only: an approved design of the reference scenario, for the forms of the build path.
import { blueprint } from "./common-c/testing/host";
import { digest, lifecycle, preview, specification, store, type Handlers } from "./testHarness";

export const caller = { actor_kind: "HUMAN", principal_id: "anna" } as const;

export const designBlueprint = {
  ...blueprint,
  scenario_id: "REF-1",
  workspace_id: "workspace-a",
  scenario_slug: "invoices",
  artifact_id: "sfx:REF-1:blueprint",
  canonical_digest: digest("6"),
  schema_version: "sfx.scenario_blueprint.v1",
  version: 1,
  tenant_id: "tenant-1",
  work_item_id: "work-1",
  workspace_path: "applications/invoices_scenario/",
  specification_ref: {
    schema_id: "sfx.business_scenario_specification.v1",
    artifact_id: "sfx:REF-1:specification",
    version: 1,
    canonical_digest: digest("2"),
  },
};

export const designPlan = {
  artifact_id: "sfx:REF-1:test-plan",
  canonical_digest: digest("5"),
  schema_version: "sfx.scenario_test_plan.v1",
  version: 1,
  blueprint_ref: { canonical_digest: digest("6") },
  test_cases: [],
};

const approval = {
  approval_kind: "BLUEPRINT_APPROVAL",
  approver: { actor_kind: "HUMAN", principal_id: "maria" },
  binding_id: "bind-1",
  decided_at: "2026-01-02T03:04:05.000000Z",
  verdict: "APPROVED",
};

/** The reads of an approved design; `withPlan` adds the test plan of that design. */
export function approvedDesign(withPlan: boolean, extra: Handlers = {}): Handlers {
  return {
    ...store({
      "sfx:REF-1:lifecycle": { ...lifecycle, to: "APPROVED" },
      "sfx:REF-1:blueprint": designBlueprint,
      "sfx:REF-1:specification": specification({
        acceptance_criteria: [{ criterion_id: "AC-1", statement: "Routed", measured_by: "every case" }],
      }),
      ...(withPlan ? { "sfx:REF-1:test-plan": designPlan } : {}),
    }),
    read_approval_package: () => ({ approvals: [approval] }) as never,
    preview_specification: () => preview({ document: { created_by: caller } }),
    ...extra,
  };
}
