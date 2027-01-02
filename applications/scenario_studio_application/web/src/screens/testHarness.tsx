// Test only: a signed-in screen over a fake transport of API v1. Fixtures use the reference scenario REF-1.
import { cleanup, configure, fireEvent, render, screen } from "@testing-library/react";
import { useEffect, type ReactNode } from "react";
import { MemoryRouter } from "react-router";
import { afterEach, vi } from "vitest";
import type { OperationBody, OperationName } from "../api/client";
import { named } from "../language/translated.testing";
import { SessionProvider, useSession } from "../auth/session";
import type { Schemas } from "./shared/api";
import { DraftProvider } from "./shared/drafts";

// A large screen needs more than the default second while other test files run beside it.
configure({ asyncUtilTimeout: 4000 });

export const digest = (char: string) => `sha256:${char.repeat(64)}`;
export const NEVER = Symbol("never answers");

class Refusal {
  constructor(
    readonly code: string,
    readonly message: string,
    readonly status: number,
  ) {}
}
export const refuse = (code: string, message: string, status: number) => new Refusal(code, message, status);
export const notPermitted = () => refuse("sfx.approval.not_permitted", "You may not do this here.", 403);

export type Handlers = { [N in OperationName]?: (body: OperationBody<N>) => unknown };

export interface Call {
  operation: OperationName;
  body: Record<string, unknown>;
}

export function renderSignedIn(node: ReactNode, handlers: Handlers): Call[] {
  const calls: Call[] = [];
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    const operation = (url.split("?")[0] ?? "").replace("/v1/sfx/", "") as OperationName;
    const body = JSON.parse(init.body as string) as Record<string, unknown>;
    calls.push({ operation, body });
    const handler = handlers[operation] as ((value: unknown) => unknown) | undefined;
    const record = handler ? await handler(body) : refuse("sfx.test.unexpected", `unexpected ${operation}`, 500);
    if (record === NEVER) {
      return new Promise<Response>(() => {});
    }
    if (record instanceof Refusal) {
      return Response.json({ "sfx.error": { code: record.code, message: record.message } }, { status: record.status });
    }
    return Response.json({ operation_id: operation, schema_id: "sfx.test.v1", canonical_digest: digest("9"), record });
  });
  render(
    <MemoryRouter>
      <SessionProvider>
        <DraftProvider>
          <SignedIn>{node}</SignedIn>
        </DraftProvider>
      </SessionProvider>
    </MemoryRouter>,
  );
  return calls;
}

function SignedIn({ children }: { children: ReactNode }) {
  const { signedIn, signIn } = useSession();
  useEffect(() => signIn("unit-token", "ws-1"), [signIn]);
  return signedIn ? children : null;
}

export function installDom() {
  // jsdom has no modal dialog.
  HTMLDialogElement.prototype.showModal = function showModal() {
    this.open = true;
  };
  HTMLDialogElement.prototype.close = function close() {
    this.open = false;
  };
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });
}

/** A button by its text; an authority badge may follow it in the accessible name. */
export const button = (name: string | RegExp) =>
  screen.getByRole("button", {
    name: typeof name === "string" ? new RegExp(`^${name}( ?L[0-2])?$`) : name,
  });
export const click = (name: string | RegExp) => fireEvent.click(button(name));
export const type = (label: string | RegExp, value: string, index = 0) =>
  fireEvent.change(screen.getAllByLabelText(label)[index] as HTMLElement, { target: { value } });

export function typeRunIds() {
  type(named("Mission ID"), "mission-1");
  type(named("Candidate ID"), "candidate-1");
  type(named("Run ID"), "run-1");
}

const common = {
  scenario_id: "REF-1",
  tenant_id: "tenant-1",
  workspace_id: "ws-1",
  work_item_id: "work-1",
  created_at: "2026-01-02T03:04:05.000000Z",
  created_by: { actor_kind: "HUMAN", principal_id: "anna" },
} as const;

export const artifact = (kind: string, latest_version = 1, part = ""): Schemas["ArtifactSummary"] => ({
  artifact_id: part ? `sfx:REF-1:${kind}:${part}` : `sfx:REF-1:${kind}`,
  kind,
  latest_version,
});

export const artifacts =
  (...items: Schemas["ArtifactSummary"][]) =>
  (): Schemas["ArtifactListView"] => ({ scenario_id: "REF-1", artifacts: items, next_after_artifact_id: null });

export const lifecycle: Schemas["ScenarioLifecycleRecord"] = {
  door: null,
  ...common,
  actor: common.created_by,
  artifact_id: "sfx:REF-1:lifecycle",
  canonical_digest: digest("1"),
  decision_binding_ref: null,
  engineering_job_ref: null,
  event_kind: "TRANSITION",
  evidence_refs: [],
  from: "SPECIFIED",
  intervention_class: "AUTOMATED",
  legacy_lifecycle_projection: null,
  previous_record_digest: null,
  reason: null,
  schema_version: "sfx.scenario_lifecycle_record.v1",
  sequence: 4,
  subject_artifact_ref: null,
  to: "BLUEPRINTED",
  version: 4,
};

export const specification = (overrides: Partial<Schemas["BusinessScenarioSpecification"]> = {}) =>
  ({
    ...common,
    artifact_id: "sfx:REF-1:specification",
    canonical_digest: digest("2"),
    schema_version: "sfx.business_scenario_specification.v1",
    scenario_slug: "invoices",
    version: 1,
    title: "Invoice intake",
    objective: "Route invoices",
    authority_level_requested: "L1",
    acceptance_criteria: [],
    actors: [],
    inputs: [],
    outputs: [],
    integrations_required: [],
    business_rules: [{ rule_id: "R1", statement: "Over 5000 goes to a person", deterministic: true }],
    decision_points: [{ decision_id: "D1", description: "Payment release", requires_human_approval: true }],
    non_functional: { latency_p95_target_ms: null, volume_per_day: 40 },
    discovery_record_ref: {
      schema_id: "sfx.discovery_record.v1",
      artifact_id: "sfx:REF-1:discovery",
      version: 1,
      canonical_digest: digest("3"),
    },
    field_provenance: { business_rules: "ANSWERED", objective: "MANUAL_EDIT", decision_points: "INFERRED" },
    ...overrides,
  }) as Schemas["BusinessScenarioSpecification"];

const reference = (kind: string, char: string): Schemas["ArtifactVersionRef"] => ({
  schema_id: `sfx.${kind}.v1`,
  artifact_id: `sfx:REF-1:${kind}`,
  version: 1,
  canonical_digest: digest(char),
});

export const rule = (overrides: Partial<Schemas["RuleCheck"]> = {}): Schemas["RuleCheck"] => ({
  requirement_id: "R1",
  kind: "BUSINESS_RULE",
  text: "Over 5000 goes to a person",
  binding_id: null,
  binding_status: "NOT_BOUND_YET",
  capability_id: null,
  reuse_class: null,
  test_ids: [],
  test_note: "no test case is linked",
  ...overrides,
});

export const ruleChecks = (rules: Schemas["RunRuleCheck"][]): Schemas["RuleCheckListView"] => ({
  scenario_id: "REF-1",
  run_id: "run-1",
  blueprint_ref: reference("blueprint", "6"),
  rules,
});

export const preview = (
  overrides: Partial<Schemas["SpecificationPreviewView"]> = {},
): Schemas["SpecificationPreviewView"] => ({
  scenario_id: "REF-1",
  discovery_record_ref: reference("discovery", "3"),
  document: { title: "Invoice intake" },
  issues: [],
  notices: [],
  pending_question_id: null,
  previous_run: null,
  rule_checks: [rule()],
  statements: [],
  ...overrides,
});

/** One recorded run with one business evaluation, as the list of runs names it. */
export const recordedRun = (overrides: Partial<Schemas["SandboxRunSummary"]> = {}): Schemas["SandboxRunSummary"] => ({
  run_id: "run-7",
  blueprint_digest: digest("6"),
  blueprint_version: 1,
  code_verdict: "PASSED",
  evaluations: [
    { mission_id: "mission-7", candidate_id: "candidate-7", business_verdict: "FAIL", report_ref: reference("evaluation-report", "a") },
  ],
  evidence_ref: "sandbox-run:run-7",
  finished_at: "2026-01-02T03:05:05.000000Z",
  isolation: null,
  job_id: null,
  job_ids: overrides.job_id ? [overrides.job_id] : [],
  record_ref: reference("sandbox-run", "b"),
  result_label: null,
  run_report_ref: null,
  safety_report_ref: null,
  started_at: "2026-01-02T03:04:05.000000Z",
  ...overrides,
});

/** Reads answered for one scenario: the artifacts and, per artifact id, the record. */
export function store(records: Record<string, unknown>): Handlers {
  const all: Record<string, unknown> = { "sfx:REF-1:lifecycle": lifecycle, ...records };
  return {
    list_artifacts: artifacts(
      ...Object.keys(all).map((id) => ({ artifact_id: id, kind: id.split(":")[2] ?? "", latest_version: 1 })),
    ),
    read_version: (body) => all[body.artifact_id],
    list_scenarios: () => ({ workspace_id: "ws-1", scenarios: [], next_after_scenario_id: null }),
    list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [], unfinished: [], next_after_id: null }),
    list_missions: () => ({ scenario_id: "REF-1", missions: [], next_after_id: null }),
    list_candidates: () => ({ scenario_id: "REF-1", candidates: [], next_after_id: null }),
    read_rule_checks: () => ruleChecks([]),
    read_statement_sources: (): Schemas["StatementSourceListView"] => ({
      scenario_id: "REF-1",
      specification_ref: reference("specification", "2"),
      statements: [
        { list_name: "business_rules", entry_id: "R1", text: "Over 5000 goes to a person", source: "ANSWERED", turn_index: null },
        { list_name: "decision_points", entry_id: "D1", text: "Payment release", source: "INFERRED", turn_index: null },
      ],
    }),
    preview_specification: () => preview(),
  };
}
