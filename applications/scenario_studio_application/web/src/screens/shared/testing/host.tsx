// Test double of API v1 for component tests only; no product code imports this file.
import { LanguageProvider } from "../../../language/context";
import { named } from "../../../language/translated.testing";
import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { vi } from "vitest";
import { App } from "../../../App";
import { SessionProvider } from "../../../auth/session";
import type { StatementSource } from "../statements";
import type {
  ArtifactSummary,
  Blueprint,
  Discovery,
  IntegrationPlan,
  Problem,
  Resolution,
  ScenarioSummary,
  Specification,
} from "../types";

export class Refusal {
  constructor(
    readonly status: number,
    readonly code: string,
    readonly message: string,
  ) {}
}

type Body = Record<string, unknown>;
export type Handlers = Record<string, (body: Body) => unknown>;

export function serve(handlers: Handlers) {
  const calls: { operation: string; body: Body }[] = [];
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    const operation = url.split("?")[0]?.split("/").at(-1) ?? "";
    const body = JSON.parse(String(init.body)) as Body;
    calls.push({ operation, body });
    const handler = handlers[operation];
    const result = handler ? await handler(body) : new Refusal(404, "sfx.operation.unknown", "no such operation");
    if (result instanceof Refusal) {
      return new Response(JSON.stringify({ "sfx.error": { code: result.code, message: result.message } }), {
        status: result.status,
      });
    }
    return new Response(JSON.stringify({ record: result }), { status: 200 });
  });
  return calls;
}

export function open(path: string, workspace = "ws-1") {
  render(
    <LanguageProvider>
        <MemoryRouter initialEntries={[path]}>
        <SessionProvider>
          <App />
        </SessionProvider>
        </MemoryRouter>
    </LanguageProvider>,
  );
  fireEvent.change(screen.getByLabelText(named("Access token")), { target: { value: "unit-token" } });
  fireEvent.change(screen.getByLabelText(named("Workspace ID")), { target: { value: workspace } });
  fireEvent.click(screen.getByRole("button", { name: named("Sign in") }));
}

const actor = { actor_kind: "HUMAN", principal_id: "anna" } as const;
export const digest = (letter: string) => `sha256:${letter.repeat(64)}`;

const envelope = (artifact: string, version: number, letter: string) => ({
  tenant_id: "t-1",
  workspace_id: "ws-1",
  work_item_id: "wi-1",
  scenario_id: "inv",
  artifact_id: `sfx:inv:${artifact}`,
  version,
  created_at: "2026-12-01T10:00:00.000000Z",
  created_by: actor,
  canonical_digest: digest(letter),
});

export const ref = (artifact: string, version: number, letter: string) => ({
  artifact_id: `sfx:inv:${artifact}`,
  version,
  canonical_digest: digest(letter),
  schema_id: `sfx.${artifact.replaceAll("-", "_")}.v1`,
});

export const summary: ScenarioSummary = {
  title: null,
  scenario_id: "inv",
  work_item_id: "wi-1",
  state: "SPECIFIED",
  version: 3,
  digest: digest("9"),
  last_step: "specification stored",
  last_actor: actor,
  updated_at: "2026-12-01T10:00:00.000000Z",
};

export const problem: Problem = {
  ...envelope("problem-statement", 1, "a"),
  schema_version: "sfx.business_problem_statement.v1",
  problem_text_untrusted: "Invoices arrive <img src=x> by mail.",
  business_objective: "Match invoices",
  domain: "finance",
  language: "en",
  data_classification: "INTERNAL",
  source_door: "STUDIO",
  constraints: [],
  stakeholders: [],
  success_criteria: [],
};

export const discovery: Discovery = {
  ...envelope("discovery", 2, "b"),
  schema_version: "sfx.discovery_record.v1",
  completeness_bp: 6250,
  inferred_facts: [{ fact_id: "assume:1-1", statement: "VAT is 23 percent", source: "INFERRED", confidence_bp: 5000 }],
  open_questions: [],
  problem_statement_ref: ref("problem-statement", 1, "a"),
  turn_recording_ref: null,
  turns: [],
};

export const specification: Specification = {
  ...envelope("specification", 1, "c"),
  schema_version: "sfx.business_scenario_specification.v1",
  scenario_type: null,
  scenario_slug: "invoice_check",
  title: "Match invoices",
  objective: "Match invoices",
  actors: [{ actor_id: "ACT-001", role: "Accountant", kind: "HUMAN" }],
  inputs: [{ input_id: "IN-001", description: "Invoice", data_classification: "INTERNAL" }],
  outputs: [{ output_id: "OUT-001", description: "Booked invoice" }],
  business_rules: [{ rule_id: "BR-001", statement: "Unknown supplier is rejected", deterministic: true }],
  decision_points: [{ decision_id: "DP-001", description: "Amount differs", requires_human_approval: true }],
  integrations_required: [{ integration_id: "INT-001", purpose: "Mailbox", direction: "INBOUND" }],
  non_functional: { latency_p95_target_ms: null, volume_per_day: null },
  acceptance_criteria: [{ criterion_id: "SC-001", statement: "Matched", measured_by: "95 of 100" }],
  authority_level_requested: "L1",
  field_provenance: { objective: "ANSWERED", business_rules: "INFERRED", title: "MANUAL_EDIT" },
  discovery_record_ref: ref("discovery", 2, "b"),
};

/** Only the decision was entered by a person. */
export const statements: StatementSource[] = [
  { list_name: "business_rules", entry_id: "BR-001", text: "Unknown supplier is rejected", source: "INFERRED", turn_index: null },
  { list_name: "decision_points", entry_id: "DP-001", text: "Amount differs", source: "ANSWERED", turn_index: null },
  { list_name: "acceptance_criteria", entry_id: "SC-001", text: "Matched", source: "ANSWERED", turn_index: null },
  { list_name: "integrations_required", entry_id: "INT-001", text: "Mailbox (the scenario only reads from it)", source: "ANSWERED", turn_index: null },
  { list_name: "actors", entry_id: "ACT-001", text: "Accountant (this is a person)", source: "ANSWERED", turn_index: null },
];

export const report: Resolution = {
  ...envelope("capability-resolution", 1, "d"),
  schema_version: "sfx.capability_resolution_report.v1",
  inventory_ref: { inventory_id: "inv-1", digest: digest("1") } as unknown as Resolution["inventory_ref"],
  specification_ref: ref("specification", 1, "c"),
  unresolved_count: 1,
  resolutions: [
    {
      requirement_id: "BR-001",
      capability_id: "rules.engine",
      resolution: "REUSE_AS_IS",
      rationale: "found",
      evidence_ref: null,
    },
    {
      requirement_id: "DP-001",
      capability_id: null,
      resolution: "UNRESOLVED",
      rationale: "nothing was searched",
      evidence_ref: null,
    },
  ],
};

export const blueprint: Blueprint = {
  ...envelope("blueprint", 1, "e"),
  schema_version: "sfx.scenario_blueprint.v1",
  scenario_type: null,
  agents: [],
  authority_level: "L1",
  capability_bindings: [
    {
      binding_id: "bind:BR-001",
      requirement_id: "BR-001",
      capability_id: "rules.engine",
      resolution: "REUSE_AS_IS",
      configuration_ref: null,
    },
  ],
  environment_profile: "LAB",
  integration_plan_ref: null,
  link_declaration_ref: null,
  resolution_report_ref: ref("capability-resolution", 1, "d"),
  scenario_slug: "invoice_check",
  specification_ref: ref("specification", 1, "c"),
  test_plan_ref: null,
  tool_allowlist: [],
  workspace_path: "applications/invoice_check_scenario/",
};

export const plan: IntegrationPlan = {
  ...envelope("integration-plan", 1, "f"),
  schema_version: "sfx.integration_setup_plan.v1",
  blueprint_ref: ref("blueprint", 1, "e"),
  integrations: [
    {
      integration_id: "INT-001",
      kind: "FIXTURE_ADAPTER",
      adapter_ref: "mail-fixture",
      settings: {},
      secret_refs: [{ name: "mail_ref", secret_ref: "secretref:lab/mail" }],
      network_egress: { mode: "DENY_ALL", allowlist: [] },
      prod_q_required: false,
    },
  ],
};

const RECORDS: Record<string, { version: number }> = {
  "problem-statement": problem,
  discovery,
  specification,
  "capability-resolution": report,
  blueprint,
  "integration-plan": plan,
};

/** A host that holds one scenario with the named records. */
export function scenarioHost(kinds: string[] = Object.keys(RECORDS), extra: Handlers = {}): Handlers {
  const artifacts: ArtifactSummary[] = kinds.map((kind) => ({
    kind,
    artifact_id: `sfx:inv:${kind}`,
    latest_version: RECORDS[kind]?.version ?? 1,
  }));
  const kindOf = (body: Body) => String(body["artifact_id"]).split(":")[2] ?? "";
  return {
    list_scenarios: () => ({ workspace_id: "ws-1", scenarios: [summary], next_after_scenario_id: null }),
    list_artifacts: () => ({ scenario_id: "inv", artifacts, next_after_artifact_id: null }),
    read_version: (body) => RECORDS[kindOf(body)],
    list_versions: (body) => {
      const record = RECORDS[kindOf(body)] as Specification;
      return {
        versions: [
          {
            artifact_ref: ref(kindOf(body), record.version, record.canonical_digest.at(-1) ?? "0"),
            created_at: record.created_at,
            created_by: record.created_by,
          },
        ],
        next_after_version: null,
      };
    },
    read_interview: () => ({
      scenario_id: "inv",
      discovery_ref: kinds.includes("discovery") ? ref("discovery", 2, "b") : null,
      completeness_bp: 6250,
      next_question_id: null,
      next_question_text: null,
      open_questions: [],
      open_assumptions: kinds.includes("discovery") ? discovery.inferred_facts : [],
      model_assistance: { configured: false, provider: null, model: null },
    }),
    read_statement_sources: () => ({
      scenario_id: "inv",
      specification_ref: ref("specification", 1, "c"),
      statements,
    }),
    ...extra,
  };
}
