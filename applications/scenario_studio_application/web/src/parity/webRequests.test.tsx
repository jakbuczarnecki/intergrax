// Web parity (SFS-W4-02 PC-4): every operation the web sends, captured from the real screens.
// The fixture is replayed by `tests/parity/test_pc4_web.py`; update it with `vitest run -u`.
// The walk runs once in every language of the interface: the requests must be the same ones.
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import schema from "../api/schema.gen.ts?raw";
import { named } from "../language/translated.testing";
import { approvedDesign } from "../screens/buildPath.fixtures";
import { open, discovery, ref, scenarioHost, summary } from "../screens/shared/testing/host";
import { digest, installDom, lifecycle, recordedRun, store, typeRunIds } from "../screens/testHarness";

installDom();
vi.setConfig({ testTimeout: 60_000 });

const WORKSPACE = "workspace-a";

interface Sent {
  operation: string;
  method: string;
  path: string;
  body: unknown;
}

type Handlers = Record<string, (body: Record<string, unknown>) => unknown>;

const FIXTURE = "../../../tests/parity/web_requests.json";

let captured: Sent[] = [];
let handlers: Handlers = {};

const sorted = (value: unknown): unknown => {
  if (Array.isArray(value)) {
    return value.map(sorted);
  }
  if (typeof value === "object" && value !== null) {
    const record = value as Record<string, unknown>;
    return Object.fromEntries(Object.keys(record).sort().map((key) => [key, sorted(record[key])]));
  }
  return value;
};

/** Member names at every depth: two requests of one shape are one entry. */
const shape = (value: unknown): unknown => {
  if (Array.isArray(value)) {
    return value.map(shape);
  }
  if (typeof value === "object" && value !== null) {
    return Object.entries(value).map(([key, item]) => [key, shape(item)]);
  }
  return value === null ? null : typeof value;
};

/** One screen over a fake host; a read without a handler is refused, the request is captured all the same. */
function visit(path: string, host: object) {
  cleanup();
  handlers = host as Handlers;
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    const [pathname = ""] = url.split("?");
    const operation = pathname.split("/").at(-1) ?? "";
    const body = JSON.parse(String(init.body)) as Record<string, unknown>;
    captured.push({ operation, method: init.method ?? "GET", path: url, body: sorted(body) });
    const handler = handlers[operation];
    if (!handler) {
      return Response.json({ "sfx.error": { code: "sfx.test.unexpected", message: operation } }, { status: 500 });
    }
    return Response.json({
      operation_id: operation,
      schema_id: "sfx.test.v1",
      canonical_digest: digest("9"),
      record: handler(body),
    });
  });
  open(path, WORKSPACE);
}

const sent = (operation: string) =>
  waitFor(() => expect(captured.map((item) => item.operation)).toContain(operation), { timeout: 5000 });

const onPage = () => `\nPage: ${document.body.textContent?.slice(0, 1500)}`;

/** A button by its text; the level mark beside some buttons is part of the accessible name. */
/** The label of a field of a case: the name of the case and the name of the field, each in the chosen language. */
const caseField = (title: string, field: string) =>
  new RegExp(`^${named(title).source.slice(1, -1)}: ${named(field).source.slice(1, -1)}$`);

async function press(text: string | RegExp) {
  const name = typeof text === "string" ? named(text, "( ?L\\d)?") : text;
  const button = await screen.findByRole("button", { name }, { timeout: 5000 }).catch((error) => {
    throw new Error(`no button ${String(name)}${onPage()}`, { cause: error });
  });
  await waitFor(() => expect(button.getAttribute("aria-disabled"), `${String(name)} is disabled`).not.toBe("true"), { timeout: 5000 });
  fireEvent.click(button);
}

async function fill(label: string | RegExp, value: string) {
  const name = typeof label === "string" ? named(label) : label;
  fireEvent.change(await screen.findByLabelText(name, {}, { timeout: 5000 }), { target: { value } });
}

const anna = { actor_kind: "HUMAN", principal_id: "anna" };

const operations = [...schema.matchAll(/^ {4}"\/v1\/sfx\/([a-z_]+)": \{/gm)].map((match) => match[1] as string);
const sources = import.meta.glob<string>(
  ["../**/*.{ts,tsx}", "!../**/*.test.{ts,tsx}", "!../**/testing/**", "!../**/testHarness.tsx", "!../api/schema.gen.ts"],
  { query: "?raw", import: "default", eager: true },
);

describe.each([
  ["en", "en-US"],
  ["pl", "pl-PL"],
] as const)("the requests of the web in %s", (language, browser) => {
  beforeAll(() => {
    captured = [];
    vi.spyOn(navigator, "languages", "get").mockReturnValue([browser]);
    // Generated IDs and request times are part of the bodies, so the clock stands still.
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-01-02T03:04:05Z"));
  });
  afterAll(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("opens a scenario and describes the problem", async () => {
    visit("/new", scenarioHost(["problem-statement"]));
    await fill("Scenario ID", "inv");
    await fill("The business problem", "Sort invoices");
    await fill("What should be achieved", "Sorted");
    await fill("Business area", "finance");
    await fill("Work item ID", "wi-1");
    await press("Open the scenario");
    await sent("open_scenario");

    visit("/", scenarioHost());
    await sent("list_scenarios");
    visit("/scenarios/inv", scenarioHost());
    await sent("resume_session");
    visit("/help", { read_steps: () => ({ steps: [] }) });
    await sent("read_steps");
    visit("/catalog", { catalog_list: () => ({ entries: [] }) });
    await sent("catalog_list");

    visit("/scenarios/inv/describe", scenarioHost(undefined, { intake_sources: () => ({ sources: [] }) }));
    const file = new File(["invented"], "a.txt", { type: "text/plain" });
    // jsdom has no File.arrayBuffer; browsers do.
    Object.assign(file, { arrayBuffer: async () => new TextEncoder().encode("invented").buffer });
    fireEvent.change(await screen.findByLabelText(named("Document file")), { target: { files: [file] } });
    await fill("Upload batch ID", "batch-1");
    fireEvent.click(screen.getByRole("checkbox"));
    await press("Upload");
    await sent("intake_sources");
  });

  it("interviews, understands and configures", async () => {
    const draft = { list_scenarios: () => ({ scenarios: [{ ...summary, state: "DRAFT" }], next_after_scenario_id: null }) };
    const turn = () => ({ discovery, next_question_id: null, next_question_text: null });
    visit("/scenarios/inv/discover", scenarioHost(["problem-statement"], { ...draft, discovery_turn: turn }));
    await press("Start the interview");
    await sent("discovery_turn");

    visit(
      "/scenarios/inv/discover",
      scenarioHost(["problem-statement", "discovery"], {
        ...draft,
        read_interview: () => ({
          scenario_id: "inv",
          discovery_ref: ref("discovery", 2, "b"),
          completeness_bp: 6250,
          next_question_id: "q.actors",
          next_question_text: "Who takes part?",
          open_questions: [],
          open_assumptions: discovery.inferred_facts,
          model_assistance: { configured: false, provider: null, model: null },
        }),
        discovery_turn: turn,
      }),
    );
    await press(/^(This is right|To się zgadza)/);
    await sent("confirm_assumption");
    await fill("Or write what is right", "VAT is 8 percent");
    await press("Save the correction");
    await sent("edit_discovery");
    await fill("Your answer", "Accountant");
    await press("Store answer");

    visit("/scenarios/inv/understand", scenarioHost(["problem-statement", "discovery"]));
    await fill("Short technical name", "invoice_check");
    await press("Preview before saving");
    await sent("preview_specification");

    visit("/scenarios/inv/understand", scenarioHost(undefined));
    await press(/^(Confirm as it stands|Potwierdź bez zmian) \(Unknown supplier/);
    await sent("confirm_statement");

    visit("/scenarios/inv/understand", scenarioHost(undefined));
    await press(/^(This is wrong \(Rules|To się nie zgadza \(Reguły) 1\)$/);
    await fill("Rule", "Unknown supplier goes to a person");
    await press("Save correction");
    await sent("store_specification");

    visit("/scenarios/inv/configure", scenarioHost(undefined));
    await press("Save connections");
    await sent("store_integration_plan");
  });

  it("skips a question of the interview", async () => {
    const view = () => ({
      scenario_id: "inv",
      discovery_ref: ref("discovery", 2, "b"),
      completeness_bp: 6250,
      next_question_id: "q-1",
      next_question_text: "Who receives the invoices?",
      open_questions: [],
      open_assumptions: [],
      model_assistance: { configured: false, provider: null, model: null },
    });
    const turn = () => ({ discovery, next_question_id: null, next_question_text: null });
    visit("/scenarios/inv/discover", scenarioHost(["problem-statement", "discovery"], { read_interview: view, discovery_turn: turn }));
    await press("Skip this question");
    await waitFor(() =>
      expect(captured.some((item) => item.operation === "discovery_turn" && (item.body as { answer: unknown }).answer === null &&
        (item.body as { action: string }).action === "ANSWER")).toBe(true),
    );
  });

  it("composes a design", async () => {
    visit("/scenarios/inv/design", scenarioHost(undefined, { store_blueprint: () => ({ version: 2 }) }));
    fireEvent.click(await screen.findByRole("button", { name: named("Add an agent") }, { timeout: 5000 }));
    await fill("Agent 1: ID", "matcher");
    await fill("Agent 1: what it does", "matches");
    fireEvent.click(screen.getByRole("button", { name: named("Add a tool") }));
    await fill("Tool 1: ID", "rules.engine");
    await fill("Kind of part: Unknown supplier is rejected", "tool");
    await fill("Name of the part: Unknown supplier is rejected", "rules.engine");
    await press("Publish the design version");
    await sent("store_blueprint");
  });

  it("declares the links of a design's summary", async () => {
    const links = () => ({
      schema_version: "sfx.link_declaration_view.v1",
      scenario_id: "inv",
      declaration: null,
      specification_ref: ref("specification", 1, "b"),
      declared_for_current: false,
      other_scenarios: [{ scenario_id: "other-1", offers: [] }],
      next_after_scenario_id: null,
    });
    const links_propose = () => ({
      scenario_id: "inv",
      specification_ref: ref("specification", 1, "b"),
      proposals: [],
    });
    visit("/scenarios/inv/design", scenarioHost(undefined, { links_read: links, links_propose, links_confirm: () => ({}) }));
    await sent("links_propose");
    await press(/^(?:State that there are no links|Stwierdź, że .* nie ma powiązań)/);
    await sent("links_confirm");
  });

  it("plans the tests and submits an approved design", async () => {
    visit("/scenarios/REF-1/test", approvedDesign(false, { plan_tests: () => ({}) }));
    for (const [title, kind] of [
      ["Main case", "POSITIVE"],
      ["Refused case", "NEGATIVE"],
    ] as const) {
      await fill(caseField(title, "kind of case"), kind);
      await fill(caseField(title, "what happens"), "An invoice");
      await fill(caseField(title, "what must come out"), "Routed");
    }
    await press("Make the test plan");
    await sent("plan_tests");

    const host = () =>
      approvedDesign(true, {
        canonicalize: () => ({}),
        submit_engineering: () => ({}),
        prepare_engineering_draft: () => ({
          intent_id: "intent-1",
          text_untrusted: "Build it.",
          operator_id: "anna",
          created_at: "2026-01-02T03:04:05.000000Z",
        }),
        submit_agentic_handoff: () => ({}),
      });
    visit("/scenarios/REF-1/build", host());
    await press("Submit for building");
    await sent("submit_engineering");
    visit("/scenarios/REF-1/build", host());
    await press("Prepare an engineering draft");
    await press("Submit this draft");
    await sent("submit_agentic_handoff");
  });

  it("locks a mission, records an iteration, evaluates, qualifies and certifies", async () => {
    const mission = {
      mission_id: "mission-1",
      goal_digest: digest("2"),
      execution_mode: "MANUAL",
      phase: "GOAL_LOCKED",
      created_at: "2026-01-02T03:04:05.000000Z",
      updated_at: "2026-01-02T03:04:05.000000Z",
      blueprint_version: null,
    };
    const list = (missions: unknown[]) => () => ({ scenario_id: "REF-1", missions, next_after_id: null });
    visit("/scenarios/REF-1/test", approvedDesign(true, { store_mission: () => ({}) }));
    for (const [title, kind] of [
      ["Main case", "POSITIVE"],
      ["Refused case", "NEGATIVE"],
    ] as const) {
      await fill(caseField(title, "kind of case"), kind);
      await fill(caseField(title, "what happens"), "An invoice");
      await fill(caseField(title, "what must come out"), "Routed");
    }
    await fill("How the work is led", "MANUAL");
    await press("Lock the mission");
    fireEvent.click(screen.getByRole("checkbox"));
    await press("Lock goal and cases");
    await sent("store_mission");

    const recorded = {
      list_sandbox_runs: () => ({
        scenario_id: "REF-1",
        runs: [recordedRun({ run_id: "run-1", job_id: "job-1", evaluations: [] })],
        unfinished: [],
        next_after_id: null,
      }),
    };
    const built = {
      ...approvedDesign(true, { record_iteration: () => ({}), evaluate_run: () => ({ criteria: [] }) }),
      ...recorded,
      list_missions: list([mission]),
      list_artifacts: () => ({
        scenario_id: "REF-1",
        artifacts: ["blueprint", "specification", "test-plan", "engineering-job:job-1"].map((part) => ({
          artifact_id: `sfx:REF-1:${part}`,
          kind: part.split(":")[0],
          latest_version: 1,
        })),
        next_after_artifact_id: null,
      }),
    };
    const tested = (extra: object, records: Record<string, unknown> = {}) => ({
      ...store({ "sfx:REF-1:lifecycle": { ...lifecycle, to: "SANDBOX_TESTED" }, ...records }),
      ...recorded,
      ...extra,
    });
    visit("/scenarios/REF-1/test", built);
    await press("Record the iteration");
    await sent("record_iteration");
    typeRunIds();
    const testCase = (case_id: string, kind: string) => ({
      case_id,
      kind,
      description: "An invoice",
      fixture_ref: null,
      expected_outcome: "Routed",
    });
    const content = JSON.stringify({
      specification_ref: ref("specification", 1, "2"),
      criteria: [
        { criterion_id: "AC-1", oracle: testCase("main", "POSITIVE"), adversarial_cases: [testCase("refused", "NEGATIVE")] },
      ],
    });
    const file = new File([content], "cases.json", { type: "application/json" });
    // jsdom has no File.text; browsers do.
    Object.assign(file, { text: async () => content });
    fireEvent.change(screen.getByLabelText(named("File of the acceptance cases")), { target: { files: [file] } });
    await press("Evaluate this run");
    await sent("evaluate_run");

    visit("/scenarios/REF-1/dossier", tested({ record_qualification: () => ({}) }));
    await screen.findByRole("group", { name: named("Which run") });
    typeRunIds();
    await fill("Test plan", "PASS");
    await fill("Verdict", "PASS");
    await press("Record the qualification");
    await sent("record_qualification");

    const qualification = {
      artifact_id: "sfx:REF-1:qualification:sandbox_tested",
      schema_version: "sfx.scenario_qualification_record.v1",
      canonical_digest: digest("7"),
      version: 1,
      qualification_level: "SANDBOX_TESTED",
      verdict: "PASS",
      implementer: anna,
      verifier: null,
      checks: [],
      limitations: [],
    };
    visit(
      "/scenarios/REF-1/dossier",
      tested({ certify_sandbox: () => ({}) }, { "sfx:REF-1:qualification:sandbox_tested": qualification }),
    );
    await press("Certify in the sandbox");
    fireEvent.click(screen.getByRole("checkbox"));
    await press("Certify version 1");
    await sent("certify_sandbox");
  });

  it("chooses the language models", async () => {
    const connection = {
      connection_id: "local",
      provider: "ollama",
      endpoint: null,
      key_reference: null,
      data_classes: ["INTERNAL"],
      timeout_seconds: 120,
      max_retries: 2,
      max_output_tokens: 1024,
    };
    const view = {
      workspace_id: WORKSPACE,
      version: 1,
      connections: [connection],
      assignments: [],
      effective: [{ purpose: "DISCOVERY", source: "NONE", models: [] }],
      history: [],
      providers: [{ provider: "ollama", local: true, default_key_reference: null, known_models: [] }],
      purposes: ["DISCOVERY"],
      data_classes: ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"],
      can_change: true,
      cost: "NOT_MEASURED",
    };
    visit("/models", {
      model_configuration: () => view,
      model_configure: () => ({}),
      model_test: () => ({ connection_id: "local", model: "llama3.1:8b", passed: true, cause: null }),
    });
    await sent("model_configuration");
    await screen.findByRole("heading", { name: named("Models in use") });
    const put = (label: string | RegExp, value: string) =>
      fireEvent.change(screen.getByLabelText(typeof label === "string" ? named(label) : label), { target: { value } });
    put("Name", "second");
    put("Provider", "ollama");
    fireEvent.click(screen.getByRole("checkbox", { name: named("Internal") }));
    await press("Store provider");
    await screen.findByText(/^(The provider second is stored|Dostawcę second zapisano)\.$/);
    put(/^(Model to test at|Model do sprawdzenia u dostawcy) local$/, "llama3.1:8b");
    await press("Test connection");
    await screen.findByText(/^(The model llama3\.1:8b answered|Model llama3\.1:8b odpowiedział)\.$/);
    put(/^(Model: provider|Model: dostawca)$/, "local");
    put(/^(Model: model name|Model: nazwa modelu)$/, "llama3.1:8b");
    await press("Test and assign");
    await screen.findByText(/is assigned|został przypisany/);
    await press(/^(Remove|Usuń) local( ?L\d)?$/);
    await screen.findByText(/^(The provider local is removed|Dostawcę local usunięto)\.$/);
  });

  it("approves and rejects a design", async () => {
    const version = { ...ref("blueprint", 1, "e") };
    const pack = {
      approvals: [],
      artifact_ref: version,
      author: anna,
      authority_level: "L2",
      automatic_decision_points: [],
      business_rules: [],
      contributors: [anna],
      integration_plan: null,
      last_verdict: null,
      previous_approved_ref: version,
      previous_run: null,
      rejection: null,
      required_integrations: [],
      rule_checks: [],
      scenario_id: "inv",
      status: "CURRENT",
      test_plan: null,
      unconfirmed_statements: [],
      specification_notices: [],
      unconfirmed_facts: [],
      unconfirmed_turns: [],
    };
    const host = () =>
      scenarioHost(undefined, {
        list_pending_approvals: () => ({ workspace_id: WORKSPACE, pending: [], next_after_scenario_id: null }),
        list_approvals: () => ({ workspace_id: WORKSPACE, approvals: [], next_after_binding_id: null }),
        list_rejections: () => ({ workspace_id: WORKSPACE, rejections: [], next_after_rejection_id: null }),
        read_approval_package: () => pack,
        diff_blueprint: () => ({ changes: [] }),
      });
    visit("/approvals", host());
    await sent("list_rejections");
    await sent("list_approvals");
    for (const [button, confirm, operation] of [
      ["Approve this version", "Confirm approval", "approve_blueprint"],
      ["Reject this version", "Confirm rejection", "reject_blueprint"],
    ] as const) {
      visit("/approvals/inv/v/1", host());
      await fill("Reason (required)", "Checked");
      await press(button);
      await press(confirm);
      await sent(operation);
    }
  });

  const job = {
    artifact_id: "sfx:REF-1:engineering-job:job-1",
    created_at: "2026-01-02T03:04:05Z",
    attempt: 1,
    max_attempts: 3,
    mode: "DETERMINISTIC_SCAFFOLD",
    job_state: "PENDING",
    failure: null,
    output: {
      package: { package_id: "ref1", package_version: "1.0.0", package_checksum: digest("7") },
      generated_tree_digest: digest("8"),
    },
    sef_job_ref: null,
    handoff_request_ref: { schema_id: "h", artifact_id: "sfx:REF-1:handoff", version: 1, canonical_digest: digest("4") },
  };
  const blueprint = {
    artifact_id: "sfx:REF-1:blueprint",
    canonical_digest: digest("6"),
    schema_version: "sfx.scenario_blueprint.v1",
    version: 1,
  };
  const testPlan = {
    artifact_id: "sfx:REF-1:test-plan",
    canonical_digest: digest("5"),
    schema_version: "sfx.scenario_test_plan.v1",
    version: 1,
    test_cases: [{ test_id: "T1", kind: "POSITIVE", description: "A normal invoice", expected_outcome: "Routed" }],
  };
  const scenarioD = (extra: object = {}) => ({
    ...store({
      "sfx:REF-1:blueprint": blueprint,
      "sfx:REF-1:test-plan": testPlan,
      "sfx:REF-1:engineering-job:job-1": job,
    }),
    list_scenarios: () => ({
      workspace_id: WORKSPACE,
      scenarios: [{ ...summary, scenario_id: "REF-1" }],
      next_after_scenario_id: null,
    }),
    list_sandbox_runs: () => ({ scenario_id: "REF-1", runs: [recordedRun({ run_id: "run-1" })], unfinished: [], next_after_id: null }),
    run_report: () => ({ artifact_id: "sfx:REF-1:run-report", version: 1, evidence_refs: [] }),
    ...extra,
  });

  it("builds, tests, runs and presents", async () => {
    visit("/scenarios/REF-1/build", scenarioD({ show_job: () => job }));
    await press("Run this job");
    await sent("run_job");
    await press("Run security checks");
    await sent("check_safety");

    visit("/scenarios/REF-1/test", scenarioD());
    await press("Run sandbox tests");
    await sent("run_sandbox");

    visit("/scenarios/REF-1/test", scenarioD());
    await screen.findByLabelText(named("Mission ID"), {}, { timeout: 5000 });
    typeRunIds();
    await press("Read the business result");
    await sent("show_verdict");
    await sent("read_rule_checks");

    visit("/scenarios/REF-1/present", scenarioD());
    await screen.findByLabelText(named("Mission ID"), {}, { timeout: 5000 });
    typeRunIds();
    for (const [label, value] of [
      ["Number", "100"],
      ["How it is known", "ESTIMATED"],
      ["Where it comes from", "team-lead"],
    ] as const) {
      for (const control of screen.getAllByLabelText(named(label))) {
        fireEvent.change(control, { target: { value } });
      }
    }
    await fill(named("Currency", ".*"), "EUR");
    await press("Record the value estimate");
    await sent("value_estimate");
    await sent("read_evidence");
  });

  it("improves, assembles the dossier and reads the record", async () => {
    visit("/scenarios/inv/improve", {
      ...scenarioHost(),
      list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
      list_versions: () => ({
        versions: [1, 2].map((version) => ({
          artifact_ref: ref("specification", version, String(version)),
          approval_binding_refs: [],
          created_at: "2026-01-02T03:04:05.000000Z",
          created_by: anna,
        })),
        next_after_version: null,
      }),
      compare_versions: () => ({ from_ref: ref("specification", 1, "1"), to_ref: ref("specification", 2, "2"), changes: [] }),
    });
    await press("Compare the summary versions");
    await sent("compare_versions");

    const dossier = {
      artifact_id: "sfx:REF-1:admission-dossier",
      canonical_digest: digest("d"),
      schema_version: "sfx.scenario_admission_dossier.v1",
      tenant_id: "tenant-1",
      version: 1,
      is_admission: false,
      package: { package_id: "ref1", package_version: "0.1.0", package_checksum: digest("7") },
      engineering_evidence_bundle_digest: null,
      qualification_record_refs: [],
      admission_owner_ref: null,
      canonical_artifacts: [],
      security_gate_results: [],
      known_limitations: ["Synthetic data only"],
      required_integrations_for_prod_q: [],
    };
    const reads = store({ "sfx:REF-1:admission-dossier": null });
    const assembled = {
      ...reads,
      read_version: (body: Record<string, unknown>) =>
        body["artifact_id"] === dossier.artifact_id ? dossier : reads.read_version?.(body as never),
      // The record the service answers with; the export request passes it on whole.
      approve_dossier_export: () => ({
        schema_version: "sfx.scenario_approval_ref.v1",
        canonical_digest: digest("a"),
        tenant_id: "tenant-1",
        workspace_id: WORKSPACE,
        work_item_id: "work-1",
        binding_id: "b-1",
        approval_kind: "DOSSIER_EXPORT",
        work_artifact_version_ref: {
          work_artifact_id: dossier.artifact_id,
          work_artifact_version_id: `${dossier.artifact_id}:v1`,
        },
        approved_artifact_digest: dossier.canonical_digest,
        decision_proposal_ref: { decision_id: "decision-1", lineage_version: "1", branch_id: "main" },
        approver: anna,
        created_at: "2026-01-02T03:04:05.000000Z",
      }),
      dossier_export: () => ({}),
      dossier_assemble: () => ({ dossier: null, missing: [] }),
    };
    visit("/scenarios/REF-1/dossier", assembled);
    await press("Assemble");
    await sent("dossier_assemble");

    visit("/scenarios/REF-1/dossier", assembled);
    await press("Approve and export");
    await fill("Reason", "All checks are recorded.");
    fireEvent.click(screen.getByRole("checkbox"));
    await press("Approve version 1");
    await sent("dossier_export");

    // The request of a dossier with a run, an engineering job, connections and a qualification.
    const filled = store({
      "sfx:REF-1:lifecycle": {
        engineering_job_ref: { ...ref("engineering-job", 1, "3"), schema_id: "sfx.engineering_job_record.v1" },
      },
      "sfx:REF-1:blueprint": blueprint,
      "sfx:REF-1:integration-plan": { ...ref("integration-plan", 1, "4"), schema_version: "sfx.integration_setup_plan.v1" },
      "sfx:REF-1:qualification": { ...ref("qualification", 1, "5"), schema_version: "sfx.scenario_qualification_record.v1", implementer: anna, verifier: null, checks: [], limitations: [], qualification_level: "SANDBOX", verdict: "PASS" },
      "sfx:REF-1:admission-dossier": null,
    });
    visit("/scenarios/REF-1/dossier", {
      ...filled,
      run_report: () => ({ artifact_id: "sfx:REF-1:run-report", version: 1, evidence_refs: [] }),
      dossier_assemble: () => ({ dossier: null, missing: [] }),
    });
    await screen.findByLabelText(named("Mission ID"), {}, { timeout: 5000 });
    typeRunIds();
    await press("Assemble");
    await waitFor(() =>
      expect(captured.some((item) => item.operation === "dossier_assemble" && (item.body as { run_id: unknown }).run_id === "run-1")).toBe(true),
    );

    visit("/scenarios/REF-1/timeline", scenarioD());
    await sent("lifecycle_read");
  });

  it("runs the mission cockpit", async () => {
    const mission = {
      mission_id: "mission-1",
      execution_mode: "MANUAL",
      phase: "ITERATING",
      candidate_phase: "EVALUATED",
      champion_candidate_id: "candidate-1",
      blueprint_version: 1,
      job_id: null,
      goal_digest: digest("2"),
      created_at: "2026-01-02T03:00:00.000000Z",
      updated_at: "2026-01-02T03:00:00.000000Z",
    };
    const status = { mission_id: "mission-1", state: "ACTIVE", stop_code: null, reason: null, interventions: [] };
    const comparison = {
      comparison_id: "comparison-1",
      compared_at: "2026-01-02T03:00:00.000000Z",
      compared_by: anna,
      decision: "CHAMPION_KEPT",
    };
    const host = () =>
      scenarioD({
        list_missions: () => ({ scenario_id: "REF-1", missions: [mission], next_after_id: null }),
        list_candidates: () => ({ scenario_id: "REF-1", candidates: [], next_after_id: null }),
        mission_status: () => status,
        autonomy_read: () => ({
          uses: [],
          state: "ACTIVE",
          recorded_at: "2026-01-02T03:00:00.000000Z",
          recorded_by: anna,
          expires_at: "2026-01-02T07:00:00.000000Z",
          revoked_at: null,
          envelope: {
            goal_digest: digest("2"),
            max_iterations: 3,
            max_parallel_candidates: 1,
            cost_budget: { currency: "PLN", max_amount: 100 },
            mission_deadline: "2026-01-02T11:00:00.000000Z",
            allowed_effect_classes: ["SANDBOX_RUN"],
          },
        }),
        autonomy_status: () => ({ state: "ACTIVE", consumption_known: false, envelope_digest: digest("4"), activated: false, at: "2026-01-02T05:00:00.000000Z" }),
        list_metric_declarations: () => ({ scenario_id: "REF-1", declarations: [], next_after_id: null }),
        list_comparisons: () => ({ scenario_id: "REF-1", comparisons: [comparison], next_after_id: null }),
        read_comparison: () => ({ comparison: { candidates: [] }, report: { comparison_id: "comparison-1", canonical_digest: digest("c"), findings: [], not_evaluated: [] } }),
      });
    visit("/scenarios/REF-1/mission", host());
    for (const [name, confirm, operation] of [
      ["Pause the mission", "Yes, pause it", "mission_pause"],
      ["Stop the mission", "Yes, stop it for good", "mission_stop"],
      ["Withdraw the grant", "Yes, withdraw the grant", "mission_revoke_grant"],
      ["Ask to resume the mission", "Send the request", "mission_resume"],
    ] as const) {
      await fill(`Reason (required): ${name.toLowerCase()}`, "Checked by a person");
      await press(name);
      await press(confirm);
      await sent(operation);
    }
    await fill("Measure", "runtime_ms_p50");
    await fill("Direction", "LOWER_IS_BETTER");
    await fill("Threshold", "900");
    await press("Add the measure");
    await press("Declare the measures");
    await press("Yes, declare them for good");
    await sent("declare_metrics");

    // Comparing needs a declared measure and evaluated candidates.
    const rule = { metric: "runtime_ms_p50", direction: "LOWER_IS_BETTER", threshold: 900 };
    const candidate = (id: string) => ({
      candidate_id: id,
      candidate_revision: 1,
      mission_id: "mission-1",
      phase: "EVALUATED",
      blueprint_version: 1,
      created_at: "2026-01-02T03:00:00.000000Z",
    });
    visit("/scenarios/REF-1/mission", {
      ...host(),
      list_candidates: () => ({
        scenario_id: "REF-1",
        candidates: [candidate("candidate-1"), candidate("candidate-2")],
        next_after_id: null,
      }),
      list_metric_declarations: () => ({
        scenario_id: "REF-1",
        declarations: [
          {
            mission_id: "mission-1",
            declaration_ref: ref("metric-declaration", 1, "e"),
            declaration_digest: digest("d"),
            rules: [rule],
            declared_at: "2026-01-02T03:00:00.000000Z",
            declared_by: anna,
            confirmed: true,
          },
        ],
        next_after_id: null,
      }),
    });
    await press("Compare the evaluated candidates");
    await press("Yes, compare and record");
    await sent("compare_candidates");
    await press(named("Show", " .*"));
    await sent("read_comparison");
  });

  it("reads the customer map and repeats a diagnosis", async () => {
    const effectRef = ref("value-report", 1, "c");
    visit("/map", {
      read_customer_map: () => ({
        schema_version: "sfx.customer_map_page.v1",
        map_digest: digest("d"),
        complete: true,
        scenarios: [
          {
            scenario_id: "REF-1",
            package_version: "0.1.0",
            lifecycle_state: "SPECIFIED",
            listing_state: null,
            retired: false,
            customer_owner: null,
            needs: null,
            produces: null,
            deployments: [{ deployment_id: "dep-1", environment_class: "LAB" }],
            integrations: [],
          },
        ],
        links: [],
        results: [{ scenario_id: "REF-1", kind: "VALUE_MEASURED", artifact_ref: effectRef, outcome: null }],
        uncovered_needs: [],
        terms: [],
        gaps: [],
        next_after_scenario_id: null,
      }),
      read_rediagnosis: () => ({ history: [], comparison: null, next_after_version: null }),
      request_rediagnosis: () => ({}),
      compare_rediagnosis: () => ({}),
    });
    await press(named("Repeat the diagnosis"));
    await press("Ask for the diagnosis");
    await sent("request_rediagnosis");
    await press("Compare with the earlier result");
    await sent("compare_rediagnosis");
  });

  it("reads the opportunities, decides on one and opens its scenario", async () => {
    const opportunity = (state: "NEW" | "ACCEPTED") => ({
      opportunity_id: "opportunity-1",
      state,
      findings: [{ scenario_id: "inv", run_id: "run-1", finding_id: "finding-1", line_id: "line-1", finding_digest: digest("a") }],
      amounts: [{ currency: "EUR", amount: "15" }],
      first_seen: "2026-01-02T03:00:00.000000Z",
      last_seen: "2026-01-02T03:00:00.000000Z",
      assessments: [],
      decision_ref: null,
      changed_since_decision: false,
      loss_keys: [digest("b")],
      history: [{ at: "2026-01-02T03:00:00.000000Z", kind: "FOUND", amounts: [], choice: null, by: null }],
      answered_by: [],
    });
    const page = (state: "NEW" | "ACCEPTED") => ({
      list_opportunities: () => ({ entries: [opportunity(state)], hypotheses_not_listed: 0, next_after_id: null }),
    });
    const show = /(Show|Pokaż) opportunity-1/;
    visit("/opportunities", { ...page("NEW"), decide_opportunity: () => ({}) });
    await press(show);
    await fill("Reason", "Checked with the owner");
    await press("Record the decision");
    await press("Yes, record it");
    await sent("decide_opportunity");

    visit("/opportunities", { ...page("ACCEPTED"), open_opportunity_scenario: () => ({ scenario_id: "inv-2" }) });
    await press(show);
    await fill("Language of the scenario", "en");
    await fill("Business domain", "accounts payable");
    await fill("Business objective", "Stop double payments");
    await press("Open the scenario");
    await sent("open_opportunity_scenario");
  });

  it("composes, reads, approves and exports a proposal", async () => {
    const pack = {
      artifact_id: "sfx:inv:proposal-package",
      version: 1,
      canonical_digest: digest("c"),
      created_at: "2026-01-02T03:00:00.000000Z",
      created_by: { actor_kind: "HUMAN", principal_id: "user-1" },
      environment_class: "LAB",
      parts: [],
      statements: [],
    };
    const approval = {
      schema_version: "sfx.proposal_approval_ref.v1",
      canonical_digest: digest("a"),
      tenant_id: "tenant-1",
      workspace_id: WORKSPACE,
      work_item_id: "work-1",
      binding_id: "b-1",
      approval_kind: "PROPOSAL_EXPORT",
      work_artifact_version_ref: {
        work_artifact_id: pack.artifact_id,
        work_artifact_version_id: `${pack.artifact_id}:v1`,
      },
      approved_artifact_digest: pack.canonical_digest,
      decision_proposal_ref: { decision_id: "decision-1", lineage_version: "1", branch_id: "main" },
      approver: { actor_kind: "HUMAN", principal_id: "user-2" },
      created_at: "2026-01-02T03:04:05.000000Z",
    };
    visit("/scenarios/inv/proposal", {
      ...scenarioHost(),
      list_opportunities: () => ({ entries: [], hypotheses_not_listed: 0, next_after_id: null }),
      read_proposal: () => ({ package: pack, approval: null }),
      compose_proposal: () => pack,
      approve_proposal: () => approval,
      export_proposal: () => ({ package: pack, approval, files: [] }),
    });
    await press("Compose the proposal");
    await sent("compose_proposal");
    await fill("Reason", "Checked with the owner");
    await press("Approve version 1");
    await press("Yes, approve it");
    await press("Export the approved version");
    await sent("export_proposal");
  });

  it("proposes, changes, reads and approves a measurement plan", async () => {
    const plan = {
      artifact_id: "sfx:inv:measurement-plan",
      version: 1,
      canonical_digest: digest("c"),
      created_at: "2026-01-02T03:00:00.000000Z",
      created_by: { actor_kind: "HUMAN", principal_id: "user-1" },
      change_reason: null,
      terms: {
        metric: "Invoices paid twice",
        unit: "invoices",
        baseline: "12",
        period: { start: "2026-02-01T00:00:00.000000Z", end: "2026-05-01T00:00:00.000000Z" },
        source: "Ledger",
        calculation: "Count",
        owner: { actor_kind: "HUMAN", principal_id: "user-3" },
      },
    };
    const path = "/scenarios/inv/measurement";
    visit(path, {
      ...scenarioHost(),
      read_measurement_plans: () => ({ entries: [], next_after_version: null }),
      propose_measurement_plan: () => plan,
    });
    await fill("What is measured", "Invoices paid twice");
    await fill("Unit", "invoices");
    await fill("Starting value", "12");
    await fill("Period from", "2026-02-01");
    await fill("Period to", "2026-05-01");
    await fill("Where the numbers come from", "Ledger");
    await fill("How the value is calculated", "Count");
    await fill("Owner (user ID)", "user-3");
    await press("Record the plan");
    await sent("propose_measurement_plan");

    visit(path, {
      ...scenarioHost(),
      read_measurement_plans: () => ({ entries: [{ plan, approval: null }], next_after_version: null }),
      change_measurement_plan: () => ({ ...plan, version: 2 }),
      // The record the service answers with; the next read passes it on whole.
      approve_measurement_plan: () => ({
        schema_version: "sfx.scenario_approval_ref.v1",
        canonical_digest: digest("a"),
        tenant_id: "tenant-1",
        workspace_id: WORKSPACE,
        work_item_id: "work-1",
        binding_id: "b-1",
        approval_kind: "MEASUREMENT_PLAN_APPROVAL",
        work_artifact_version_ref: {
          work_artifact_id: plan.artifact_id,
          work_artifact_version_id: `${plan.artifact_id}:v1`,
        },
        approved_artifact_digest: plan.canonical_digest,
        decision_proposal_ref: { decision_id: "decision-1", lineage_version: "1", branch_id: "main" },
        approver: { actor_kind: "HUMAN", principal_id: "user-2" },
        created_at: "2026-01-02T03:04:05.000000Z",
      }),
    });
    await fill("Reason of the change", "The owner changed");
    await press("Record the change");
    await sent("change_measurement_plan");
    await fill("Reason", "Agreed");
    await press("Approve version 1");
    await press("Yes, approve it");
    await sent("approve_measurement_plan");
  });

  it("chooses the next scenario and opens it", async () => {
    const page = (state: "NEW" | "ACCEPTED") => ({
      schema_version: "sfx.next_step_page.v1",
      proposal_digest: digest("e"),
      ordering_rule: "Most runs first.",
      statement: "This is not a value claim.",
      candidates: [
        {
          rank: 1,
          opportunity_id: "opportunity-1",
          state,
          findings: [
            { scenario_id: "inv", run_id: "run-1", finding_id: "finding-1", line_id: "line-1", finding_digest: digest("a") },
          ],
          proof_level: "TECHNICAL",
          evidence_refs: ["evidence-1"],
          amounts: [{ currency: "EUR", amount: "15" }],
          runs_seen: 1,
          first_seen: "2026-01-02T03:00:00.000000Z",
          candidate_links: [],
          unknowns: ["The value is not measured."],
        },
      ],
      next_after_rank: null,
    });
    visit("/next-steps", { list_next_steps: () => page("NEW"), choose_next_step: () => ({}) });
    await fill("Reason for the choice", "Checked with the owner");
    await press("Choose opportunity-1");
    await sent("choose_next_step");

    visit("/next-steps", {
      list_next_steps: () => page("ACCEPTED"),
      open_opportunity_scenario: () => ({ scenario_id: "inv-2" }),
    });
    await fill("Language of the scenario", "en");
    await fill("Business domain", "accounts payable");
    await fill("Business objective", "Stop double payments");
    await press("Open the scenario");
    await sent("open_opportunity_scenario");
  });

  it("stops a scheduled diagnosis and suspends a deployment", async () => {
    const path = "/scenarios/inv/operation";
    const artifact = (kind: string) => ({ kind, artifact_id: `sfx:inv:${kind}:dep-1`, latest_version: 1 });
    const schedule = {
      deployment_id: "dep-1",
      created_by: { actor_kind: "HUMAN", principal_id: "user-1" },
      package: { package_version: "1.0.0" },
      approval: { approver: { actor_kind: "HUMAN", principal_id: "user-2" } },
      limits: {
        max_starts: 4,
        window_seconds: 86_400,
        cost_per_start_minor_units: 10,
        cost_budget_minor_units: 100,
        currency: "EUR",
      },
    };
    const incident = { dependents: [] };
    const host = {
      ...scenarioHost(),
      list_artifacts: () => ({
        artifacts: [artifact("deployment-record"), artifact("diagnosis-schedule")],
        next_after_artifact_id: null,
      }),
      read_version: () => schedule,
      stop_diagnosis: () => incident,
      deployment_suspend: () => incident,
    };
    visit(path, host);
    await press("Stop the diagnosis");
    await press("Yes, stop it");
    await sent("stop_diagnosis");

    visit(path, host);
    await fill("Why", "security-concern");
    await press("Suspend");
    await press("Yes, suspend it");
    await sent("deployment_suspend");
  });

  it("declares the limits of a deployed version and reads the monitoring records", async () => {
    visit("/scenarios/inv/monitoring", {
      ...scenarioHost(),
      list_artifacts: () => ({
        artifacts: [{ kind: "deployment-record", artifact_id: "sfx:inv:deployment-record:dep-1", latest_version: 1 }],
        next_after_artifact_id: null,
      }),
      declare_indicator_plan: () => ({ version: 1 }),
    });
    const row = async (label: string, values: [string, string]) => {
      const fields = await screen.findAllByLabelText(named(label), {}, { timeout: 5000 });
      values.forEach((value, index) => fireEvent.change(fields[index] as HTMLElement, { target: { value } }));
    };
    await row("Indicator name", ["error-rate", "matched"]);
    await row("Limit value", ["5", "90"]);
    await row("Unit", ["percent", "percent"]);
    await row("Oldest accepted measurement, in seconds", ["60", "86400"]);
    await fill("Notice a broken limit within, in seconds", "3600");
    await fill("Sample size", "20");
    await fill("Seed of the sample", "seed-1");
    await fill("Share of the sample that must pass, in percent", "90");
    await press("Declare the limits");
    await sent("declare_indicator_plan");
  });

  it("reads the register, states an owner and declares and approves a reuse", async () => {
    const used = {
      system_id: "erp",
      system_name: "Accounting",
      operation_ids: ["read-invoices"],
      connection_ref: "conn-1",
      configuration_version: 1,
      connection_state: "ACTIVE",
    };
    const entry = (scenario_id: string, integration: Record<string, unknown>) => ({
      scenario_id,
      package_id: null,
      package_version: null,
      lifecycle_state: "APPROVED",
      listing_state: null,
      retired: false,
      customer_owner: null,
      needs: null,
      produces: null,
      deployments: [],
      integrations: [{ ...used, ...integration }],
    });
    const stored = (artifact_id: string) => ({ schema_version: "sfx.stored.v1", artifact_id, version: 1, canonical_digest: digest("c") });
    const source = stored("sfx:crm:connection-qualification:q1");
    const inventory = stored("sfx:inv:system-inventory");
    visit("/register", {
      ...scenarioHost(),
      register_read: () => ({
        complete: true,
        gaps: [],
        next_after_scenario_id: null,
        scenarios: [
          entry("crm", { basis: "QUALIFIED_HERE", reused_from_scenario_id: null, approved: true }),
          entry("inv", { basis: "REUSED", reused_from_scenario_id: "crm", approved: false }),
        ],
      }),
      register_declare_owner: () => ({}),
      register_declare_use: () => ({}),
      register_read_use: () => ({
        approval: null,
        approved: false,
        use: {
          ...stored("sfx:inv:integration-use:u1"),
          operation_ids: ["read-invoices"],
          data_origin: "SYNTHETIC",
          connection_ref: "conn-1",
          configuration_version: 1,
        },
      }),
      register_approve_use: () => ({}),
      list_artifacts: (body: { scenario_id: string }) => {
        const record = body.scenario_id === "crm" ? source : inventory;
        const kind = body.scenario_id === "crm" ? "connection-qualification" : "system-inventory";
        return { artifacts: [{ ...record, kind, latest_version: 1 }], next_after_artifact_id: null };
      },
      read_version: (body: { scenario_id: string }) =>
        body.scenario_id === "crm"
          ? { ...source, system_id: "erp", connection_ref: "conn-1", data_origin: "SYNTHETIC" }
          : inventory,
    });
    const owners = await screen.findAllByLabelText(
      named("Person ID of the owner at the customer"),
      {},
      { timeout: 5000 },
    );
    fireEvent.change(owners[1] as HTMLElement, { target: { value: "kim" } });
    const record = await screen.findAllByRole("button", { name: named("Record the owner", "( ?L\\d)?") });
    fireEvent.click(record[1] as HTMLElement);
    await sent("register_declare_owner");
    await press("Declare the use");
    await sent("register_declare_use");
    await press(/^(Review this use|Przejrzyj to użycie): erp$/);
    await sent("register_read_use");
    await fill("Reason", "Same data as before.");
    await press("Approve version 1");
    await press("Yes, approve it");
    await sent("register_approve_use");
  });

  it("publishes, reads and withdraws a result and reads the receipts", async () => {
    visit("/scenarios/inv/results", {
      ...scenarioHost(),
      handover_receipts: () => ({ scenario_id: "inv", receipts: [], next_after_artifact_id: null }),
      handover_publish: () => ({ version: 1 }),
      handover_read_result: () => ({
        version: 1,
        output_id: "matched",
        result_key: "2027-01",
        state: "PUBLISHED",
        content_digest: digest("c"),
        media_type: "text/csv",
        data_origin: "SYNTHETIC",
        simulated: true,
        proof_level: null,
        withdrawal_reason: null,
      }),
      handover_withdraw: () => ({ scenario_id: "inv", output_id: "matched", result_key: "2027-01", dependents: [] }),
    });
    const both = async (label: string, value: string) => {
      const fields = await screen.findAllByLabelText(named(label), {}, { timeout: 5000 });
      fields.forEach((field) => fireEvent.change(field, { target: { value } }));
    };
    await both("Output of the scenario", "matched");
    await both("Key of the result", "2027-01");
    const file = new File(["a,b"], "out.csv", { type: "text/csv" });
    // jsdom has no File.arrayBuffer; browsers do.
    Object.assign(file, { arrayBuffer: async () => new TextEncoder().encode("a,b").buffer });
    fireEvent.change(screen.getByLabelText(named("File with the result")), { target: { files: [file] } });
    await press("Publish the result");
    await sent("handover_publish");
    await press("Find the result");
    await sent("handover_read_result");
    await fill("Why", "Wrong month.");
    await press("Withdraw the result");
    const confirm = screen.getAllByRole("button", { name: named("Withdraw the result", "( ?L\\d)?") });
    fireEvent.click(confirm.at(-1) as HTMLElement);
    await sent("handover_withdraw");
  });

  it("reads the customer model", async () => {
    visit("/customer-model", {
      ...scenarioHost(),
      customer_model_read: () => ({ model_ref: null, terms: [], next_after_term_id: null }),
    });
    await sent("customer_model_read");
  });

  it("cover every operation the sources of the web name", () => {
    const code = Object.values(sources).join("\n");
    const named = operations.filter((name) => code.includes(`"${name}"`)).sort();
    expect([...new Set(captured.map((item) => item.operation))].sort()).toEqual(named);
  });

  it("are the committed ones", async () => {
    expect(document.documentElement.lang).toBe(language);
    const entries = new Map<string, Sent>();
    for (const item of captured) {
      const key = `${item.operation} ${JSON.stringify(shape(item.body))}`;
      if (!entries.has(key)) {
        entries.set(key, item);
      }
    }
    const fixture = [...entries.keys()].sort().map((key) => entries.get(key));
    const text = `${JSON.stringify(fixture, null, 2)}\n`;
    if (language === "en") {
      await expect(text).toMatchFileSnapshot(FIXTURE);
    } else {
      // Only the English walk writes the fixture; every other language has to agree with it.
      expect(text).toBe(readFileSync(join(__dirname, FIXTURE), "utf8").replace(/\r\n/g, "\n"));
    }
  });
});
