// No screen shows a code of the contract to a person: the words of the shared tables stand there instead. Text inside a
// <code> element, a technical disclosure and the authority
// badge of a button is a technical detail that is meant to show.
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import openapi from "../../../openapi.json";
import { missionCodes, say } from "./cockpit/words";
import { open, problem, ref, scenarioHost, serve, type Handlers } from "./shared/testing/host";
import { contractCodes, words } from "./shared/words";

/** Every code in capitals that the service may send: read from its contract, so a new code without words fails here. */
function codesIn(node: unknown, found = new Set<string>()): Set<string> {
  if (Array.isArray(node)) {
    node.forEach((item) => codesIn(item, found));
  } else if (typeof node === "object" && node !== null) {
    const { enum: several, const: one } = node as { enum?: unknown; const?: unknown };
    for (const value of [...(Array.isArray(several) ? several : []), one]) {
      if (typeof value === "string" && /^[A-Z][A-Z0-9_]+$/.test(value)) {
        found.add(value);
      }
    }
    Object.values(node).forEach((item) => codesIn(item, found));
  }
  return found;
}

const SENT = codesIn(openapi);
const CODES = [...new Set([...SENT, ...contractCodes(), ...missionCodes()])];

const tokens = (text: string) => text.split(/[^A-Za-z0-9_-]+/);

/** What a person would recognize as a code: capitals or an underscore, and in none of the wordings. */
const WORDING = new Set(CODES.flatMap((code) => tokens(say(code) === code ? words(code) : say(code))));
const RAW = new Set(
  CODES.filter((code) => (/^[A-Z0-9_-]{2,}$/.test(code) || code.includes("_")) && !WORDING.has(code)),
);

/** Names the service uses in its own texts for what the screens call the summary, the design and the build request. */
const OLD_NAME = /\b(specification|blueprint|engineering submission)\b/i;

function shownCodes(): string[] {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const found: string[] = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (!node.parentElement?.closest("code, details, .badge")) {
      const text = node.textContent ?? "";
      found.push(...tokens(text).filter((token) => RAW.has(token)), ...(OLD_NAME.test(text) ? [text] : []));
    }
  }
  return found;
}

const lifecycle: Handlers = {
  lifecycle_read: () => ({
    events: [
      {
        sequence: 1,
        from: "DRAFT",
        to: "SPECIFIED",
        event_kind: "TRANSITION",
        intervention_class: "DESIGNED_ANSWER",
        actor: { actor_kind: "HUMAN", principal_id: "anna" },
        door: "STUDIO",
        created_at: "2026-12-01T10:00:00.000000Z",
        evidence_refs: [],
      },
    ],
    specification_validations: [],
  }),
  list_approvals: () => ({ approvals: [], next_after_binding_id: null }),
  resume_session: () => ({
    current_stage: "UNDERSTAND",
    created_at: "2026-12-01T10:00:00.000000Z",
    created_by: { actor_kind: "HUMAN", principal_id: "anna" },
    door: "STUDIO",
    pending_question_ids: [],
    resume_cursor: null,
    active_artifact_refs: [],
  }),
};

const change = (section: string, key: string, before: unknown, after: unknown) => ({
  section,
  key,
  change: "CHANGED",
  before: JSON.stringify(before),
  after: JSON.stringify(after),
});

/** A design to approve that differs from the approved one in every kind of section. */
const approval: Handlers = {
  read_approval_package: () => ({
    approvals: [],
    artifact_ref: ref("blueprint", 1, "e"),
    author: { actor_kind: "HUMAN", principal_id: "anna" },
    authority_level: "L2",
    automatic_decision_points: [],
    business_rules: [],
    contributors: [],
    integration_plan: null,
    last_verdict: null,
    previous_approved_ref: ref("blueprint", 1, "e"),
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
  }),
  diff_blueprint: () => ({
    changes: [
      change("goal", "rule:BR-001", { rule_id: "BR-001", statement: "Old" }, { rule_id: "BR-001", statement: "New" }),
      change("agent", "matcher", { lifecycle_state: "experimental" }, { lifecycle_state: "candidate" }),
      change("resolution", "BR-001", { resolution: "NEW_REQUIRED" }, { resolution: "REUSE_AS_IS" }),
      change("specification", "input:IN-1", { data_classification: "INTERNAL" }, { data_classification: "RESTRICTED" }),
      change("specification", "integration:erp", { direction: "INBOUND" }, { direction: "BIDIRECTIONAL" }),
      change("tool", "erp.write", { side_effect: "READ" }, { side_effect: "WRITE" }),
      change("blueprint", "authority_level", "L0", "L1"),
    ],
  }),
};

/** A certified scenario whose dossier names a check and a gate with their evidence. */
function certified(): Handlers {
  const records: Record<string, unknown> = {
    qualification: {
      ...problem,
      checks: [{ check_id: "TEST_PLAN", status: "PASS", evidence_ref: "sfx:inv:safety-report:v1" }],
      implementer: { actor_kind: "HUMAN", principal_id: "anna" },
      limitations: [],
      qualification_level: "SANDBOX_TESTED",
      verdict: "PASS",
      verifier: null,
    },
    "admission-dossier": {
      ...problem,
      admission_owner_ref: null,
      canonical_artifacts: [],
      engineering_evidence_bundle_digest: null,
      known_limitations: [],
      package: { package_id: "inv", package_version: "0.1.0", package_checksum: `sha256:${"7".repeat(64)}` },
      qualification_record_refs: [],
      required_integrations_for_prod_q: [],
      security_gate_results: [
        { gate_id: "write_confinement", status: "PASS", evidence_ref: "sfx:inv:safety-report:v1" },
      ],
    },
  };
  const host = scenarioHost([...held, ...Object.keys(records)], lifecycle);
  return {
    ...host,
    read_version: (body) => records[String(body["artifact_id"]).split(":")[2] ?? ""] ?? host["read_version"]?.(body),
  };
}

const held = [
  "problem-statement", "discovery", "specification", "capability-resolution", "blueprint", "integration-plan"];

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

/** A run whose cases were decided by nobody, and that a policy stopped. */
function tested(): Handlers {
  const run = {
    run_id: "run-1",
    code_verdict: "FAILED",
    blocked_reason: "POLICY",
    result_label: null,
    test_plan_ref: ref("test-plan", 1, "5"),
    observations: [
      { case_id: "T1", status: "COMPLETED", failure: null, finding: "DOMAIN_JOB_NOT_IMPLEMENTED", evidence_refs: [] },
      { case_id: "T2", status: "BLOCKED", failure: null, finding: "RUN_BUDGET_EXHAUSTED", evidence_refs: [] },
    ],
  };
  const plan = {
    ...problem,
    test_cases: [
      { test_id: "T1", kind: "POSITIVE", description: "A normal invoice", expected_outcome: "Routed" },
      { test_id: "T2", kind: "SECURITY", description: "A changed account", expected_outcome: "Sent to a person" },
    ],
  };
  const host = scenarioHost([...held, "test-plan"], lifecycle);
  return {
    ...host,
    list_artifacts: () => ({
      scenario_id: "inv",
      artifacts: [...held, "test-plan", "engineering-job"].map((kind) => ({
        kind,
        artifact_id: kind === "engineering-job" ? "sfx:inv:engineering-job:job-1" : `sfx:inv:${kind}`,
        latest_version: 1,
      })),
      next_after_artifact_id: null,
    }),
    read_version: (body) =>
      String(body["artifact_id"]).endsWith("test-plan") ? plan : host["read_version"]?.(body),
    list_sandbox_runs: () => ({ scenario_id: "inv", runs: [], unfinished: [], next_after_id: null }),
    run_sandbox: () => run,
  };
}

describe("the codes of the contract", () => {
  it("have words, every one of them", () => {
    expect(SENT.size).toBeGreaterThan(200);
    expect([...SENT].filter((code) => !contractCodes().includes(code))).toEqual([]);
  });
});

describe("the main screens", () => {
  it("know the codes they look for", () => {
    for (const code of ["SPECIFIED", "ANSWERED", "FIXTURE_ADAPTER", "STUDIO", "STOP-OK", "PASS"]) {
      expect(RAW.has(code)).toBe(true);
    }
  });

  it.each([
    ["/", /No title yet/],
    ["/help", /What the status of a step means/],
    ["/scenarios/inv", /from Scenario Studio/],
    ["/scenarios/inv/describe", /The problem as recorded/],
    ["/scenarios/inv/discover", /Assumed by the system/],
    ["/scenarios/inv/build", /No build job yet/],
    ["/scenarios/inv/dossier", /No qualification record/],
    ["/scenarios/inv/understand", /Unknown supplier is rejected/],
    ["/scenarios/inv/design", /Unknown supplier is rejected/],
    ["/scenarios/inv/configure", /Mailbox/],
    ["/scenarios/inv/improve", /Summary and design versions/],
    ["/scenarios/inv/timeline", /Summary recorded/],
  ])("%s shows no raw code", async (path, loaded) => {
    serve(scenarioHost(path.endsWith("timeline") ? [...held, "lifecycle"] : held, lifecycle));
    open(path);

    await screen.findAllByText(loaded);
    await waitFor(() => expect(screen.queryByText(/^Loading/)).toBeNull());
    expect(shownCodes()).toEqual([]);
  });

  it("the package to approve shows its changes without raw codes", async () => {
    serve(scenarioHost(held, { ...lifecycle, ...approval }));
    open("/approvals/inv/v/1");

    await screen.findAllByText(/reused as it is/);
    expect(shownCodes()).toEqual([]);
  });

  it("the result of a stopped run shows its reasons without raw codes", async () => {
    serve(tested());
    open("/scenarios/inv/test");

    fireEvent.click(await screen.findByRole("button", { name: /^Run sandbox tests/ }));
    await screen.findByText(/The business step is not built yet/);
    expect(screen.getByText(/The run was blocked: a policy/)).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });

  it("the dossier with a qualification and a gate shows no raw code", async () => {
    serve(certified());
    open("/scenarios/inv/dossier");

    await screen.findAllByText(/Writes stay inside the workspace/);
    await waitFor(() => expect(screen.queryByText(/^Loading/)).toBeNull());
    expect(shownCodes()).toEqual([]);
  });
});
