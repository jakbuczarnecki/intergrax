import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi, beforeEach } from "vitest";

import {
  blueprint,
  digest,
  discovery,
  open,
  plan,
  ref,
  Refusal,
  scenarioHost,
  serve,
  specification,
  summary,
  type Handlers,
} from "../shared/testing/host";
import type { RuleCheck } from "../shared/rules";
import type { ApprovalPackage, Decision } from "../shared/types";
import { wordsIn } from "../shared/words";
import { shownCodes } from "../shared/testing/codes";

const { answerKindWords, words } = wordsIn("en");

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const anna = { actor_kind: "HUMAN", principal_id: "anna" } as const;

const pack = (overrides: Partial<ApprovalPackage> = {}): ApprovalPackage => ({
  approvals: [],
  artifact_ref: ref("blueprint", 1, "e"),
  author: anna,
  authority_level: "L2",
  automatic_decision_points: [
    { decision_id: "DP-002", description: "A duplicate invoice is rejected", requires_human_approval: false },
  ],
  business_rules: [
    { rule_id: "BR-001", statement: "Amounts must agree within 2 percent", deterministic: true },
    { rule_id: "BR-002", statement: "Supplier VAT number must agree", deterministic: true },
  ],
  contributors: [anna],
  integration_plan: null,
  last_verdict: null,
  previous_approved_ref: null,
  previous_run: null,
  rejection: null,
  required_integrations: [],
  rule_checks: [],
  scenario_id: "inv",
  status: "CURRENT",
  test_plan: null,
  unconfirmed_statements: [],
  specification_notices: [],
  unconfirmed_facts: [{ fact_id: "assume:1-1", statement: "VAT is 23 percent", source: "INFERRED", confidence_bp: 1 }],
  unconfirmed_turns: [],
  ...overrides,
});

const checks: RuleCheck[] = [
  {
    requirement_id: "BR-001",
    kind: "BUSINESS_RULE",
    text: "Amounts must agree within 2 percent",
    binding_id: null,
    binding_status: "NOT_BOUND_YET",
    capability_id: null,
    reuse_class: null,
    test_ids: [],
    test_note: "no test case is linked",
  },
  {
    requirement_id: "BR-002",
    kind: "BUSINESS_RULE",
    text: "Supplier VAT number must agree",
    binding_id: "bind:BR-002",
    binding_status: "NEEDS_NEW_ENGINEERING",
    capability_id: "vat.check",
    reuse_class: "NEW_REQUIRED",
    test_ids: [],
    test_note: "no test case is linked",
  },
];

const approval: Decision = {
  approval_kind: "BLUEPRINT_APPROVAL",
  approver: { actor_kind: "HUMAN", principal_id: "maria" },
  artifact_ref: ref("blueprint", 1, "e"),
  binding_id: "bind-1",
  decided_at: "2026-12-02T10:00:00.000000Z",
  reason: "Checked",
  scenario_id: "inv",
  status: "CURRENT",
  verdict: "APPROVED",
  work_item_id: "wi-1",
};

function host(extra: Handlers = {}) {
  return serve(
    scenarioHost(undefined, {
      read_approval_package: () => pack(),
      list_pending_approvals: () => ({
        workspace_id: "ws-1",
        next_after_scenario_id: null,
        pending: [
          {
            artifact_ref: ref("blueprint", 1, "e"),
            author: anna,
            authority_level: "L2",
            created_at: "2026-12-01T10:00:00.000000Z",
            lifecycle_state: "BLUEPRINTED",
            scenario_id: "inv",
            scenario_slug: "invoice_check",
            work_item_id: "wi-1",
          },
        ],
      }),
      list_approvals: () => ({ workspace_id: "ws-1", approvals: [approval], next_after_binding_id: null }),
      list_rejections: () => ({ workspace_id: "ws-1", rejections: [], next_after_rejection_id: null }),
      ...extra,
    }),
  );
}

const detail = "/approvals/inv/v/1";
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
const giveReason = (text: string) =>
  fireEvent.change(screen.getByLabelText("Reason (required)"), { target: { value: text } });

describe("approval inbox (SCR-08)", () => {
  it("lists what waits and what was decided", async () => {
    host({
      list_scenarios: () => ({
        workspace_id: "ws-1",
        scenarios: [{ ...summary, title: "Invoice matching" }],
        next_after_scenario_id: null,
      }),
    });
    open("/approvals");
    expect(await screen.findByText(/approved by maria/)).toBeTruthy();
    // Once among what waits, once among what was decided.
    expect(await screen.findAllByRole("link", { name: "Invoice matching, design version 1" })).toHaveLength(2);
    expect(screen.getByText(/Level 2: running in the sandbox/)).toBeTruthy();
    expect(screen.getByText("Reason: Checked")).toBeTruthy();
  });

  it("shows the IDs and says so when the titles cannot be read, and reads them again", async () => {
    let down = true;
    host({
      list_scenarios: () =>
        down
          ? new Refusal(503, "sfx.store.unavailable", "down")
          : {
              workspace_id: "ws-1",
              scenarios: [{ ...summary, title: "Invoice matching" }],
              next_after_scenario_id: null,
            },
    });
    open("/approvals");
    expect(await screen.findAllByRole("link", { name: "inv, design version 1" })).toHaveLength(2);
    expect(await screen.findByText(/sfx\.store\.unavailable/)).toBeTruthy();
    down = false;
    press("Try again");
    expect(await screen.findAllByRole("link", { name: "Invoice matching, design version 1" })).toHaveLength(2);
    expect(screen.queryByText(/sfx\.store\.unavailable/)).toBeNull();
  });

  it("says when nothing waits, shows loading and a refusal", async () => {
    host({
      list_pending_approvals: () => ({ workspace_id: "ws-1", pending: [], next_after_scenario_id: null }),
      list_approvals: () => new Promise(() => {}),
    });
    open("/approvals");
    expect(await screen.findByText("No design version waits for a decision.")).toBeTruthy();
    expect(screen.getByText(/the decisions/)).toBeTruthy();
    cleanup();
    host({ list_pending_approvals: () => new Refusal(503, "sfx.store.unavailable", "down") });
    open("/approvals");
    expect(await screen.findByText(/sfx\.store\.unavailable/)).toBeTruthy();
  });

  it("puts every rule and automatic outcome beside the summary and keeps unconfirmed statements apart", async () => {
    host();
    open(detail);
    const headline = await screen.findByRole("region", { name: "What this version does" });
    expect(within(headline).getByText(specification.objective)).toBeTruthy();
    expect(within(headline).getByText("Amounts must agree within 2 percent")).toBeTruthy();
    expect(within(headline).getByText("Supplier VAT number must agree")).toBeTruthy();
    expect(within(headline).getByText("A duplicate invoice is rejected")).toBeTruthy();
    const unconfirmed = screen.getByRole("region", { name: "Not confirmed by anybody" });
    expect(within(unconfirmed).getByText("Assumption: VAT is 23 percent")).toBeTruthy();
    expect(within(unconfirmed).getByText(/^What comes in, as a whole \(source not recorded\)/)).toBeTruthy();
    expect(screen.getByText(/No test plan is recorded/)).toBeTruthy();
    expect(screen.getByText("No test result is recorded for this version.")).toBeTruthy();
  });

  it("puts a rule nothing carries out before the decision, in words, and does not block it", async () => {
    host({ read_approval_package: () => pack({ rule_checks: checks }) });
    open(detail);
    const first = await screen.findByRole("region", { name: "Read this first" });
    expect(within(first).getByRole("listitem").textContent).toBe(
      "Amounts must agree within 2 percent - nothing carries out this rule yet",
    );
    expect(within(first).getAllByText(/The test cases are written after approval/)).toHaveLength(1);
    const button = screen.getByRole("button", { name: "Approve this version" });
    expect(first.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    giveReason("Known gap");
    press("Approve this version");
    expect(screen.getByRole("group", { name: "Confirm your decision" }).textContent).toContain("Known gap");
  });

  it("shows a volume statement and a reviewer before the decision, the reviewer as not recorded", async () => {
    const statement = { binding_id: null, capability_id: null, reuse_class: null, test_ids: [], test_note: null };
    host({
      read_approval_package: () =>
        pack({
          rule_checks: [
            {
              ...statement,
              requirement_id: "nfr:volume",
              kind: "VOLUME",
              text: "Expected volume: 200 per day",
              binding_status: "NOT_BOUND_YET",
            },
            {
              ...statement,
              requirement_id: "reviewer",
              kind: "ACTOR",
              text: "Accounts reviewer (human)",
              binding_status: "NOT_RECORDED_BY_DESIGN",
            },
          ],
        }),
    });
    open(detail);
    const first = await screen.findByRole("region", { name: "Read this first" });
    expect(first.textContent).toContain("Expected volume: 200 per day - nothing carries out this expected volume yet");
    expect(first.textContent).toContain("The design does not record what carries these out:Accounts reviewer (human)");
    const button = screen.getByRole("button", { name: "Approve this version" });
    expect(first.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("lists the rules a recorded test plan leaves out", async () => {
    host({
      read_approval_package: () =>
        pack({
          rule_checks: checks.map((item, index) => ({
            ...item,
            binding_status: "REUSE",
            capability_id: "rules.engine",
            test_ids: index === 0 ? ["T1"] : [],
          })),
          test_plan: { test_cases: [], eval_suites: [] } as unknown as NonNullable<ApprovalPackage["test_plan"]>,
        }),
    });
    open(detail);
    const first = await screen.findByRole("region", { name: "Read this first" });
    expect(within(first).getByRole("listitem").textContent).toBe(
      "Supplier VAT number must agree - no test case is linked",
    );
    expect(within(first).queryByText(/written after approval/)).toBeNull();
  });

  it("shows the original answer word for word beside the rule, and says when no source is recorded", async () => {
    const answer = "Within 2 percent, but never above 50 euro\nSame VAT number";
    const base = scenarioHost();
    host({
      read_version: (body) =>
        String(body["artifact_id"]).endsWith(":discovery")
          ? {
              ...discovery,
              turns: [
                {
                  turn_index: 1,
                  question_id: "q.business_rules",
                  question_text: "Which rules apply?",
                  answer_kind: "ANSWERED",
                  answer_text_untrusted: answer,
                  answered_by: anna,
                },
              ],
            }
          : base["read_version"]?.(body),
      read_statement_sources: () => ({
        scenario_id: "inv",
        specification_ref: ref("specification", 1, "c"),
        statements: [
          {
            list_name: "business_rules",
            entry_id: "BR-001",
            text: "Amounts must agree within 2 percent",
            source: "INFERRED",
            turn_index: null,
          },
          {
            list_name: "business_rules",
            entry_id: "BR-002",
            text: "Supplier VAT number must agree",
            source: "NOT_RECORDED",
            turn_index: null,
          },
        ],
      }),
    });
    open(detail);
    const list = await screen.findByRole("list", { name: "No person is asked" });
    const [first, second] = within(list).getAllByRole("listitem");
    expect(first?.querySelector("blockquote")?.textContent).toBe(answer);
    expect(first?.textContent).toContain("Not confirmed by a person");
    expect(second?.textContent).toContain("Source not recorded");
    expect(second?.querySelector("blockquote")).toBeNull();
  });

  it("says in plain words what the scenario does with a connected system and that nobody said so", async () => {
    host({
      read_approval_package: () =>
        pack({
          required_integrations: [{ integration_id: "INT-001", purpose: "Supplier list", direction: "INBOUND" }],
          unconfirmed_statements: [
            {
              list_name: "integrations_required",
              entry_id: "INT-001",
              text: "Supplier list (the scenario only reads from it)",
              source: "INFERRED",
              turn_index: null,
            },
          ],
        }),
      read_statement_sources: () => ({
        scenario_id: "inv",
        specification_ref: ref("specification", 1, "c"),
        statements: [
          {
            list_name: "integrations_required",
            entry_id: "INT-001",
            text: "Supplier list (the scenario only reads from it)",
            source: "INFERRED",
            turn_index: null,
          },
        ],
      }),
    });
    open(detail);

    const connections = await screen.findByRole("region", { name: "Connections" });
    expect(connections.textContent).toContain("Supplier list: the scenario only reads from it.");
    expect(connections.textContent).toContain("Not confirmed by a person");
    expect(connections.textContent).not.toContain("INBOUND");
    const unconfirmed = within(screen.getByRole("region", { name: "Not confirmed by anybody" }));
    expect(unconfirmed.getByText(/Supplier list \(the scenario only reads from it\)/)).toBeTruthy();
  });

  it("names the answer kind, the case kind and the results in words", async () => {
    host({
      read_approval_package: () =>
        pack({
          unconfirmed_turns: [
            {
              turn_index: 1,
              question_id: "q.business_rules",
              question_text: "Which rules apply?",
              answer_kind: "ANSWERED",
              answer_text_untrusted: "Within 2 percent",
              answered_by: anna,
              model_use: null,
            },
          ],
          test_plan: {
            test_cases: [
              {
                test_id: "T1",
                kind: "NEGATIVE",
                description: "A wrong amount",
                expected_outcome: "Rejected",
                expected_handling: "AUTOMATIC",
                criterion_ids: [],
              },
            ],
            eval_suites: [],
          } as unknown as NonNullable<ApprovalPackage["test_plan"]>,
          last_verdict: {
            run_id: "run-7",
            overall: "FAIL",
            criteria: [{ criterion_id: "AC-1", result: "FAIL", evidence_refs: [] }],
          } as unknown as NonNullable<ApprovalPackage["last_verdict"]>,
        }),
    });
    open(detail);

    await waitFor(() =>
      expect(document.body.textContent).toContain(`answer not confirmed (${answerKindWords("ANSWERED")})`));
    expect(document.body.textContent).toContain(`${words("NEGATIVE")}: A wrong amount`);
    expect(document.body.textContent).toContain(`Run run-7: ${words("FAIL")}`);
    expect(document.body.textContent).not.toMatch(/ANSWERED|NEGATIVE|\bFAIL\b/);
  });

  it("never says that everything is confirmed", async () => {
    host({
      read_approval_package: () =>
        pack({
          unconfirmed_facts: [],
          unconfirmed_statements: [
            { list_name: "business_rules", entry_id: "BR-002", text: "Supplier VAT number must agree", source: "INFERRED", turn_index: null },
          ],
        }),
    });
    open(detail);
    const unconfirmed = await screen.findByRole("region", { name: "Not confirmed by anybody" });
    expect(within(unconfirmed).getByText("Rules: Supplier VAT number must agree")).toBeTruthy();
    expect(within(unconfirmed).queryByText(/is recorded\. The record does not/)).toBeNull();
  });

  it("shows where the summary differs from the interview answers", async () => {
    host({
      read_approval_package: () =>
        pack({
          specification_notices: [
            { pointer: "/non_functional", code: "sfx.spec.targets_not_set", message: "the answer was: 200 a day" },
          ],
        }),
    });
    open(detail);
    const first = await screen.findByRole("region", { name: "Read this first" });
    expect(within(first).getByText(/Volume and speed: the answer was: 200 a day/)).toBeTruthy();
  });

  it("says when the summary could not be compared with the interview", async () => {
    host({ read_approval_package: () => pack({ specification_notices: null }) });
    open(detail);
    expect(await screen.findByText(/cannot compare the summary with the interview answers/)).toBeTruthy();
  });

  it("names every changed part of the goal in the words of the summary", async () => {
    const change = (section: string, key: string, before: unknown, after: unknown) => ({
      section,
      key,
      change: "CHANGED",
      before: JSON.stringify(before),
      after: JSON.stringify(after),
    });
    host({
      read_approval_package: () => pack({ previous_approved_ref: ref("blueprint", 1, "e") }),
      diff_blueprint: () => ({
        changes: [
          change("goal", "actor:clerk", { actor_id: "clerk", kind: "HUMAN", role: "Clerk" }, { actor_id: "clerk", kind: "AGENT", role: "Clerk" }),
          change("goal", "non_functional", { volume_per_day: 5 }, { volume_per_day: 9 }),
          change("goal", "title", "PLAN", "CLIENT"),
          change("blueprint", "authority_level", "L0", "L1"),
          change("resolution", "BR-001", { capability_id: null, resolution: "NEW_REQUIRED" }, { capability_id: "rules", resolution: "REUSE_AS_IS" }),
          change("tool", "erp.write", { side_effect: "READ", tool_id: "erp.write" }, { side_effect: "WRITE", tool_id: "erp.write" }),
        ],
      }),
    });
    open(detail);
    const changes = await screen.findByRole("region", { name: "Changes since the last approval" });
    const shown = within(changes)
      .getAllByRole("listitem")
      .map((item) => item.textContent ?? "");
    const expected = [
      ["Changed: Participant clerk", "Software agent"],
      ["Changed: Volume and speed", "9"],
      // A title is shown as typed, also when it equals a code.
      ["PLAN", "CLIENT"],
      ["Changed: Level of action", "Level 1: preparing and drafting"],
      ["Changed: How a need is met BR-001", "reused as it is"],
      ["Changed: Tool erp.write", "Writes: it can change data"],
    ];
    expect(shown).toHaveLength(expected.length);
    expected.forEach((texts, index) => texts.forEach((text) => expect(shown[index]).toContain(text)));
  });

  it("names the cases that failed in the last run", async () => {
    host({
      read_approval_package: () =>
        pack({
          previous_run: {
            run_id: "run-1",
            blueprint_version: 1,
            finished_at: "2026-12-01T10:00:00.000000Z",
            cases: [{ test_id: "T4", outcome: "FAIL" }],
          },
        }),
    });
    open(detail);
    const first = await screen.findByRole("region", { name: "Read this first" });
    expect(within(first).getByText("T4")).toBeTruthy();
  });

  it("says who may decide and lists who and what is involved at a first approval", async () => {
    host();
    open(detail);
    const involved = await screen.findByRole("region", { name: "Who and what is involved" });
    for (const text of ["Accountant (a person)", "Invoice (data class: internal)", "Booked invoice", "no target is set"]) {
      expect(involved.textContent).toContain(text);
    }
    const who = screen.getByRole("region", { name: "Who may decide" }).textContent;
    expect(who).toContain("wrote a version of this design or of its summary may not decide it");
    expect(who).toContain("only answered interview questions may");
  });

  it("shows every success check without a test plan, and the agents and tools with their effect", async () => {
    const read = scenarioHost().read_version;
    host({
      read_version: (body) =>
        body["artifact_id"] === "sfx:inv:blueprint"
          ? {
              ...blueprint,
              agents: [{ agent_id: "invoice_agent", role: "Matches invoices", lifecycle_state: "experimental" }],
              tool_allowlist: [
                { tool_id: "tool.look", side_effect: "READ" },
                { tool_id: "tool.none", side_effect: "NONE" },
                { tool_id: "tool.book", side_effect: "WRITE" },
              ],
            }
          : read?.(body),
    });
    open(detail);

    const success = await screen.findByRole("region", { name: "How success is measured" });
    expect(within(success).getByText("Matched")).toBeTruthy();
    expect(within(success).getByText("95 of 100")).toBeTruthy();
    expect(screen.getByText(/No test plan is recorded/)).toBeTruthy();
    const parts = screen.getByRole("region", { name: "Agents and tools" });
    expect(within(parts).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Matches invoices (invoice_agent, stage: experimental)",
      "tool.book: Writes: it can change data",
      "tool.look: Reads",
      "tool.none: Changes nothing and reads nothing outside",
    ]);
  });

  it("says which platform part must be extended or set up, and with which settings and secrets", async () => {
    const read = scenarioHost().read_version;
    const bound = (binding_id: string, requirement_id: string, resolution: string, configuration_ref: string | null) => ({
      ...blueprint.capability_bindings[0],
      binding_id,
      requirement_id,
      resolution,
      configuration_ref,
    });
    host({
      read_approval_package: () =>
        pack({
          rule_checks: [{ ...(checks[1] as RuleCheck), binding_status: "REUSE", reuse_class: "EXTEND" }],
          integration_plan: { ...plan, integrations: plan.integrations.map((item) => ({ ...item, settings: { folder: "inbox" } })) },
        }),
      read_version: (body) => {
        if (body["artifact_id"] !== "sfx:inv:blueprint") {
          return read?.(body);
        }
        return {
          ...blueprint,
          capability_bindings: [
            bound("b1", "BR-001", "EXTEND", null),
            bound("b2", "OUT-001", "REUSE_WITH_CONFIGURATION", "settings/invoices.json"),
            bound("b3", "INT-001", "REUSE_WITH_CONFIGURATION", null),
          ],
        };
      },
    });
    open(detail);

    const parts = await screen.findByRole("region", { name: "Platform parts used" });
    const [extended, configured, unknown] = within(parts).getAllByRole("listitem").map((item) => item.textContent);
    expect(extended).toBe("Unknown supplier is rejected: rules.engine, to be extended with new code");
    expect(configured).toBe("Booked invoice: rules.engine, reused with settings, settings settings/invoices.json");
    expect(unknown).toContain("which settings is not recorded");
    expect(screen.getAllByText(/existing part vat\.check, to be extended with new code/).length).toBeGreaterThan(0);
    const connections = screen.getByRole("region", { name: "Connections" }).textContent;
    expect(connections).toContain("mail_ref: secretref:lab/mail");
    expect(connections).toContain("Settings: folder: inbox.");
  });

  it("does not say in the list that someone approved when the record is not confirmed", async () => {
    host({
      list_approvals: () => ({
        workspace_id: "ws-1",
        approvals: [{ ...approval, verdict: "UNVERIFIED" }],
        next_after_binding_id: null,
      }),
    });
    open("/approvals");
    const decided = await screen.findByRole("region", { name: "Decided" });
    await within(decided).findByText(/approval not confirmed: a record names maria/);
    expect(decided.textContent).not.toContain("approved by");
  });

  it("names the success checks that no planned test covers", async () => {
    host({
      read_approval_package: () =>
        pack({
          unconfirmed_facts: null,
          unconfirmed_turns: null,
          test_plan: { test_cases: [], eval_suites: [] } as unknown as NonNullable<ApprovalPackage["test_plan"]>,
        }),
    });
    open(detail);
    expect(await screen.findByText("No test case: Matched")).toBeTruthy();
    expect(screen.getByText(/cannot say which interview statements/)).toBeTruthy();
  });

  it("does not show an unconfirmed approval binding as an approval and leaves the decision open", async () => {
    host({ read_approval_package: () => pack({ approvals: [{ ...approval, verdict: "UNVERIFIED" }] }) });
    open(detail);
    expect(await screen.findByText(/the decision records do not confirm it/)).toBeTruthy();
    expect(screen.queryByText(/Approved by/)).toBeNull();
    expect(screen.getByRole("button", { name: "Approve this version" })).toBeTruthy();
  });

  it("approves only with a reason and a confirmation that repeats version and digest", async () => {
    let decided = false;
    const calls = host({
      read_approval_package: () => pack(decided ? { approvals: [approval] } : {}),
      approve_blueprint: () => {
        decided = true;
        return {};
      },
    });
    open(detail);
    await screen.findByRole("button", { name: "Approve this version" });
    press("Approve this version");
    expect(screen.queryByRole("group", { name: "Confirm your decision" })).toBeNull();
    giveReason("  Rules checked  ");
    press("Approve this version");
    const confirmation = screen.getByRole("group", { name: "Confirm your decision" });
    expect(within(confirmation).getByText(digest("e"))).toBeTruthy();
    expect(calls.some((call) => call.operation === "approve_blueprint")).toBe(false);
    press("Confirm approval");
    expect(await screen.findByText("Version 1 is approved for the sandbox.")).toBeTruthy();
    expect(calls.find((call) => call.operation === "approve_blueprint")?.body).toMatchObject({
      reason: "Rules checked",
      reviewed_digest: digest("e"),
      decision_proposal: null,
      blueprint_ref: ref("blueprint", 1, "e"),
    });
    await waitFor(() => expect(screen.queryByRole("button", { name: "Approve this version" })).toBeNull());
  });

  it("shows that the person may not decide and keeps the reason", async () => {
    host({ reject_blueprint: () => new Refusal(403, "sfx.approval.not_permitted", "no right to approve here") });
    open(detail);
    await screen.findByRole("button", { name: "Reject this version" });
    giveReason("Tolerance too wide");
    press("Reject this version");
    press("Confirm rejection");
    expect(await screen.findByText(/sfx\.approval\.not_permitted/)).toBeTruthy();
    expect(screen.getByLabelText<HTMLTextAreaElement>("Reason (required)").value).toBe("Tolerance too wide");
  });

  it("sends nothing when the version was superseded after it was read", async () => {
    let superseded = false;
    const calls = host({ read_approval_package: () => pack(superseded ? { status: "SUPERSEDED" } : {}) });
    open(detail);
    await screen.findByRole("button", { name: "Approve this version" });
    giveReason("Fine");
    press("Approve this version");
    superseded = true;
    press("Confirm approval");
    expect(await screen.findByText(/Nothing was sent/)).toBeTruthy();
    expect(calls.some((call) => call.operation === "approve_blueprint")).toBe(false);
  });

  it("offers no decision on a rejected version", async () => {
    host({
      read_approval_package: () =>
        pack({
          rejection: {
            artifact_ref: ref("blueprint", 1, "e"),
            decided_at: "2026-12-02T10:00:00.000000Z",
            reason: "Wrong rule",
            rejected_by: { principal_id: "maria" } as NonNullable<ApprovalPackage["rejection"]>["rejected_by"],
            rejection_id: "rej-1",
            scenario_id: "inv",
            status: "CURRENT",
            work_item_id: "wi-1",
          },
        }),
    });
    open(detail);
    expect(await screen.findByText(/A rejection is final for this version\. Reason: Wrong rule/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Approve this version" })).toBeNull();
  });
});

describe("approve step (SCR-07)", () => {
  it("shows the package and how it reaches an approver, with nothing to submit", async () => {
    host();
    open("/scenarios/inv/approve");
    expect(await screen.findByRole("link", { name: "this version in the approval inbox" })).toBeTruthy();
    expect(screen.getByText(/There is nothing to send/)).toBeTruthy();
    expect(screen.getByRole("region", { name: "Who may decide" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /submit|request|approve/i })).toBeNull();
  });

  it("says when there is no design yet", async () => {
    serve(scenarioHost(["specification"]));
    open("/scenarios/inv/approve");
    expect(await screen.findByText(/No design is recorded yet/)).toBeTruthy();
  });
});

describe("the inbox with the values the service writes", () => {
  it("shows none of them as a code", async () => {
    host();
    open("/approvals");
    await screen.findAllByText(/invoice/i);
    await waitFor(() => expect(screen.queryByText(/^Loading/)).toBeNull());

    expect(shownCodes()).toEqual([]);
  });
});

describe("approvals in Polish", () => {
  beforeEach(() => {
    vi.spyOn(navigator, "languages", "get").mockReturnValue(["pl-PL"]);
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("lists what waits and what was decided", async () => {
    host();
    open("/approvals");

    expect(await screen.findByRole("heading", { name: "Skrzynka zatwierdzeń" })).toBeTruthy();
    expect(await screen.findByText(/zatwierdzenie: maria/)).toBeTruthy();
    expect(screen.getByText("Uzasadnienie: Checked")).toBeTruthy();
    expect(shownCodes()).toEqual([]);
  });

  it("shows why the waiting versions could not be read", async () => {
    host({ list_pending_approvals: () => new Refusal(503, "sfx.store.unavailable", "down") });
    open("/approvals");

    expect(await screen.findByText(/sfx\.store\.unavailable/)).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Czekają na decyzję" })).toBeTruthy();
  });

  it("shows the package, approves the version and says so", async () => {
    host({ approve_blueprint: () => ({ ...approval }) });
    open(detail);
    await screen.findByRole("region", { name: "Co robi ta wersja" });
    fireEvent.change(screen.getByLabelText("Uzasadnienie (wymagane)"), { target: { value: "Sprawdzone" } });

    press("Zatwierdź tę wersję");
    press("Potwierdź zatwierdzenie");

    expect(await screen.findByText("Wersja 1 jest zatwierdzona do sandboxa.")).toBeTruthy();
  });

  it("shows why the decision was refused", async () => {
    host({ approve_blueprint: () => new Refusal(403, "sfx.approval.not_permitted", "You may not decide this.") });
    open(detail);
    await screen.findByRole("region", { name: "Co robi ta wersja" });
    fireEvent.change(screen.getByLabelText("Uzasadnienie (wymagane)"), { target: { value: "Sprawdzone" } });

    press("Zatwierdź tę wersję");
    press("Potwierdź zatwierdzenie");

    expect(await screen.findByText("You may not decide this.")).toBeTruthy();
  });

  it("says on the Approve step how the version reaches an approver", async () => {
    host();
    open("/scenarios/inv/approve");

    expect(await screen.findByRole("heading", { name: "Jak trafia do osoby zatwierdzającej" })).toBeTruthy();
    cleanup();
    host({ read_approval_package: () => new Refusal(403, "sfx.approval.not_permitted", "You may not read this.") });
    open("/scenarios/inv/approve");
    expect(await screen.findByText("You may not read this.")).toBeTruthy();
  });
});
