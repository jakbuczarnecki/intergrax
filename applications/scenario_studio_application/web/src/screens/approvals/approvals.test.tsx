import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  digest,
  open,
  ref,
  Refusal,
  scenarioHost,
  serve,
  specification,
  type Handlers,
} from "../common-c/testing/host";
import type { ApprovalPackage, Decision } from "../common-c/types";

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
  unconfirmed_facts: [{ fact_id: "assume:1-1", statement: "VAT is 23 percent", source: "INFERRED", confidence_bp: 1 }],
  unconfirmed_turns: [],
  ...overrides,
});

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
    host();
    open("/approvals");
    expect(await screen.findByRole("link", { name: "invoice_check (inv), design version 1" })).toBeTruthy();
    expect(screen.getByText(/Level 2: running in the sandbox/)).toBeTruthy();
    expect(await screen.findByText(/approved by maria/)).toBeTruthy();
    expect(screen.getByText("Reason: Checked")).toBeTruthy();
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
    expect(within(unconfirmed).getByText(/Business rules \(Inferred/)).toBeTruthy();
    expect(screen.getByText(/No test plan is recorded/)).toBeTruthy();
    expect(screen.getByText("No test result is recorded for this version.")).toBeTruthy();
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
