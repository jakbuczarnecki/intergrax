// The records the path of one scenario is read from. Reads only; nothing is decided here.
import { SfxError } from "../../api/errors";
import type { Schemas } from "../shared/api";
import { useLoad } from "../shared/hooks";
import { readPortfolio } from "../shared/portfolio";
import { readVersion, type Door } from "../shared/reads";
import type { ArtifactSummary, ScenarioSummary } from "../shared/types";

export interface Stamp {
  created_at: string;
  created_by: Schemas["PrincipalRef"];
}

export interface Incident extends Stamp {
  suspended_at: string;
  suspended_by: Schemas["PrincipalRef"];
  resumption: unknown;
}

export interface Facts {
  entry: Schemas["PortfolioEntry"] | null;
  steps: Schemas["StepView"][];
  /** The record behind each step that names one. */
  stamps: Partial<Record<Schemas["StepView"]["step_id"], Stamp>>;
  links: Schemas["LinkDeclarationView"];
  pending: Schemas["PendingApproval"] | null;
  proposal: Schemas["ProposalView"] | null;
  plan: Schemas["PlanVersionEntry"] | null;
  deployment: Stamp | null;
  schedule: Stamp | null;
  incident: Incident | null;
  limits: Stamp | null;
  evaluation: Stamp | null;
  alerts: number;
}

async function notFoundIsNone<T>(work: Promise<T>): Promise<T | null> {
  try {
    return await work;
  } catch (error) {
    if (error instanceof SfxError && error.code === "sfx.persistence.not_found") {
      return null;
    }
    throw error;
  }
}

async function readPending(door: Door, scenarioId: string) {
  const { client, workspace } = door;
  let after: string | null = null;
  do {
    const { record }: { record: Schemas["PendingApprovalListView"] } = await client.call(
      "list_pending_approvals",
      { workspace_id: workspace, after_scenario_id: after, limit: 100 },
      { workspace },
    );
    const found = record.pending.find((item) => item.scenario_id === scenarioId);
    if (found) {
      return found;
    }
    after = record.next_after_scenario_id;
  } while (after);
  return null;
}

async function readPlan(door: Door, scenarioId: string) {
  const { client, workspace } = door;
  let last: Schemas["PlanVersionEntry"] | null = null;
  let after: number | null = 0;
  while (after !== null) {
    const { record }: { record: Schemas["MeasurementPlanPageView"] } = await client.call(
      "read_measurement_plans",
      { workspace_id: workspace, scenario_id: scenarioId, approvals: [], after_version: after, limit: 100 },
      { workspace },
    );
    last = record.entries.at(-1) ?? last;
    after = record.next_after_version;
  }
  return last;
}

async function readFacts(door: Door, scenarioId: string, artifacts: ArtifactSummary[]): Promise<Facts> {
  const { client, workspace } = door;
  const target = { workspace_id: workspace, scenario_id: scenarioId };
  const options = { workspace };

  /** The newest record among the artifacts of one kind. */
  const newest = async <T extends Stamp>(kind: string): Promise<T | null> => {
    const found = await Promise.all(
      artifacts
        .filter((item) => item.kind === kind)
        .map((item) => readVersion<T>(door, scenarioId, item.artifact_id, item.latest_version)),
    );
    return found.sort((a, b) => a.created_at.localeCompare(b.created_at)).at(-1) ?? null;
  };

  const [portfolio, steps, links, pending, proposal, plan] = await Promise.all([
    readPortfolio(client, workspace),
    client.call("read_steps", target, options),
    client.call("links_read", { ...target, after_scenario_id: null, limit: 1 }, options),
    readPending(door, scenarioId),
    notFoundIsNone(client.call("read_proposal", target, options)),
    readPlan(door, scenarioId),
  ]);
  const stamps: Facts["stamps"] = {};
  await Promise.all(
    steps.record.steps.map(async (step) => {
      if (step.record_ref) {
        const { artifact_id, version } = step.record_ref;
        stamps[step.step_id] = await readVersion<Stamp>(door, scenarioId, artifact_id, version);
      }
    }),
  );

  return {
    entry:
      portfolio.entries.find((item) => item.answered_by.some((by) => by.scenario_id === scenarioId)) ??
      portfolio.entries.find((item) => item.findings.some((found) => found.scenario_id === scenarioId)) ??
      null,
    steps: steps.record.steps,
    stamps,
    links: links.record,
    pending,
    proposal: proposal?.record ?? null,
    plan,
    deployment: await newest("deployment-record"),
    schedule: await newest("diagnosis-schedule"),
    incident: await newest<Incident>("incident-record"),
    limits: await newest("indicator-plan"),
    evaluation: await newest("production-evaluation"),
    alerts: artifacts.filter((item) => item.kind === "production-alert").length,
  };
}

export function usePath(door: Door, summary: ScenarioSummary, artifacts: ArtifactSummary[]) {
  const versions = artifacts.map((item) => `${item.artifact_id}@${item.latest_version}`).join(",");
  return useLoad(`path ${door.workspace} ${summary.scenario_id} ${summary.digest} ${versions}`, () =>
    readFacts(door, summary.scenario_id, artifacts),
  );
}
