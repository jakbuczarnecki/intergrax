import type { ReactNode } from "react";
// The rows of the path, from the records read. The state of a lifecycle step is the service's; the one thing
// added is that the first step in order that is not done is the one a person waits on.
import type { pathTexts } from "../../language/catalog/screens/path";
import type { shellTexts } from "../../language/catalog/shell";
import type { Schemas } from "../shared/api";
import { stepPath } from "../shared/steps";
import type { Facts, Stamp } from "./usePath";

export type PathState = "done" | "waiting" | "refused" | "notReached" | "unknown";

export interface Row {
  id: string;
  name: string;
  state: PathState;
  /** Who has to act; only for a waiting or refused step. */
  who?: string | undefined;
  /** Since when it waits, when it was done or when it was refused, from a record. */
  moment?: string | undefined;
  /** Who made the record of that moment. */
  by?: Schemas["PrincipalRef"] | undefined;
  note: ReactNode;
  to?: string | undefined;
}

export interface RowTexts {
  path: typeof pathTexts.en;
  steps: typeof shellTexts.en.step;
  sentence: (sentence: string) => ReactNode;
  who: (principal: Schemas["PrincipalRef"]) => string;
  moment: (timestamp: string) => string;
}

type StepId = Schemas["StepView"]["step_id"];

/** In order; `improve` is a repeat of the path and not a step of it. */
const BEFORE_LINKS: StepId[] = ["describe", "discover", "understand", "design"];
const AFTER_LINKS: StepId[] = ["configure", "approve", "build", "test", "run", "present"];

const done = (stamp: Stamp) => ({ state: "done" as const, moment: stamp.created_at, by: stamp.created_by });

function lifecycle(id: StepId, facts: Facts, scenarioId: string, text: RowTexts): Row {
  const step = facts.steps.find((item) => item.step_id === id);
  const t = text.path;
  const row: Row = {
    id,
    name: text.steps[id],
    state: "unknown",
    note: step?.reason ? text.sentence(step.reason) : "",
    to: stepPath(scenarioId, id),
  };
  const stamp = facts.stamps[id];
  const author = facts.pending?.author;
  const approver = author ? t.role.approverNot(text.who(author)) : t.role.approver;
  const who = id === "approve" ? approver : t.role.engineer;
  switch (step?.status) {
    case "done":
      return { ...row, ...(stamp ? done(stamp) : { state: "done" }) };
    case "blocked":
      return { ...row, state: "refused", who, moment: stamp?.created_at, by: stamp?.created_by };
    case "in_progress":
    case "invalidated": {
      const since = step.since ?? (id === "approve" ? facts.pending?.created_at : undefined);
      return { ...row, state: "waiting", who, moment: since };
    }
    case "not_started":
      return { ...row, state: "notReached" };
    default:
      return row;
  }
}

function opportunity(facts: Facts, scenarioId: string, text: RowTexts): Row {
  const t = text.path;
  const entry = facts.entry;
  const row: Row = { id: "opportunity", name: t.step.opportunity, state: "notReached", note: t.opportunity.none };
  if (!entry) {
    return row;
  }
  const seen = t.opportunity.firstSeen(text.moment(entry.first_seen));
  const decided = entry.history.filter((event) => event.kind === "DECIDED").at(-1);
  const found = { ...row, to: "/opportunities" };
  const decision = { moment: decided?.at, by: decided?.by ?? undefined };
  if (entry.answered_by.some((item) => item.scenario_id === scenarioId)) {
    return { ...found, ...decision, state: "done", note: `${t.opportunity.opened} ${seen}` };
  }
  if (entry.state === "DECLINED") {
    return { ...found, ...decision, state: "refused", note: `${t.opportunity.declined} ${seen}` };
  }
  if (entry.state === "ACCEPTED") {
    if (entry.answered_by.length > 0) {
      return { ...found, ...decision, state: "done", note: `${t.opportunity.opened} ${seen}` };
    }
    const note = `${t.opportunity.accepted} ${seen}`;
    return { ...found, state: "waiting", who: t.role.engineer, moment: decided?.at, note };
  }
  const note = `${t.opportunity.undecided} ${seen}`;
  return { ...found, state: "waiting", who: t.role.decider, moment: entry.first_seen, note };
}

function links(facts: Facts, scenarioId: string, text: RowTexts): Row {
  const t = text.path;
  const view = facts.links;
  const row: Row = {
    id: "links",
    name: t.step.links,
    state: "notReached",
    note: t.links.noSpecification,
    to: stepPath(scenarioId, "design"),
  };
  if (!view.specification_ref) {
    return row;
  }
  if (view.declared_for_current && view.declaration) {
    return { ...row, ...done(view.declaration), note: t.links.declared };
  }
  if (view.other_scenarios.length === 0 && !view.next_after_scenario_id) {
    return { ...row, state: "done", note: t.links.alone };
  }
  return { ...row, state: "waiting", who: t.role.engineer, note: t.links.undeclared };
}

function proposal(facts: Facts, scenarioId: string, text: RowTexts): Row {
  const t = text.path;
  const to = `/scenarios/${encodeURIComponent(scenarioId)}/proposal`;
  const row: Row = { id: "proposal", name: t.step.proposal, state: "notReached", note: t.proposal.none, to };
  if (!facts.proposal) {
    return row;
  }
  const { package: pack, approval } = facts.proposal;
  if (!approval) {
    const note = t.proposal.unapproved(pack.version);
    return { ...row, state: "waiting", who: t.role.approver, moment: pack.created_at, note };
  }
  const by: Schemas["PrincipalRef"] = approval.approver;
  return { ...row, state: "done", moment: approval.created_at, by, note: t.proposal.approved(pack.version) };
}

function measurement(facts: Facts, scenarioId: string, text: RowTexts): Row {
  const t = text.path;
  const to = `/scenarios/${encodeURIComponent(scenarioId)}/measurement`;
  const row: Row = { id: "measurement", name: t.step.measurement, state: "notReached", note: t.measurement.none, to };
  if (!facts.plan) {
    return row;
  }
  const { plan, approval } = facts.plan;
  if (!approval) {
    const note = t.measurement.unapproved(plan.version);
    return { ...row, state: "waiting", who: t.role.approver, moment: plan.created_at, note };
  }
  const by: Schemas["PrincipalRef"] = approval.approver;
  return { ...row, state: "done", moment: approval.created_at, by, note: t.measurement.approved(plan.version) };
}

function schedule(facts: Facts, scenarioId: string, text: RowTexts): Row {
  const t = text.path;
  const to = `/scenarios/${encodeURIComponent(scenarioId)}/operation`;
  const row: Row = { id: "schedule", name: t.step.schedule, state: "notReached", note: t.schedule.notDeployed, to };
  const { deployment, incident } = facts;
  if (incident && !incident.resumption) {
    const stopped = { moment: incident.suspended_at, by: incident.suspended_by, note: t.schedule.stopped };
    return { ...row, ...stopped, state: "refused", who: t.role.operator };
  }
  if (facts.schedule) {
    return { ...row, ...done(facts.schedule), note: t.schedule.scheduled };
  }
  if (!deployment) {
    return row;
  }
  const waiting = { state: "waiting" as const, who: t.role.operator, moment: deployment.created_at };
  return { ...row, ...waiting, note: t.schedule.unscheduled };
}

function monitoring(facts: Facts, scenarioId: string, text: RowTexts): Row {
  const t = text.path;
  const to = `/scenarios/${encodeURIComponent(scenarioId)}/monitoring`;
  const row: Row = { id: "monitoring", name: t.step.monitoring, state: "notReached", note: t.monitoring.noPlan, to };
  if (!facts.limits) {
    return row;
  }
  if (!facts.evaluation) {
    const waiting = { state: "waiting" as const, who: t.role.operator, moment: facts.limits.created_at };
    return { ...row, ...waiting, note: t.monitoring.unmeasured };
  }
  return { ...row, ...done(facts.evaluation), note: t.monitoring.measured(facts.alerts) };
}

export function pathRows(facts: Facts, scenarioId: string, text: RowTexts): Row[] {
  const t = text.path;
  const chain = [
    ...BEFORE_LINKS.map((id) => lifecycle(id, facts, scenarioId, text)),
    links(facts, scenarioId, text),
    ...AFTER_LINKS.map((id) => lifecycle(id, facts, scenarioId, text)),
    proposal(facts, scenarioId, text),
    measurement(facts, scenarioId, text),
    schedule(facts, scenarioId, text),
    monitoring(facts, scenarioId, text),
  ];

  // The first step that is not done waits for a person, since the latest record of the steps before it.
  let latest: string | undefined = facts.entry?.first_seen;
  const first = chain.findIndex((row) => row.state !== "done");
  const rows = chain.map((row, index) => {
    const before = latest;
    if (row.state === "done" && row.moment && (!latest || row.moment > latest)) {
      latest = row.moment;
    }
    if (index !== first) {
      return row.state === "waiting" && !row.moment ? { ...row, moment: before } : row;
    }
    if (row.state !== "notReached" && row.state !== "waiting") {
      return row;
    }
    const operator = row.id === "schedule" || row.id === "monitoring";
    const who = row.who ?? (row.id === "approve" ? t.role.approver : operator ? t.role.operator : t.role.engineer);
    return { ...row, state: "waiting" as const, who, moment: row.moment ?? before };
  });

  const value: Row = { id: "value", name: t.step.value, state: "notReached", note: t.value };
  return [opportunity(facts, scenarioId, text), ...rows, value];
}

/** Time from the step before to each done step, in milliseconds; nothing where the records do not give it. */
export function durations(rows: readonly Row[]): Map<string, number> {
  const found = new Map<string, number>();
  let last: number | undefined;
  for (const row of rows) {
    if (row.state !== "done" || !row.moment) {
      continue;
    }
    const moment = Date.parse(row.moment);
    if (last !== undefined && moment >= last) {
      found.set(row.id, moment - last);
    }
    last = moment;
  }
  return found;
}
