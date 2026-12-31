// One model of the design, drawn as a canvas and as a list, so both always hold the same content.
// The design record has no connections, so none is invented: entries are grouped by what they are.
import type { Blueprint, Resolution, Specification } from "../common-c/types";

export interface Node {
  id: string;
  text: string;
  note?: string;
}

export interface Group {
  key: string;
  title: string;
  lane: "in" | "work" | "out" | "person";
  nodes: Node[];
  empty: string;
}

export const REUSE: Record<string, string> = {
  REUSE_AS_IS: "reused as it is",
  REUSE_WITH_CONFIGURATION: "reused with settings",
  EXTEND: "needs an extension",
  NEW_REQUIRED: "must be built",
  UNRESOLVED: "not resolved",
};

/** The words of every need of the summary, by its code. */
export function statementsOf(specification: Specification): Map<string, string> {
  const { latency_p95_target_ms: latency, volume_per_day: volume } = specification.non_functional;
  return new Map<string, string>([
    ...specification.business_rules.map((item) => [item.rule_id, item.statement] as const),
    ...specification.decision_points.map((item) => [item.decision_id, item.description] as const),
    ...specification.integrations_required.map((item) => [item.integration_id, item.purpose] as const),
    ...specification.inputs.map((item) => [item.input_id, item.description] as const),
    ...specification.outputs.map((item) => [item.output_id, item.description] as const),
    ...specification.acceptance_criteria.map((item) => [item.criterion_id, item.statement] as const),
    ...(latency === null || latency === undefined ? [] : [["nfr:latency", `Answer within ${latency} ms`] as const]),
    ...(volume === null || volume === undefined ? [] : [["nfr:volume", `Handle ${volume} cases per day`] as const]),
  ]);
}

export function buildModel(blueprint: Blueprint, specification: Specification, report: Resolution | null): Group[] {
  const statements = statementsOf(specification);
  const meaning = (requirement: string) => statements.get(requirement) ?? requirement;
  const bound = new Set(blueprint.capability_bindings.map((item) => item.requirement_id));
  const part = (requirement: string, note: string) =>
    bound.has(requirement) ? note : `${note}; nothing carries this out yet`;
  const open = report?.resolutions.filter((row) => !bound.has(row.requirement_id)) ?? [];

  return [
    {
      key: "inputs",
      title: "What comes in",
      lane: "in",
      empty: "No input is named.",
      nodes: specification.inputs.map((item) => ({ id: item.input_id, text: item.description })),
    },
    {
      key: "systems",
      title: "Connected systems",
      lane: "in",
      empty: "No system is connected.",
      nodes: specification.integrations_required.map((item) => ({ id: item.integration_id, text: item.purpose })),
    },
    {
      key: "rules",
      title: "Fixed rules, without a person",
      lane: "work",
      empty: "No fixed rule is recorded.",
      nodes: specification.business_rules
        .filter((item) => item.deterministic)
        .map((item) => ({ id: item.rule_id, text: item.statement, note: part(item.rule_id, "no person is asked") })),
    },
    {
      key: "judged",
      title: "Rules that are not fixed",
      lane: "work",
      empty: "None.",
      nodes: specification.business_rules
        .filter((item) => !item.deterministic)
        .map((item) => ({ id: item.rule_id, text: item.statement, note: part(item.rule_id, "not a fixed rule") })),
    },
    {
      key: "automatic",
      title: "Decisions without a person",
      lane: "work",
      empty: "None.",
      nodes: specification.decision_points
        .filter((item) => !item.requires_human_approval)
        .map((item) => ({ id: item.decision_id, text: item.description, note: part(item.decision_id, "no person is asked") })),
    },
    {
      key: "agents",
      title: "Agents",
      lane: "work",
      empty: "No agent is named.",
      nodes: blueprint.agents.map((item) => ({ id: item.agent_id, text: item.role, note: item.lifecycle_state })),
    },
    {
      key: "capabilities",
      title: "Platform parts used",
      lane: "work",
      empty: "None.",
      nodes: blueprint.capability_bindings.map((item) => ({
        id: item.binding_id,
        text: meaning(item.requirement_id),
        note: `${item.capability_id}, ${REUSE[item.resolution] ?? item.resolution}`,
      })),
    },
    {
      key: "open",
      title: "Without a platform part",
      lane: "work",
      empty: report ? "Every requirement has a platform part." : "The capability report is not available.",
      nodes: open.map((row) => ({
        id: row.requirement_id,
        text: meaning(row.requirement_id),
        note: `${REUSE[row.resolution] ?? row.resolution}: ${row.rationale}`,
      })),
    },
    {
      key: "outputs",
      title: "What comes out",
      lane: "out",
      empty: "No output is named.",
      nodes: specification.outputs.map((item) => ({ id: item.output_id, text: item.description })),
    },
    {
      key: "person",
      title: "These cases go to a person",
      lane: "person",
      empty: "The summary names no case that a person decides.",
      nodes: specification.decision_points
        .filter((item) => item.requires_human_approval)
        .map((item) => ({ id: item.decision_id, text: item.description, note: part(item.decision_id, "Exception path: a person decides") })),
    },
  ];
}
