// What a design is made of, in one set of words for the canvas, the form, the rule check and the approval.
import type { Specification } from "./types";

/** How a platform part meets a need of the summary. */
export const REUSE: Readonly<Record<string, string>> = {
  REUSE_AS_IS: "reused as it is",
  REUSE_WITH_CONFIGURATION: "reused with settings",
  EXTEND: "to be extended with new code",
  NEW_REQUIRED: "must be built",
  UNRESOLVED: "not resolved",
};

/** What a tool may do, as a choice; the approval lists the strongest effect first. */
export const EFFECT = [
  ["NONE", "Changes nothing and reads nothing outside"],
  ["READ", "Reads"],
  ["WRITE", "Writes: it can change data"],
] as const;

export const effectWords = (effect: string) => EFFECT.find(([code]) => code === effect)?.[1] ?? effect;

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
