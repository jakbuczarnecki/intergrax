import { type Carried, type Names } from "../shared/CarriedOver";
import { type InterviewState } from "../shared/statements";
import { TARGET } from "../shared/summaryParts";
import type { Spec } from "./reads";

interface Input {
  rules: Record<string, string>;
  decisions: Record<string, boolean>;
  latency: string;
  volume: string;
}

export interface Draft extends Input {
  /** The version the person started to edit. */
  version: number;
  /** Digest of the version the person started to edit. */
  base: string;
  /** The interview the person saw when they started; saving takes its answers in again. */
  interview: InterviewState | null;
  /** The fields as they were when the person started. */
  from: { input: Input; names: Names };
  /** Set when the person took the input over to a newer version. */
  carried?: Carried[];
}

export function draftOf(spec: Spec, interview: InterviewState | null): Draft {
  const input = inputOf(spec);
  const names = {
    rules: Object.fromEntries(spec.business_rules.map((rule) => [rule.rule_id, `Rule ${rule.rule_id}`])),
    decisions: Object.fromEntries(spec.decision_points.map((item) => [item.decision_id, item.description])),
    latency: TARGET.latency_p95_target_ms,
    volume: TARGET.volume_per_day,
  };
  return { version: spec.version, base: spec.canonical_digest, interview, from: { input, names }, ...input };
}

/** One field in words. */
export function told(part: string, value: unknown): string {
  if (typeof value === "boolean") {
    return value ? "a person must approve" : "no approval needed";
  }
  return String(value).trim() || (part === "rules" ? "nothing" : "no target");
}

export const inputIn = ({ rules, decisions, latency, volume }: Input): Input => ({ rules, decisions, latency, volume });

export function inputOf(spec: Spec): Input {
  return {
    rules: Object.fromEntries(spec.business_rules.map((rule) => [rule.rule_id, rule.statement])),
    decisions: Object.fromEntries(spec.decision_points.map((item) => [item.decision_id, item.requires_human_approval])),
    latency: String(spec.non_functional.latency_p95_target_ms ?? ""),
    volume: String(spec.non_functional.volume_per_day ?? ""),
  };
}

/** The fields the person changed, and every earlier manual edit, which the server would otherwise drop. */
export function editsOf(spec: Spec, draft: Draft): Record<string, unknown> {
  const before = draftOf(spec, draft.interview);
  const edits: Record<string, unknown> = {};
  for (const [field, provenance] of Object.entries(spec.field_provenance)) {
    if (provenance === "MANUAL_EDIT") {
      edits[field] = spec[field as keyof Spec];
    }
  }
  if (JSON.stringify(before.rules) !== JSON.stringify(draft.rules)) {
    edits["business_rules"] = spec.business_rules.map((rule) => ({
      ...rule,
      statement: draft.rules[rule.rule_id] ?? rule.statement,
    }));
  }
  if (JSON.stringify(before.decisions) !== JSON.stringify(draft.decisions)) {
    edits["decision_points"] = spec.decision_points.map((item) => ({
      ...item,
      requires_human_approval: draft.decisions[item.decision_id] ?? item.requires_human_approval,
    }));
  }
  if (before.latency !== draft.latency || before.volume !== draft.volume) {
    edits["non_functional"] = {
      latency_p95_target_ms: draft.latency.trim() ? Number(draft.latency) : null,
      volume_per_day: draft.volume.trim() ? Number(draft.volume) : null,
    };
  }
  return edits;
}
