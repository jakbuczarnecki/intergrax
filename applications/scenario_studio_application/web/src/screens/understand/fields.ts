// How each editable field of the summary is shown and edited. The shapes are those of the generated
// types; the values are checked by the service only.
import type { Specification } from "../common-c/types";

export type FieldName =
  | "title"
  | "objective"
  | "actors"
  | "inputs"
  | "outputs"
  | "business_rules"
  | "decision_points"
  | "integrations_required"
  | "non_functional"
  | "acceptance_criteria"
  | "authority_level_requested";

export type Member =
  | { key: string; label: string; type: "text" }
  | { key: string; label: string; type: "number" }
  | { key: string; label: string; type: "flag" }
  | { key: string; label: string; type: "choice"; options: readonly string[] };

export interface FieldShape {
  name: FieldName;
  label: string;
  /** `value`: one plain value; `record`: one object; `list`: entries with their own statements. */
  shape: "value" | "record" | "list";
  members: readonly Member[];
  /** The member that says what an entry states. */
  main?: string;
}

/** A new entry; a box left unchecked says no, so it is sent as no and not left out. */
export const newEntry = (field: FieldShape): Entry =>
  Object.fromEntries(field.members.filter((item) => item.type === "flag").map((item) => [item.key, false]));

const text = (key: string, label: string): Member => ({ key, label, type: "text" });
const CLASSIFICATIONS = ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"] as const;

export const FIELDS: readonly FieldShape[] = [
  { name: "title", label: "Title", shape: "value", members: [text("value", "Title")] },
  { name: "objective", label: "Goal", shape: "value", members: [text("value", "Goal")] },
  {
    name: "actors",
    label: "Who takes part",
    shape: "list",
    main: "role",
    members: [
      text("actor_id", "ID"),
      text("role", "Role"),
      { key: "kind", label: "Kind", type: "choice", options: ["HUMAN", "SYSTEM", "AGENT"] },
    ],
  },
  {
    name: "inputs",
    label: "What comes in",
    shape: "list",
    main: "description",
    members: [
      text("input_id", "ID"),
      text("description", "Description"),
      { key: "data_classification", label: "Data classification", type: "choice", options: CLASSIFICATIONS },
    ],
  },
  {
    name: "outputs",
    label: "What comes out",
    shape: "list",
    main: "description",
    members: [text("output_id", "ID"), text("description", "Description")],
  },
  {
    name: "business_rules",
    label: "Rules",
    shape: "list",
    main: "statement",
    members: [
      text("rule_id", "ID"),
      text("statement", "Rule"),
      { key: "deterministic", label: "Applied automatically as a fixed rule", type: "flag" },
    ],
  },
  {
    name: "decision_points",
    label: "Decisions",
    shape: "list",
    main: "description",
    members: [
      text("decision_id", "ID"),
      text("description", "Decision"),
      { key: "requires_human_approval", label: "A person must approve it", type: "flag" },
    ],
  },
  {
    name: "integrations_required",
    label: "Connected systems",
    shape: "list",
    main: "purpose",
    members: [
      text("integration_id", "ID"),
      text("purpose", "Purpose"),
      { key: "direction", label: "The scenario", type: "choice", options: ["INBOUND", "OUTBOUND", "BIDIRECTIONAL"] },
    ],
  },
  {
    name: "non_functional",
    label: "Volume and speed",
    shape: "record",
    members: [
      { key: "volume_per_day", label: "Cases per day", type: "number" },
      { key: "latency_p95_target_ms", label: "Time target for one case (milliseconds, 95th percentile)", type: "number" },
    ],
  },
  {
    name: "acceptance_criteria",
    label: "How success is measured",
    shape: "list",
    main: "statement",
    members: [text("criterion_id", "ID"), text("statement", "Goal"), text("measured_by", "Measure")],
  },
  {
    name: "authority_level_requested",
    label: "Level of action requested",
    shape: "value",
    members: [{ key: "value", label: "Level", type: "choice", options: ["L0", "L1", "L2"] }],
  },
];

export type Entry = Record<string, unknown>;

/** The stored value of a field as a list of editable entries. */
export function toEntries(field: FieldShape, specification: Specification): Entry[] {
  const value: unknown = specification[field.name];
  if (field.shape === "value") {
    return [{ value }];
  }
  return field.shape === "record" ? [{ ...(value as Entry) }] : (value as Entry[]).map((entry) => ({ ...entry }));
}

export function fromEntries(field: FieldShape, entries: Entry[]): unknown {
  if (field.shape === "value") {
    return entries[0]?.["value"];
  }
  return field.shape === "record" ? entries[0] : entries;
}

/**
 * The service composes every version from the interview again and applies only the edits sent with it,
 * so earlier hand edits travel with the new one.
 */
export function editsFor(specification: Specification, name: FieldName, value: unknown): Record<string, unknown> {
  const earlier = FIELDS.filter((field) => specification.field_provenance[field.name] === "MANUAL_EDIT").map(
    (field) => [field.name, specification[field.name]] as const,
  );
  return { ...Object.fromEntries(earlier), [name]: value };
}
