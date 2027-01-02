// How each editable field of the summary is shown and edited. The shapes are those of the generated
// types; the values are checked by the service only.
import { understandScreenTexts } from "../../language/catalog/screens/understand";
import { useLanguage } from "../../language/context";
import { SOURCE_LANGUAGE, type Language } from "../../language/language";
import { perLanguage } from "../../language/perLanguage";
import { CLASSIFICATIONS, partsIn, type PartName } from "../shared/summaryParts";
import type { Specification } from "../shared/types";

export type Member =
  | { key: string; label: string; type: "text" }
  | { key: string; label: string; type: "number" }
  | { key: string; label: string; type: "flag" }
  | { key: string; label: string; type: "choice"; options: readonly string[] };

export interface FieldShape {
  name: PartName;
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

function fieldsOf(language: Language): readonly FieldShape[] {
  const { member } = understandScreenTexts[language];
  const { PART, TARGET } = partsIn(language);
  return [
    { name: "title", label: PART.title, shape: "value", members: [text("value", PART.title)] },
    { name: "objective", label: PART.objective, shape: "value", members: [text("value", PART.objective)] },
    {
      name: "actors",
      label: PART.actors,
      shape: "list",
      main: "role",
      members: [
        text("actor_id", member.id),
        text("role", member.role),
        { key: "kind", label: member.kind, type: "choice", options: ["HUMAN", "SYSTEM", "AGENT"] },
      ],
    },
    {
      name: "inputs",
      label: PART.inputs,
      shape: "list",
      main: "description",
      members: [
        text("input_id", member.id),
        text("description", member.description),
        { key: "data_classification", label: member.dataClassification, type: "choice", options: CLASSIFICATIONS },
      ],
    },
    {
      name: "outputs",
      label: PART.outputs,
      shape: "list",
      main: "description",
      members: [text("output_id", member.id), text("description", member.description)],
    },
    {
      name: "business_rules",
      label: PART.business_rules,
      shape: "list",
      main: "statement",
      members: [
        text("rule_id", member.id),
        text("statement", member.rule),
        { key: "deterministic", label: member.fixedRule, type: "flag" },
      ],
    },
    {
      name: "decision_points",
      label: PART.decision_points,
      shape: "list",
      main: "description",
      members: [
        text("decision_id", member.id),
        text("description", member.decision),
        { key: "requires_human_approval", label: member.mustApprove, type: "flag" },
      ],
    },
    {
      name: "integrations_required",
      label: PART.integrations_required,
      shape: "list",
      main: "purpose",
      members: [
        text("integration_id", member.id),
        text("purpose", member.purpose),
        { key: "direction", label: member.direction, type: "choice", options: ["INBOUND", "OUTBOUND", "BIDIRECTIONAL"] },
      ],
    },
    {
      name: "non_functional",
      label: PART.non_functional,
      shape: "record",
      members: [
        { key: "volume_per_day", label: TARGET.volume_per_day, type: "number" },
        { key: "latency_p95_target_ms", label: TARGET.latency_p95_target_ms, type: "number" },
      ],
    },
    {
      name: "acceptance_criteria",
      label: PART.acceptance_criteria,
      shape: "list",
      main: "statement",
      members: [text("criterion_id", member.id), text("statement", member.goal), text("measured_by", member.measure)],
    },
    {
      name: "authority_level_requested",
      label: PART.authority_level_requested,
      shape: "value",
      members: [{ key: "value", label: member.level, type: "choice", options: ["L0", "L1", "L2"] }],
    },
  ];
}

const BY_LANGUAGE = perLanguage(fieldsOf);

/** The names of the parts and their members differ between languages; the shapes do not. */
export const useFields = () => BY_LANGUAGE[useLanguage().language];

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
export function editsFor(specification: Specification, name: PartName, value: unknown): Record<string, unknown> {
  const earlier = BY_LANGUAGE[SOURCE_LANGUAGE].filter((field) => specification.field_provenance[field.name] === "MANUAL_EDIT").map(
    (field) => [field.name, specification[field.name]] as const,
  );
  return { ...Object.fromEntries(earlier), [name]: value };
}
