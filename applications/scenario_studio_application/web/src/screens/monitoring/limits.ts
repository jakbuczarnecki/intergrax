// What a person typed into the form of limits, and the request it stands for. The service judges the values.
import type { Schemas } from "../shared/api";

export interface Row {
  name: string;
  kind: "TECHNICAL" | "BUSINESS";
  bound: "AT_MOST" | "AT_LEAST";
  limit: string;
  unit: string;
  age: string;
}

export interface Fields {
  rows: Row[];
  detect: string;
  size: string;
  seed: string;
  pass: string;
  authors: string;
}

const row = (kind: Row["kind"]): Row => ({ name: "", kind, bound: "AT_MOST", limit: "", unit: "", age: "" });

export const EMPTY: Fields = {
  rows: [row("TECHNICAL"), row("BUSINESS")],
  detect: "",
  size: "",
  seed: "",
  pass: "",
  authors: "",
};

export const added = (fields: Fields): Fields => ({ ...fields, rows: [...fields.rows, row("TECHNICAL")] });

export type Plan = Pick<
  Schemas["DeclareIndicatorPlanCommand"],
  "indicators" | "detect_within_seconds" | "sampling" | "authoring_models"
>;

export type Problem = "missing" | "bothKinds" | "whole" | "percent" | "authorsShape";

const WHOLE = /^-?[0-9]{1,15}$/;
const COUNT = /^[1-9][0-9]{0,14}$/;
const PERCENT = /^(100(\.0{1,2})?|[0-9]{1,2}(\.[0-9]{1,2})?)$/;

/** The request of the form, or what the person has to put right first. */
export function planOf(fields: Fields): Plan | Problem {
  const texts = [fields.detect, fields.size, fields.seed, fields.pass];
  for (const item of fields.rows) {
    texts.push(item.name, item.limit, item.unit, item.age);
  }
  if (texts.some((text) => !text.trim())) {
    return "missing";
  }
  if (new Set(fields.rows.map((item) => item.kind)).size < 2) {
    return "bothKinds";
  }
  const counts = [fields.detect, fields.size, ...fields.rows.map((item) => item.age)];
  if (!counts.every((text) => COUNT.test(text.trim())) || !fields.rows.every((item) => WHOLE.test(item.limit.trim()))) {
    return "whole";
  }
  if (!PERCENT.test(fields.pass.trim())) {
    return "percent";
  }
  const lines = fields.authors.split("\n").map((line) => line.trim().split(/\s+/)).filter(([first]) => first);
  if (lines.some((parts) => parts.length !== 2)) {
    return "authorsShape";
  }
  const [first, ...rest] = fields.rows.map((item) => ({
    indicator_id: item.name.trim(),
    kind: item.kind,
    bound: item.bound,
    limit: Number(item.limit),
    unit: item.unit.trim(),
    max_age_seconds: Number(item.age),
  }));
  if (!first) {
    return "missing";
  }
  return {
    indicators: [first, ...rest],
    detect_within_seconds: Number(fields.detect),
    sampling: {
      size: Number(fields.size),
      seed: fields.seed.trim(),
      min_pass: Math.round(Number(fields.pass) * 100),
    },
    authoring_models: lines.map(([model_id = "", instruction_digest = ""]) => ({ model_id, instruction_digest })),
  };
}
