// The parts of a scenario summary: one name each, for every screen that shows, edits, previews or approves it.

export const PART = {
  title: "Title",
  objective: "Goal",
  actors: "Who takes part",
  inputs: "What comes in",
  outputs: "What comes out",
  business_rules: "Rules",
  decision_points: "Decisions",
  integrations_required: "Connected systems",
  non_functional: "Volume and speed",
  acceptance_criteria: "How success is measured",
  authority_level_requested: "Level of action requested",
} as const;

export type PartName = keyof typeof PART;

export const PART_NAMES = Object.keys(PART) as PartName[];

const PARTS: Readonly<Record<string, string>> = PART;

/** A part without words is shown as it is stored. */
export const partName = (name: string) => (Object.hasOwn(PARTS, name) ? PARTS[name] : undefined) ?? name;

/** One entry of a part, by the prefix the service puts before its ID. */
export const ENTRY: Readonly<Record<string, string>> = {
  actor: "Participant",
  input: "Input",
  output: "Output",
  integration: "Connected system",
  criterion: "Success check",
  rule: "Rule",
  decision: "Decision",
};

/** The member that identifies an entry, for the lists whose source the service records statement by statement. */
export const ENTRY_ID: Readonly<Record<string, string>> = {
  business_rules: "rule_id",
  decision_points: "decision_id",
  acceptance_criteria: "criterion_id",
  integrations_required: "integration_id",
  actors: "actor_id",
};

/** The recorded sources that no person stands behind. */
export const UNCONFIRMED: ReadonlySet<string> = new Set(["INFERRED", "DEFAULT"]);

export const CLASSIFICATIONS = ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"] as const;
