// One model of the design, drawn as a canvas and as a list, so both always hold the same content.
// The design record has no connections, so none is invented: entries are grouped by what they are.
import { designScreenTexts } from "../../language/catalog/screens/design";
import type { Language } from "../../language/language";
import { designWordsIn } from "../shared/designWords";
import { partsIn } from "../shared/summaryParts";
import type { Blueprint, Resolution, Specification } from "../shared/types";
import { wordsIn } from "../shared/words";

export interface Node {
  id: string;
  text: string;
  note?: string;
  /** A sentence of the service that belongs to the note. */
  service?: string;
}

export interface Group {
  key: string;
  title: string;
  lane: "in" | "work" | "out" | "person";
  nodes: Node[];
  empty: string;
}

export function buildModel(
  blueprint: Blueprint,
  specification: Specification,
  report: Resolution | null,
  language: Language,
): Group[] {
  const t = designScreenTexts[language];
  const { REUSE, statementsOf } = designWordsIn(language);
  const { PART } = partsIn(language);
  const { words } = wordsIn(language);
  const statements = statementsOf(specification);
  const meaning = (requirement: string) => statements.get(requirement) ?? requirement;
  const bound = new Set(blueprint.capability_bindings.map((item) => item.requirement_id));
  const part = (requirement: string, note: string) =>
    bound.has(requirement) ? note : t.withNoPart(note);
  const open = report?.resolutions.filter((row) => !bound.has(row.requirement_id)) ?? [];

  return [
    {
      key: "inputs",
      title: PART.inputs,
      lane: "in",
      empty: t.empty.inputs,
      nodes: specification.inputs.map((item) => ({ id: item.input_id, text: item.description })),
    },
    {
      key: "systems",
      title: PART.integrations_required,
      lane: "in",
      empty: t.empty.systems,
      nodes: specification.integrations_required.map((item) => ({ id: item.integration_id, text: item.purpose })),
    },
    {
      key: "rules",
      title: t.group.rules,
      lane: "work",
      empty: t.empty.rules,
      nodes: specification.business_rules
        .filter((item) => item.deterministic)
        .map((item) => ({ id: item.rule_id, text: item.statement, note: part(item.rule_id, t.noPersonAsked) })),
    },
    {
      key: "judged",
      title: t.group.judged,
      lane: "work",
      empty: t.empty.judged,
      nodes: specification.business_rules
        .filter((item) => !item.deterministic)
        .map((item) => ({ id: item.rule_id, text: item.statement, note: part(item.rule_id, t.notFixed) })),
    },
    {
      key: "automatic",
      title: t.group.automatic,
      lane: "work",
      empty: t.empty.automatic,
      nodes: specification.decision_points
        .filter((item) => !item.requires_human_approval)
        .map((item) => ({ id: item.decision_id, text: item.description, note: part(item.decision_id, t.noPersonAsked) })),
    },
    {
      key: "agents",
      title: t.group.agents,
      lane: "work",
      empty: t.empty.agents,
      nodes: blueprint.agents.map((item) => ({ id: item.agent_id, text: item.role, note: words(item.lifecycle_state).toLowerCase() })),
    },
    {
      key: "capabilities",
      title: t.group.capabilities,
      lane: "work",
      empty: t.empty.capabilities,
      nodes: blueprint.capability_bindings.map((item) => ({
        id: item.binding_id,
        text: meaning(item.requirement_id),
        note: `${item.capability_id}, ${REUSE[item.resolution] ?? item.resolution}`,
      })),
    },
    {
      key: "open",
      title: t.group.open,
      lane: "work",
      empty: report ? t.empty.open : t.empty.noReport,
      nodes: open.map((row) => ({
        id: row.requirement_id,
        text: meaning(row.requirement_id),
        note: REUSE[row.resolution] ?? row.resolution,
        service: row.rationale,
      })),
    },
    {
      key: "outputs",
      title: PART.outputs,
      lane: "out",
      empty: t.empty.outputs,
      nodes: specification.outputs.map((item) => ({ id: item.output_id, text: item.description })),
    },
    {
      key: "person",
      title: t.group.person,
      lane: "person",
      empty: t.empty.person,
      nodes: specification.decision_points
        .filter((item) => item.requires_human_approval)
        .map((item) => ({ id: item.decision_id, text: item.description, note: part(item.decision_id, t.exceptionPath) })),
    },
  ];
}
