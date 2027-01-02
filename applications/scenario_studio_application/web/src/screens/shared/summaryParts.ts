// The parts of a scenario summary: which there are, and their names in the chosen language.
import { summaryTexts } from "../../language/catalog/summary";
import { useLanguage } from "../../language/context";
import type { Language } from "../../language/language";

export type PartName = keyof typeof summaryTexts.en.part;

export const PART_NAMES = Object.keys(summaryTexts.en.part) as PartName[];

function partsOf(language: Language) {
  const texts = summaryTexts[language];
  const parts: Readonly<Record<string, string>> = texts.part;
  return {
    PART: texts.part as Readonly<Record<PartName, string>>,
    TARGET: texts.target,
    /** The name of one entry of how success is measured. */
    SUCCESS_CHECK: texts.successCheck,
    /** One entry of a part, by the prefix the service puts before its ID. */
    ENTRY: texts.entry as Readonly<Record<string, string>>,
    /** A part without words is shown as it is stored. */
    partName: (name: string) => (Object.hasOwn(parts, name) ? parts[name] : undefined) ?? name,
  };
}

const BY_LANGUAGE = { en: partsOf("en"), pl: partsOf("pl") };

export const partsIn = (language: Language) => BY_LANGUAGE[language];

/** The names of the summary parts in the chosen language. */
export const useParts = () => BY_LANGUAGE[useLanguage().language];

// English, the source language, for the screens that are not translated yet.
export const { PART, TARGET, SUCCESS_CHECK, ENTRY, partName } = BY_LANGUAGE.en;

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
