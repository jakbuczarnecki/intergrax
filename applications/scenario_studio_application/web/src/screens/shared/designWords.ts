// What a design is made of, in one set of words for the canvas, the form, the rule check and the approval.
import { wordTexts } from "../../language/catalog/words";
import { summaryTexts } from "../../language/catalog/summary";
import { useLanguage } from "../../language/context";
import { formatNumber } from "../../language/format";
import type { Language } from "../../language/language";
import type { Specification } from "./types";

function designOf(language: Language) {
  const reuse: Readonly<Record<string, string>> = wordTexts[language].reuse;
  const effect: Readonly<Record<string, string>> = wordTexts[language].effect;
  const texts = summaryTexts[language];
  return {
    /** How a platform part meets a need of the summary. */
    REUSE: reuse,
    /** What a tool may do, as a choice; the approval lists the strongest effect first. */
    EFFECT: (["NONE", "READ", "WRITE"] as const).map((code) => [code, wordTexts[language].effect[code]] as const),
    effectWords: (code: string) => (Object.hasOwn(effect, code) ? effect[code] : undefined) ?? code,
    /** The words of every need of the summary, by its code; what a person wrote stays as written. */
    statementsOf(specification: Specification): Map<string, string> {
      const { latency_p95_target_ms: latency, volume_per_day: volume } = specification.non_functional;
      return new Map<string, string>([
        ...specification.business_rules.map((item) => [item.rule_id, item.statement] as const),
        ...specification.decision_points.map((item) => [item.decision_id, item.description] as const),
        ...specification.integrations_required.map((item) => [item.integration_id, item.purpose] as const),
        ...specification.inputs.map((item) => [item.input_id, item.description] as const),
        ...specification.outputs.map((item) => [item.output_id, item.description] as const),
        ...specification.acceptance_criteria.map((item) => [item.criterion_id, item.statement] as const),
        ...(latency === null || latency === undefined
          ? []
          : [["nfr:latency", texts.answerWithin(formatNumber(language, latency))] as const]),
        ...(volume === null || volume === undefined
          ? []
          : [["nfr:volume", texts.handlePerDay(formatNumber(language, volume))] as const]),
      ]);
    },
  };
}

const BY_LANGUAGE = { en: designOf("en"), pl: designOf("pl") };

export const designWordsIn = (language: Language) => BY_LANGUAGE[language];

/** The words of a design in the chosen language. */
export const useDesignWords = () => BY_LANGUAGE[useLanguage().language];

// English, the source language, for the screens that are not translated yet.
export const { REUSE, EFFECT, effectWords, statementsOf } = BY_LANGUAGE.en;
