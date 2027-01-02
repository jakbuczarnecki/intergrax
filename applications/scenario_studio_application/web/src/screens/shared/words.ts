import { wordTexts } from "../../language/catalog/words";
import { useLanguage } from "../../language/context";
import { formatMoment } from "../../language/format";
import type { Language } from "../../language/language";
import type { Schemas } from "./api";
import type { Principal, ScenarioSummary } from "./types";

// Business words for server codes, in the chosen language. The code stays visible in a technical detail; no status is
// derived here. A code has one wording; the words themselves are in `language/catalog/words`.
export type CheckId = Schemas["QualificationCheck"]["check_id"];

/** Every check of a sandbox qualification, in the order a person goes through them. */
export const CHECK_IDS = Object.keys(wordTexts.en.check) as CheckId[];

type Table = Readonly<Record<string, string>>;

const own = (table: Table, key: string) => (Object.hasOwn(table, key) ? table[key] : undefined);

/** `failed_checks` to "Failed checks". */
export function label(field: string): string {
  const text = field.replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function wordsOf(language: Language) {
  const texts = wordTexts[language];
  // The types hold both catalogs to the codes of the contract.
  const state: Record<ScenarioSummary["state"], string> = texts.state;
  const check: Record<CheckId, string> = texts.check;
  const actor: Record<Principal["actor_kind"], string> = texts.actor;
  const modeMeans: Readonly<Record<keyof typeof texts.mode, string>> = texts.modeMeans;
  const integrationKind: Record<Schemas["IntegrationSetup"]["kind"], string> = texts.integrationKind;
  const agentStage: Record<Schemas["BlueprintAgent"]["lifecycle_state"], string> = texts.agentStage;

  const all: Table = {
    ...state,
    ...texts.reuse,
    ...texts.effect,
    ...texts.sourceKind,
    ...texts.direction,
    ...texts.answerKind,
    ...agentStage,
    ...texts.mode,
    ...integrationKind,
    ...texts.provenance,
    ...texts.level,
    ...check,
    ...texts.other,
    HUMAN: label(actor.HUMAN),
    SYSTEM: label(actor.SYSTEM),
    AGENT: label(actor.AGENT),
  };
  const choice: Table = { ...texts.direction, ...texts.someActor };
  const words = (code: string) => own(all, code) ?? code;

  return {
    words,
    label,
    /** Every code of the contract that has words here: none of them belongs in the text a person reads. */
    contractCodes: () => Object.keys(all),
    /** The words of an enum code or of a recorded reason, even where they read like the code; nothing when it has none. */
    wordsIfAny: (code: string) => own(all, code) ?? own(texts.reason, code),
    /** What the service writes down as the reason of a step; a reason a person gave is shown as it was written. */
    reasonWords: (reason: string) => own(texts.reason, reason) ?? reason,
    answerKindWords: (kind: string) => own(texts.answerKind, kind) ?? kind,
    stateWords: (value: ScenarioSummary["state"]) => state[value] ?? value,
    provenanceWords: (source: string) => own(texts.provenance, source) ?? source,
    checkStatusWords: (status: Schemas["QualificationCheck"]["status"]) =>
      status === "BLOCKED" ? texts.couldNotBeChecked : words(status),
    kindWords: (kind: string) => own(texts.kind, kind) ?? kind,
    /** The direction of a connected system or the kind of an actor, in the words of a statement. */
    choiceWords: (value: string) => own(choice, value) ?? value,
    levelWords: (level: string) => own(texts.level, level) ?? level,
    who: (principal: Principal) => `${principal.principal_id} (${actor[principal.actor_kind]})`,
    /** The version of the design a run executed. */
    designVersion: (version: number | null) =>
      version === null ? texts.designVersionMissing : texts.designVersion(version),
    /** A server timestamp in UTC, without the reader's locale changing it. */
    when: (timestamp: string) => formatMoment(language, timestamp),
    MODE_MEANS: modeMeans,
    INTEGRATION_KIND: integrationKind,
    SOURCE_KIND: texts.sourceKind as Table,
  };
}

const BY_LANGUAGE = { en: wordsOf("en"), pl: wordsOf("pl") };

export const wordsIn = (language: Language) => BY_LANGUAGE[language];

/** The words of the chosen language. */
export const useWords = () => BY_LANGUAGE[useLanguage().language];

// English, the source language, for the screens that are not translated yet.
export const {
  words,
  contractCodes,
  wordsIfAny,
  reasonWords,
  answerKindWords,
  stateWords,
  provenanceWords,
  checkStatusWords,
  kindWords,
  choiceWords,
  levelWords,
  who,
  designVersion,
  when,
  MODE_MEANS,
  INTEGRATION_KIND,
  SOURCE_KIND,
} = BY_LANGUAGE.en;
