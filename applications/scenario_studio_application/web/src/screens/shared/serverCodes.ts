// The one place for the words of what the server writes as a plain string: reason codes and its own sentences.
// A code that has no words here is never shown as text; `ServerCode` keeps it in the technical detail.
// A sentence of the service is rewritten in the source language only: in another language it stays as sent.
import { codeTexts } from "../../language/catalog/codes";
import { IN_CAPITALS, NAMES, OPEN_QUESTION, PHRASES } from "../../language/catalog/codes/phrases";
import { useLanguage } from "../../language/context";
import type { Language } from "../../language/language";
import type { Schemas } from "./api";
import { wordsIn } from "./words";

type Table = Readonly<Record<string, string>>;

const own = (table: Table, key: string) => (Object.hasOwn(table, key) ? table[key] : undefined);

/** The lines a record of limitations gets from the service; every other line a person may have typed. */
const SERVICE_LIMITATION = [
  /^Checks nobody stated a result for: [A-Z0-9_, -]+\.$/,
  /^DETERMINISTIC_SCAFFOLD: /,
  /^Run \S+ did not pass completely: outcome [A-Z_]+, \d+ of \d+ tests not passed\.$/,
  /^sfx\.limitation\.[a-z_]+$/,
  /^gap\[[a-z_]+\]: /,
];

/** For a field that holds either a code or what a person wrote: one token without a space is a code. */
export const looksLikeCode = (value: string) => !/\s/.test(value);

/** An open question: without the mark of the service in front, and otherwise exactly as it was written. */
export const openQuestionText = (question: string) => question.replace(/^\[gap:[^\]]+\] /, "");

const rename = (text: string) => NAMES.reduce((said, [found, replacement]) => said.replace(found, replacement), text);

function codesOf(language: Language) {
  const texts = codeTexts[language];
  const words = wordsIn(language);
  const source = language === "en";
  const parts: Table = texts.part;

  const prefixed: ReadonlyArray<[string, Table, (name: string) => string]> = [
    ["metric_missing:", texts.metric, texts.metricMissing],
    ["threshold_missed:", texts.metric, texts.thresholdMissed],
    ["state_unreadable:", texts.unreadable, texts.stateUnreadable],
    ["grant_refused:", texts.grantRefusal, texts.grantRefused],
  ];

  function one(code: string): string | undefined {
    const known = own(texts.code, code);
    if (known !== undefined) {
      return known;
    }
    for (const [prefix, names, sentence] of prefixed) {
      if (code.startsWith(prefix)) {
        const name = own(names, code.slice(prefix.length));
        return name === undefined ? undefined : sentence(name);
      }
    }
    return words.wordsIfAny(code);
  }

  /** The words of a code, or of several codes joined by a comma; nothing when one of them has no words. */
  function codeWords(value: string): string | undefined {
    // `String`: an answer without the field is an unknown code, not a crash of the screen.
    const said = String(value).split(",").map(one);
    return said.every((part) => part !== undefined) ? said.join("; ") : undefined;
  }

  /** The words of a code are a label of their own, so they stand in quotes inside the sentence. */
  const capitalsInWords = (text: string) =>
    text.replace(IN_CAPITALS, (code) => {
      const said = words.wordsIfAny(code);
      return said ? `"${said}"` : code;
    });

  /** A sentence the service wrote, with the codes inside it said in words. Never for what a person wrote. */
  function serverText(sentence: string): string {
    const named = codeWords(sentence);
    if (named !== undefined || !source) {
      return named ?? sentence;
    }
    return capitalsInWords(
      PHRASES.reduce(
        (text, [found, replacement]) => text.replace(found, replacement),
        sentence.replace(/\bsfx\.limitation\.[a-z_]+/g, (code) => own(texts.code, code) ?? code),
      ),
    );
  }

  /** Where only a string fits: the words, what a person wrote as it is, or that there are no words. */
  const codeText = (value: string) => codeWords(value) ?? (looksLikeCode(value) ? texts.unknownCode : value);

  /** The name of a part of a dossier. */
  const partWords = (part: string) => own(parts, part) ?? texts.unnamedPart;

  return {
    codeWords,
    codeText,
    serverText,
    partWords,
    UNKNOWN_CODE: texts.unknownCode,

    /** How far a mission is: its own phase, then that of the candidate it shows. */
    missionPhase(mission: Schemas["MissionSummary"]): string {
      const whose = mission.champion_candidate_id ? texts.champion : texts.lastCandidate;
      const work = mission.candidate_phase
        ? `${whose}: ${codeText(mission.candidate_phase).toLowerCase()}`
        : texts.noCandidate;
      return `${codeText(mission.phase)}, ${work}`;
    },

    /** Every code with words here. */
    serverCodes: (): string[] => Object.keys(texts.code),

    /** One known limitation: in words when the service wrote it, otherwise exactly as a person typed it. */
    limitationText: (line: string) =>
      SERVICE_LIMITATION.some((written) => written.test(line)) ? serverText(line) : line,

    /** An issue of a step. A question may be a person's own, so it is never said in other words. */
    issueText: (message: string) =>
      message.startsWith(OPEN_QUESTION)
        ? texts.openQuestion + openQuestionText(message.slice(OPEN_QUESTION.length))
        : serverText(message),

    /** The headline of a refusal: without the code in front and, in English, with the names of the service in words. */
    errorText(message: string): string {
      const text = message.replace(/^sfx(?:\.[a-z_]+)+: /, "");
      if (!source) {
        return serverText(text);
      }
      const said = serverText(text.replace(/\bsfx\.([a-z_]+)\.v\d+\b/g, "$1")).replace(
        /\b[a-z]+(?:_[a-z0-9]+)+\b/g,
        (name) => own(parts, name)?.toLowerCase() ?? name.replaceAll("_", " "),
      );
      return rename(said);
    },

    /** Why a part of a dossier is missing; the service may end the sentence with the name of another part. */
    missingReason(reason: string): string {
      if (!source) {
        return serverText(reason);
      }
      const named = /^(.*the part that names it is missing: )([a-z_]+)$/.exec(reason);
      const said = named ? `${named[1]}${partWords(named[2] ?? "").toLowerCase()}` : serverText(reason);
      return rename(said);
    },
  };
}

const BY_LANGUAGE = { en: codesOf("en"), pl: codesOf("pl") };

export const codesIn = (language: Language) => BY_LANGUAGE[language];

/** The words of server codes in the chosen language. */
export const useCodes = () => BY_LANGUAGE[useLanguage().language];

// English, the source language, for the screens that are not translated yet.
export const {
  codeWords,
  codeText,
  serverText,
  partWords,
  UNKNOWN_CODE,
  missionPhase,
  serverCodes,
  limitationText,
  issueText,
  errorText,
  missingReason,
} = BY_LANGUAGE.en;
