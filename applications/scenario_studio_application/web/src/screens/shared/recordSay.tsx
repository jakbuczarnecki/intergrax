// How a text member of a stored record is said; the member decides whether it is a code or what a person wrote.
import type { ReactNode } from "react";
import type { Language } from "../../language/language";
import { perLanguage } from "../../language/perLanguage";
import { designWordsIn } from "./designWords";
import { Limitation } from "./Limitation";
import { codesIn, openQuestionText } from "./serverCodes";
import { ServiceSentence } from "./ServiceSentence";
import { wordsIn } from "./words";

const asWritten = (text: string) => text;

/** Members that hold what a person or a document says: shown as written, also when the text equals a code. */
const WRITTEN = [
  "answer_text_untrusted",
  "business_objective",
  "concern",
  "constraints",
  "description",
  "domain",
  "evaluation_goal",
  "expected_outcome",
  "measured_by",
  "model",
  "name",
  "objective",
  "problem_text_untrusted",
  "provider",
  "purpose",
  "question_text",
  "role",
  "scenario_slug",
  "settings",
  "statement",
  "tags",
  "text_untrusted",
  "title",
];

/** `code` is the code the record holds beside the text, if it holds one. */
type Say = (text: string, code?: string) => ReactNode;

/** How the text of a member is said, where that depends on the member; every other member holds a code or an ID. */
const limitation: Say = (line) => <Limitation line={line} />;
const sentence: Say = (text, code) => <ServiceSentence message={text} code={code} />;

function sayIn(language: Language): (member: string) => Say {
  const { codeText } = codesIn(language);
  const { effectWords } = designWordsIn(language);
  const { words } = wordsIn(language);
  /** A reason is typed by a person or is a code of the service, which has a separator in it and no space. */
  const reasonText = (reason: string) => (/^[a-z]+[_.:]\S+$/.test(reason) ? codeText(reason) : reason);
  const said = new Map<string, Say>([
    ...WRITTEN.map((name) => [name, asWritten] as const),
    ["side_effect", effectWords],
    ["limitations", limitation],
    ["known_limitations", limitation],
    ["open_questions", openQuestionText],
    ["reason", reasonText],
    ["rationale", sentence],
    ["message", sentence],
  ]);
  return (member) => said.get(member) ?? words;
}

/** How the text of a member is said, by language. */
export const SAY = perLanguage(sayIn);
