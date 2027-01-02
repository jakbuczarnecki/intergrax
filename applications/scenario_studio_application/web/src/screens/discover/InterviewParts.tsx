import { Disclosure } from "../../components/Disclosure";
import { TextArea } from "../../components/TextArea";
import type { OperationResult } from "../../api/client";
import { Button } from "../../components/Button";
import type { Discovery } from "../shared/types";
import { useWords } from "../shared/words";
import { describeScreenTexts } from "../../language/catalog/screens/describe";
import { useTexts } from "../../language/context";
import type { Language } from "../../language/language";

export interface Turn {
  discovery: Discovery;
  next_question_id: string | null;
  next_question_text: string | null;
}

export interface Stored {
  view: OperationResult<"read_interview">["record"];
  record: Discovery | null;
}

export type Fact = Stored["view"]["open_assumptions"][number];

/** Whether a model takes part in the interview on this host, and which one. */
export function ModelAssistance({ assistance }: { assistance: Stored["view"]["model_assistance"] }) {
  const version = assistance.configuration_version;
  const t = useTexts(describeScreenTexts).interview;
  return (
    <p>
      {assistance.configured ? t.model(assistance.model ?? "", assistance.provider ?? "") : t.noModel}
      {assistance.configured && version ? ` ${t.chosenIn(version)}` : ""}
    </p>
  );
}

/** What to tell after an answer was stored; the model of the turn may have given nothing usable. */
export function storedAnswer(record: Discovery, language: Language): string {
  const t = describeScreenTexts[language].interview;
  const use = record.turns.at(-1)?.model_use;
  return use && use.outcome !== "PROPOSED" ? t.storedWithout(use.model, t.modelOutcome[use.outcome]) : t.stored;
}

export function Transcript({ record }: { record: Discovery }) {
  const t = useTexts(describeScreenTexts).interview;
  const { answerKindWords, who } = useWords();
  return (
    <Disclosure summary={t.transcript(record.turns.length)}>
      <ol>
        {record.turns.map((turn) => (
          <li key={turn.turn_index}>
            <p>{turn.question_text}</p>
            <p className="user-text">{turn.answer_text_untrusted ?? t.noAnswer}</p>
            <p className="muted">
              {turn.answered_by
                ? t.answeredBy(answerKindWords(turn.answer_kind), who(turn.answered_by))
                : answerKindWords(turn.answer_kind)}
            </p>
            {turn.model_use ? (
              <p className="muted">
                {t.modelLine(turn.model_use.model, turn.model_use.provider, t.modelOutcome[turn.model_use.outcome])}
              </p>
            ) : null}
          </li>
        ))}
      </ol>
    </Disclosure>
  );
}

type Settle = (operation: "confirm_assumption" | "edit_discovery", fact: Fact, text: string | null) => void;

interface AssumptionProps {
  fact: Fact;
  /** What the person wrote instead; nothing when they wrote nothing. */
  written: string | undefined;
  write: (text: string | undefined) => void;
  busy: boolean;
  settle: Settle;
}

/** One assumption: right as it is, or put right in the person's own words. */
export function Assumption({ fact, written, write, busy, settle }: AssumptionProps) {
  const text = written ?? fact.statement;
  const changed = differs(text, fact.statement);
  const t = useTexts(describeScreenTexts).interview;
  const wait = busy ? t.wait : undefined;
  return (
    <li>
      <p className="user-text">{fact.statement}</p>
      <Button disabledReason={wait} onClick={() => settle("confirm_assumption", fact, null)}>
        {t.right} <span className="visually-hidden">({fact.statement})</span>
      </Button>
      <TextArea label={t.writeRight} rows={2} value={text} onChange={write} />
      <Button
        disabledReason={wait ?? (changed ? undefined : t.changeFirst)}
        onClick={() => settle("edit_discovery", fact, text)}
      >
        {t.saveCorrection}
      </Button>
      {changed ? <Button onClick={() => write(undefined)}>{t.undo}</Button> : null}
    </li>
  );
}

/** What a person wrote and has not stored, by the question or the assumption as it was shown. */
export type Written = Record<string, { asked: string; text: string }>;

export interface Question {
  id: string;
  text: string;
}

/** An id alone is not enough: the same id is asked again with other words once its goal changed. */
export const keyOf = (question: Question) => `${question.id}\n${question.text}`;

export const asShown = (fact: Fact): Question => ({ id: fact.fact_id, text: fact.statement });

/** Whether the person wrote something else than what the assumption says. */
export const differs = (text: string, statement: string) => text.trim() !== "" && text.trim() !== statement;

interface LeftOverProps {
  about: "question" | "assumption";
  asked: string;
  text: string;
  discard: () => void;
}

/** Text whose question or assumption closed or was reworded meanwhile, or was passed over. */
export function LeftOver({ about, asked, text, discard }: LeftOverProps) {
  const t = useTexts(describeScreenTexts).interview;
  return (
    <section
      aria-label={about === "question" ? t.lostAnswer : t.lostCorrection}
      className="statement-group"
    >
      <p>{about === "question" ? t.lostForQuestion : t.lostForAssumption}</p>
      <p>{asked}</p>
      <p className="user-text">{text}</p>
      <Button onClick={discard}>{t.discard}</Button>
    </section>
  );
}
