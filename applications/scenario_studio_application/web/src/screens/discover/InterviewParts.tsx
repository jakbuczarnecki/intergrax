import { Disclosure } from "../../components/Disclosure";
import { TextArea } from "../../components/TextArea";
import type { OperationResult } from "../../api/client";
import { Button } from "../../components/Button";
import type { Discovery } from "../shared/types";
import { who } from "../shared/words";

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

const ANSWER_KIND: Record<string, string> = {
  ANSWERED: "answered",
  SKIPPED: "skipped",
  INFERRED_CONFIRMED: "inferred statement confirmed",
  INFERRED_UNCONFIRMED: "inferred statement not confirmed",
};

type ModelUse = NonNullable<Discovery["turns"][number]["model_use"]>;

const MODEL_OUTCOME: Record<ModelUse["outcome"], string> = {
  PROPOSED: "was asked for assumptions",
  INVALID_REPLY: "gave a reply that could not be used",
  FAILED: "did not answer",
};

/** Whether a model takes part in the interview on this host, and which one. */
export function ModelAssistance({ assistance }: { assistance: Stored["view"]["model_assistance"] }) {
  return (
    <p>
      {assistance.configured
        ? `The language model ${assistance.model} (${assistance.provider}) reads your answers and proposes assumptions. Nothing it proposes counts until a person confirms it.`
        : "No language model is set up for this Studio. The interview asks its fixed questions and proposes no assumptions."}
    </p>
  );
}

/** What to tell after an answer was stored; the model of the turn may have given nothing usable. */
export function storedAnswer(record: Discovery): string {
  const use = record.turns.at(-1)?.model_use;
  return use && use.outcome !== "PROPOSED"
    ? `The answer was stored. The language model ${use.model} ${MODEL_OUTCOME[use.outcome]}, so it proposed no assumption.`
    : "The answer was stored.";
}

export function Transcript({ record }: { record: Discovery }) {
  return (
    <Disclosure summary={<>Show transcript ({record.turns.length})</>}>
      <ol>
        {record.turns.map((turn) => (
          <li key={turn.turn_index}>
            <p>{turn.question_text}</p>
            <p className="user-text">{turn.answer_text_untrusted ?? "No answer"}</p>
            <p className="muted">
              {ANSWER_KIND[turn.answer_kind] ?? turn.answer_kind}
              {turn.answered_by ? ` by ${who(turn.answered_by)}` : ""}
            </p>
            {turn.model_use ? (
              <p className="muted">
                Language model {turn.model_use.model} ({turn.model_use.provider}) {MODEL_OUTCOME[turn.model_use.outcome]}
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
  const wait = busy ? "Wait for the running action." : undefined;
  return (
    <li>
      <p className="user-text">{fact.statement}</p>
      <Button disabledReason={wait} onClick={() => settle("confirm_assumption", fact, null)}>
        This is right <span className="visually-hidden">({fact.statement})</span>
      </Button>
      <TextArea label="Or write what is right" rows={2} value={text} onChange={write} />
      <Button
        disabledReason={wait ?? (changed ? undefined : "Change the text first.")}
        onClick={() => settle("edit_discovery", fact, text)}
      >
        Save the correction
      </Button>
      {changed ? <Button onClick={() => write(undefined)}>Undo my change</Button> : null}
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
  return (
    <section
      aria-label={about === "question" ? "Answer that was not stored" : "Correction that was not stored"}
      className="statement-group"
    >
      <p>
        You wrote this for {about === "question" ? "a question" : "an assumption"} that is not open now, or not in these
        words. It was not stored.
      </p>
      <p>{asked}</p>
      <p className="user-text">{text}</p>
      <Button onClick={discard}>Discard this text</Button>
    </section>
  );
}
