// SCR-03 Interview: one question at a time, as the service chose it.
import { useCallback, useState, type FormEvent } from "react";
import { Link } from "react-router";
import type { OperationResult } from "../../api/client";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { stepPath } from "../../shell/steps";
import { useDraft, useDraftChange } from "../shared/drafts";
import { ActionFeedback, NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useAction, useLatest } from "../shared/hooks";
import { orReload, readVersion } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import type { Discovery } from "../shared/types";
import { who } from "../shared/words";

interface Turn {
  discovery: Discovery;
  next_question_id: string | null;
  next_question_text: string | null;
}

interface Stored {
  view: OperationResult<"read_interview">["record"];
  record: Discovery | null;
}

type Fact = Stored["view"]["open_assumptions"][number];

const ANSWER_KIND: Record<string, string> = {
  ANSWERED: "answered",
  SKIPPED: "skipped",
  INFERRED_CONFIRMED: "inferred statement confirmed",
  INFERRED_UNCONFIRMED: "inferred statement not confirmed",
};

function Transcript({ record }: { record: Discovery }) {
  return (
    <details>
      <summary>Show transcript ({record.turns.length})</summary>
      <ol>
        {record.turns.map((turn) => (
          <li key={turn.turn_index}>
            <p>{turn.question_text}</p>
            <p className="user-text">{turn.answer_text_untrusted ?? "No answer"}</p>
            <p className="muted">
              {ANSWER_KIND[turn.answer_kind] ?? turn.answer_kind}
              {turn.answered_by ? ` by ${who(turn.answered_by)}` : ""}
            </p>
          </li>
        ))}
      </ol>
    </details>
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
function Assumption({ fact, written, write, busy, settle }: AssumptionProps) {
  const text = written ?? fact.statement;
  const changed = differs(text, fact.statement);
  const wait = busy ? "Wait for the running action." : undefined;
  return (
    <li>
      <p className="user-text">{fact.statement}</p>
      <Button disabledReason={wait} onClick={() => settle("confirm_assumption", fact, null)}>
        This is right <span className="visually-hidden">({fact.statement})</span>
      </Button>
      <Field label="Or write what is right">
        {(control) => <textarea {...control} rows={2} value={text} onChange={(event) => write(event.target.value)} />}
      </Field>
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
type Written = Record<string, { asked: string; text: string }>;

interface Question {
  id: string;
  text: string;
}

/** An id alone is not enough: the same id is asked again with other words once its goal changed. */
const keyOf = (question: Question) => `${question.id}\n${question.text}`;
const asShown = (fact: Fact): Question => ({ id: fact.fact_id, text: fact.statement });

/** Whether the person wrote something else than what the assumption says. */
const differs = (text: string, statement: string) => text.trim() !== "" && text.trim() !== statement;

interface LeftOverProps {
  about: "question" | "assumption";
  asked: string;
  text: string;
  discard: () => void;
}

/** Text whose question or assumption closed or was reworded meanwhile, or was passed over. */
function LeftOver({ about, asked, text, discard }: LeftOverProps) {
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

/** Blank text is nothing the person could lose. */
const anyAnswer = (written: Written) => Object.values(written).some(({ text }) => text.trim() !== "");
const anyCorrection = (written: Written) => Object.values(written).some(({ asked, text }) => differs(text, asked));

/** The unsaved text of one list; each change applies to the texts as they are at that moment. */
function useWritten(key: string, counts: (written: Written) => boolean) {
  const [texts] = useDraft<Written>(key, {});
  const change = useDraftChange<Written>(key, counts);
  const write = (question: Question, text: string) =>
    change((current) => ({ ...current, [keyOf(question)]: { asked: question.text, text } }));
  /** Drops one text; with `only`, not when the person wrote on meanwhile. */
  const discard = (at: string, only?: string) =>
    change((current = {}) => {
      const rest = Object.fromEntries(
        Object.entries(current).filter(([item, left]) => item !== at || (only !== undefined && left.text !== only)),
      );
      return Object.keys(rest).length > 0 ? rest : undefined;
    });
  return { texts, write, discard };
}

export function Interview() {
  const scenario = useScenario();
  const { door, scenarioId, data, reload } = scenario;
  const artifacts = data?.artifacts;
  const load = useCallback(
    // Read again whenever the scenario was read again, so the open question is the stored one.
    async (): Promise<Stored> => {
      const { record: view } = await door.client.call(
        "read_interview",
        { workspace_id: door.workspace, scenario_id: scenarioId },
        { workspace: door.workspace },
      );
      const at = artifacts && view.discovery_ref;
      return { view, record: at ? await readVersion<Discovery>(door, scenarioId, at.artifact_id, at.version) : null };
    },
    [door, scenarioId, artifacts],
  );
  const interview = useLatest(artifacts ? load : undefined);
  // The answer of the last turn stands until the stored interview is read again.
  const [turn, setTurn] = useState<Turn | null>(null);
  const { texts: answers, write, discard } = useWritten(`answer:${scenarioId}`, anyAnswer);
  const corrections = useWritten(`assumption:${scenarioId}`, anyCorrection);
  const action = useAction();

  function send(question: Question | null, answer: string | null) {
    const typed = question !== null && Boolean(answers[keyOf(question)]?.text.trim());
    action.run(() =>
      orReload(reload, async () => {
        const { record } = await door.client.call(
          "discovery_turn",
          {
            workspace_id: door.workspace,
            scenario_id: scenarioId,
            action: question ? "ANSWER" : "START",
            question_id: question?.id ?? null,
            question_text: question?.text ?? null,
            answer,
          },
          { workspace: door.workspace },
        );
        setTurn(record);
        if (question && answer !== null) {
          discard(keyOf(question), answer);
        }
        reload();
        if (!question) {
          return "The interview started.";
        }
        if (answer !== null) {
          return "The answer was stored.";
        }
        return typed ? "The question was skipped. What you wrote was not stored; it is kept here." : "The question was skipped.";
      }),
    );
  }

  /** Answers the question on the screen, which after a new sign-in comes from the stored interview. */
  function store(event: FormEvent, question: Question, answer: string) {
    event.preventDefault();
    if (answer.trim()) {
      send(question, answer);
    }
  }

  function settle(operation: "confirm_assumption" | "edit_discovery", fact: Fact, text: string | null) {
    const key = keyOf(asShown(fact));
    const passedOver = text === null && differs(corrections.texts[key]?.text ?? "", fact.statement);
    action.run(() =>
      orReload(reload, async () => {
        const at = { workspace_id: door.workspace, scenario_id: scenarioId };
        if (operation === "confirm_assumption") {
          await door.client.call(operation, { ...at, fact_id: fact.fact_id }, { workspace: door.workspace });
        } else {
          await door.client.call(
            operation,
            { ...at, open_questions: null, remove_facts: [], set_facts: { [fact.fact_id]: (text ?? "").trim() } },
            { workspace: door.workspace },
          );
        }
        setTurn(null);
        if (text !== null) {
          corrections.discard(key, text);
        }
        reload();
        if (text !== null) {
          return "The assumption was corrected.";
        }
        return passedOver
          ? "The assumption was confirmed. What you wrote was not stored; it is kept here."
          : "The assumption was confirmed.";
      }),
    );
  }

  function view({ record, view: stored }: Stored) {
    const newest = turn && (!record || turn.discovery.version > record.version) ? turn : null;
    const latest = newest?.discovery ?? record;
    const asked = newest ?? stored;
    const open: Question | null = asked.next_question_id
      ? { id: asked.next_question_id, text: asked.next_question_text ?? "" }
      : null;
    const answer = (open && answers[keyOf(open)]?.text) ?? "";
    const finished = latest !== null && !open;
    const assumed = new Set(stored.open_assumptions.map((fact) => keyOf(asShown(fact))));
    return (
      <>
        {latest ? (
          <p>
            Completeness reported by the service: {latest.completeness_bp / 100}%.{" "}
            <progress max={10000} value={latest.completeness_bp} aria-label="Completeness" />
          </p>
        ) : null}
        {!latest ? (
          <>
            <p>The interview asks only what the description does not say. It has not started.</p>
            <Button onClick={() => send(null, null)}>Start the interview</Button>
          </>
        ) : null}
        {Object.entries(answers).map(([key, left]) =>
          !(open && key === keyOf(open)) && left.text.trim() ? (
            <LeftOver key={key} about="question" asked={left.asked} text={left.text} discard={() => discard(key)} />
          ) : null,
        )}
        {Object.entries(corrections.texts).map(([key, left]) =>
          !assumed.has(key) && differs(left.text, left.asked) ? (
            <LeftOver
              key={key}
              about="assumption"
              asked={left.asked}
              text={left.text}
              discard={() => corrections.discard(key)}
            />
          ) : null,
        )}
        {open ? (
          <form
            onSubmit={(event) => store(event, open, answer)}
            noValidate
            className="question-card"
          >
            <h2>{open.text}</h2>
            <Field label="Your answer" hint="One entry per line where the question asks for it.">
              {(control) => (
                <textarea
                  {...control}
                  rows={5}
                  value={answer}
                  onChange={(event) =>
                    event.target.value ? write(open, event.target.value) : discard(keyOf(open))
                  }
                />
              )}
            </Field>
            {answer ? <p className="muted">Not stored yet.</p> : null}
            <Button type="submit" disabledReason={answer.trim() ? undefined : "Write an answer, or skip the question."}>
              Store answer
            </Button>
            <Button onClick={() => send(open, null)}>Skip this question</Button>
          </form>
        ) : null}
        {finished ? (
          <p>
            No question is open. <Link to={stepPath(scenarioId, "understand")}>Check what was understood</Link>
          </p>
        ) : null}
        <ActionFeedback banner action={action} />
        {latest ? (
          <>
            {stored.open_assumptions.length > 0 ? (
              <section aria-label="Assumptions" className="statement-group">
                <h2>Assumed by the system, not confirmed</h2>
                <ul>
                  {stored.open_assumptions.map((fact) => (
                    <Assumption
                      key={keyOf(asShown(fact))}
                      fact={fact}
                      written={corrections.texts[keyOf(asShown(fact))]?.text}
                      write={(text) =>
                        text === undefined || text === fact.statement
                          ? corrections.discard(keyOf(asShown(fact)))
                          : corrections.write(asShown(fact), text)
                      }
                      busy={action.busy}
                      settle={settle}
                    />
                  ))}
                </ul>
              </section>
            ) : null}
            <Transcript record={latest} />
            <details>
              <summary>Technical details</summary>
              <VersionLine name="Interview record" record={latest} />
              {open ? <p>Question ID {open.id}</p> : null}
            </details>
          </>
        ) : null}
      </>
    );
  }

  return (
    <section className="panel">
      <h1>Interview</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label="the scenario">
          {({ summary }) =>
            summary ? (
              <Load retry={false} state={interview} label="the interview">
                {(read) => view(read)}
              </Load>
            ) : (
              <p>
                <Link to={stepPath(scenarioId, "describe")}>Describe the scenario first.</Link>
              </p>
            )
          }
        </Load>
      )}
    </section>
  );
}
