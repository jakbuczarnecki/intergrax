// SCR-03 Interview: one question at a time, as the service chose it.
import { useCallback, type FormEvent } from "react";
import { Link } from "react-router";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { stepPath } from "../../shell/steps";
import { useDraft } from "../common-c/drafts";
import { ActionResult, NeedsWorkspace, Ready, useAction, VersionLine } from "../common-c/parts";
import { readLatest } from "../common-c/reads";
import { useScenario } from "../common-c/scenario";
import type { Discovery } from "../common-c/types";
import { useLoad } from "../common-c/useLoad";
import { provenanceWords, who } from "../common-c/words";

interface Turn {
  discovery: Discovery;
  next_question_id: string | null;
  next_question_text: string | null;
}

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

export function Interview() {
  const scenario = useScenario();
  const { door, scenarioId, data, reload } = scenario;
  const artifacts = data?.artifacts;
  const load = useCallback(
    () => readLatest<Discovery>(door, scenarioId, artifacts ?? [], "discovery"),
    [door, scenarioId, artifacts],
  );
  const stored = useLoad(artifacts ? load : undefined);
  // The open question comes only with a turn, so the last turn is remembered for this session.
  const [turn, setTurn] = useDraft<Turn | null>(`turn:${scenarioId}`, null, { unsaved: false });
  const [answer, setAnswer, clearAnswer, unsaved] = useDraft(`answer:${scenarioId}`, "");
  const action = useAction();

  function send(body: { action: "START" | "ANSWER"; question_id: string | null; answer: string | null }) {
    action.run(async () => {
      const { record } = await door.client.call(
        "discovery_turn",
        { workspace_id: door.workspace, scenario_id: scenarioId, ...body },
        { workspace: door.workspace },
      );
      setTurn(record);
      clearAnswer();
      reload();
      if (body.action === "START") {
        return "The interview started.";
      }
      return body.answer === null ? "The question was skipped." : "The answer was stored.";
    });
  }

  function store(event: FormEvent) {
    event.preventDefault();
    if (turn?.next_question_id && answer.trim()) {
      send({ action: "ANSWER", question_id: turn.next_question_id, answer });
    }
  }

  function view(record: Discovery | null, state: string) {
    const newest = turn && (!record || turn.discovery.version >= record.version) ? turn : null;
    const latest = newest?.discovery ?? record;
    const open = newest?.next_question_id ? newest : null;
    const finished = state !== "DRAFT" || (newest !== null && newest.next_question_id === null);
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
            <Button onClick={() => send({ action: "START", question_id: null, answer: null })}>
              Start the interview
            </Button>
          </>
        ) : null}
        {open ? (
          <form onSubmit={store} noValidate className="question-card">
            <h2>{open.next_question_text}</h2>
            <Field label="Your answer" hint="One entry per line where the question asks for it.">
              {(control) => (
                <textarea {...control} rows={5} value={answer} onChange={(event) => setAnswer(event.target.value)} />
              )}
            </Field>
            {unsaved ? <p className="muted">Not stored yet.</p> : null}
            <Button type="submit" disabledReason={answer.trim() ? undefined : "Write an answer, or skip the question."}>
              Store answer
            </Button>
            <Button onClick={() => send({ action: "ANSWER", question_id: open.next_question_id, answer: null })}>
              Skip this question
            </Button>
          </form>
        ) : null}
        {latest && !open && !finished ? (
          <p>
            The interview is under way, but the service has no operation that reads the open question again. Continue in
            the command line or the IDE.
          </p>
        ) : null}
        {latest && finished ? (
          <p>
            No question is open. <Link to={stepPath(scenarioId, "understand")}>Check what was understood</Link>
          </p>
        ) : null}
        <ActionResult action={action} />
        {latest ? (
          <>
            {latest.inferred_facts.some((fact) => fact.source === "INFERRED") ? (
              <>
                <h2>Inferred, not confirmed</h2>
                <ul>
                  {latest.inferred_facts
                    .filter((fact) => fact.source === "INFERRED")
                    .map((fact) => (
                      <li key={fact.fact_id}>
                        {provenanceWords(fact.source)}: {fact.statement}
                      </li>
                    ))}
                </ul>
              </>
            ) : null}
            <Transcript record={latest} />
            <details>
              <summary>Technical details</summary>
              <VersionLine name="Interview record" record={latest} />
              {open ? <p>Question ID {open.next_question_id}</p> : null}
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
        <Ready load={scenario} label="the scenario">
          {({ summary }) =>
            summary ? (
              <Ready load={stored} label="the interview">
                {(record) => view(record, summary.state)}
              </Ready>
            ) : (
              <p>
                <Link to={stepPath(scenarioId, "describe")}>Describe the scenario first.</Link>
              </p>
            )
          }
        </Ready>
      )}
    </section>
  );
}
