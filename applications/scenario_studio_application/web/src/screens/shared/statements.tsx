// Where each statement comes from, and the answer it was written from, word for word.
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Disclosure } from "../../components/Disclosure";
import type { components } from "../../api/schema.gen";
import { statementTexts } from "../../language/catalog/statements";
import { useTexts } from "../../language/context";
import { SfxError } from "../../api/errors";
import { StatusChip } from "../../components/StatusChip";
import { readVersion, type Door } from "./reads";
import type { ArtifactRef, Discovery } from "./types";
import { UNCONFIRMED } from "./summaryParts";
import { useWords } from "./words";

export type StatementSource = components["schemas"]["StatementSource"];

export interface Sources {
  /** The version of the summary these sources are for. */
  version: number;
  statements: StatementSource[];
  /** `null`: the interview record the version names is not stored. */
  discovery: Discovery | null;
}

const en = statementTexts.en;

/** What the mark means for a decision, said wherever the mark is shown (UXF-RT-04). */
export const NOT_CONFIRMED_MEANS = en.notConfirmedMeans;

/** One stored interview as far as a summary depends on it. A confirmation gives a new version with the same facts. */
export interface InterviewState {
  version: number;
  facts: string;
}

export const interviewState = (record: Discovery | null | undefined): InterviewState | null =>
  record ? { version: record.version, facts: JSON.stringify(record.inferred_facts) } : null;

/** What a saved change does with newer answers, said wherever the person decides about them. */
export const EDITED_PARTS_STAY = en.editedPartsStay;

/** Said when the answers changed after the summary was written: the next saved change takes the new ones in. */
export function NewerInterview({
  from,
  written,
  current,
}: {
  from: ArtifactRef;
  /** The record the summary was written from; `null` when it is not at hand, then only the versions are compared. */
  written: Discovery | null;
  current: InterviewState | null;
}) {
  const t = useTexts(statementTexts);
  return current && current.version > from.version && interviewState(written)?.facts !== current.facts ? (
    <p role="note">
      {t.newerInterview(current.version, from.version)} {t.editedPartsStay}
    </p>
  ) : null;
}

/** Why saving is not available until the person said what happens to the newer answers. */
export const ANSWERS_FIRST = en.answersFirst;

/** Said before a version is saved. */
export const SAVED_IS_FINAL = en.savedIsFinal;

/** Said when the answers changed while the person was editing: they decide whether their input takes them in. */
export function InterviewMoved({ onKeep }: { onKeep: () => void }) {
  const t = useTexts(statementTexts);
  return (
    <>
      <Banner tone="danger">
        {t.interviewMoved} {t.editedPartsStay}
      </Banner>
      <Button onClick={onKeep}>{t.takeInAnswers}</Button>
    </>
  );
}

/** Where a part of the summary comes from; what no person stands behind is marked as a warning. */
export function Source({ source }: { source: string | undefined }) {
  const t = useTexts(statementTexts);
  const { provenanceWords } = useWords();
  return (
    <StatusChip
      tone={source === undefined || UNCONFIRMED.has(source) ? "warning" : "info"}
      label={source === undefined ? t.origin.NOT_RECORDED : provenanceWords(source)}
    />
  );
}

/** The interview record of exactly the version named; `null` when it is not stored. */
export async function readDiscovery(door: Door, scenarioId: string, ref: ArtifactRef): Promise<Discovery | null> {
  try {
    return await readVersion<Discovery>(door, scenarioId, ref.artifact_id, ref.version);
  } catch (error) {
    if (error instanceof SfxError && error.code === "sfx.persistence.not_found") {
      return null;
    }
    throw error;
  }
}

/** The recorded source of every statement of one version of the summary. */
export async function readSources(
  door: Door,
  scenarioId: string,
  version: number,
  discovery: ArtifactRef,
): Promise<Sources> {
  const { record } = await door.client.call(
    "read_statement_sources",
    { workspace_id: door.workspace, scenario_id: scenarioId, version },
    { workspace: door.workspace },
  );
  return { version, statements: record.statements, discovery: await readDiscovery(door, scenarioId, discovery) };
}

export const sourceOf = (sources: Sources, list: string, entryId: string) =>
  sources.statements.find((item) => item.list_name === list && item.entry_id === entryId);

/** The mark alone, where the answer does not fit. */
export const OriginMark = ({ statement }: { statement: StatementSource | undefined }) => {
  const t = useTexts(statementTexts);
  const source = statement?.source ?? "NOT_RECORDED";
  return <StatusChip tone={source === "ANSWERED" ? "info" : "warning"} label={t.origin[source]} />;
};

const questionsOf = (statement: StatementSource) =>
  statement.list_name === "acceptance_criteria"
    ? ["q.goals", `q.truth/${statement.entry_id}`]
    : [`q.${statement.list_name}`];

const LONG = 300;

const answersTo = (questionIds: string[], discovery: Discovery | null) =>
  questionIds.flatMap(
    (id) => discovery?.turns.filter((turn) => turn.question_id === id && turn.answer_text_untrusted).slice(-1) ?? [],
  );

function OriginalAnswers({ turns }: { turns: Discovery["turns"] }) {
  const t = useTexts(statementTexts);
  const { who } = useWords();
  return turns.map((turn) => {
    const quote = <blockquote className="user-text">{turn.answer_text_untrusted}</blockquote>;
    return (
      <div key={turn.turn_index} className="original-answer">
        <p className="muted">
          {t.originalAnswerTo(turn.question_text)}
          {turn.answered_by ? t.answeredBy(who(turn.answered_by)) : t.personNotRecorded}:
        </p>
        {(turn.answer_text_untrusted ?? "").length > LONG ? (
          <Disclosure summary={t.wholeAnswer}>{quote}</Disclosure>
        ) : (
          quote
        )}
      </div>
    );
  });
}

/** The answer behind a part of the summary whose entries carry no recorded source; nothing when none is stored. */
export const PartAnswer = ({ part, discovery }: { part: string; discovery: Discovery | null }) => (
  <OriginalAnswers turns={answersTo([`q.${part}`], discovery)} />
);

/** The mark of one statement and, beside it, the original answer to the question it belongs to. */
export function Origin({ statement, discovery }: { statement: StatementSource | undefined; discovery: Discovery | null }) {
  const t = useTexts(statementTexts);
  if (!statement || statement.source === "NOT_RECORDED") {
    return <OriginMark statement={statement} />;
  }
  const turns = answersTo(questionsOf(statement), discovery);
  return (
    <>
      <OriginMark statement={statement} />
      {turns.length === 0 ? (
        <span className="muted"> {t.noOriginalAnswer}</span>
      ) : (
        <OriginalAnswers turns={turns} />
      )}
    </>
  );
}
