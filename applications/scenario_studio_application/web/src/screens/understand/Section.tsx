import { useState } from "react";
import { Button } from "../../components/Button";
import { useDraft } from "../shared/drafts";
import { ActionFeedback } from "../shared/parts";
import { type Action } from "../shared/hooks";
import { type Door } from "../shared/reads";
import { Origin, PartAnswer, sourceOf, type InterviewState, type Sources } from "../shared/statements";
import { ENTRY_ID, UNCONFIRMED } from "../shared/summaryParts";
import type { Specification } from "../shared/types";
import { toEntries, type Entry, type FieldShape } from "./fields";
import { Source } from "../shared/statements";
import { draftKey, type Save, type FieldDraft } from "./entries";
import { Statement, Editor } from "./Editor";
import { understandScreenTexts } from "../../language/catalog/screens/understand";
import { useTexts } from "../../language/context";

export type Statement_ = Sources["statements"][number];

/** One confirmation at a time; its outcome is shown beside the statement it was asked for. */
export type Confirming = { action: Action; target: string; run: (statement: Statement_) => void };

export const statementKey = (statement: Statement_) => `${statement.list_name}/${statement.entry_id}`;

export function Section({
  door,
  field,
  specification,
  interview,
  sources,
  save,
  confirming,
}: {
  door: Door;
  field: FieldShape;
  specification: Specification;
  interview: InterviewState | null;
  sources: Sources | null;
  save: Save;
  confirming: Confirming;
}) {
  const [, , , started] = useDraft<FieldDraft | null>(draftKey(specification, field), null);
  const [editing, setEditing] = useState<number | undefined>(started ? 0 : undefined);
  const source = specification.field_provenance[field.name];
  const t = useTexts(understandScreenTexts).section;
  const entries = toEntries(field, specification);
  const idKey = ENTRY_ID[field.name];
  const origin = (entry: Entry) =>
    !idKey ? null : sources ? (
      <Origin statement={sourceOf(sources, field.name, String(entry[idKey]))} discovery={sources.discovery} />
    ) : (
      <span className="muted">{t.readingSource}</span>
    );
  const asItStands = (entry: Entry) => {
    const statement = idKey && sources ? sourceOf(sources, field.name, String(entry[idKey])) : undefined;
    if (!statement) {
      return null;
    }
    return (
      <>
        <span className="muted">
          {statement.turn_index === null ? t.noSource : t.turn(statement.turn_index + 1)}
        </span>
        {statement.source === "ANSWERED" ? null : (
          <Button
            disabledReason={confirming.action.busy ? t.recording : undefined}
            onClick={() => confirming.run(statement)}
          >
            {t.asItStands} <span className="visually-hidden">{`(${statement.text})`}</span>
          </Button>
        )}
        {confirming.target === statementKey(statement) ? <ActionFeedback banner action={confirming.action} /> : null}
      </>
    );
  };
  const wrong = (index: number) => (
    <Button onClick={() => setEditing(index)}>
      {t.wrong} <span className="visually-hidden">{`(${field.label} ${index + 1})`}</span>
    </Button>
  );
  return (
    <section aria-label={field.label} className="statement-group">
      <h2>
        {field.label} {idKey ? null : <Source source={source} />}
      </h2>
      {idKey || !sources ? null : <PartAnswer part={field.name} discovery={sources.discovery} />}
      {editing === undefined ? (
        <>
          {entries.length === 0 ? <p className="muted">{t.nothing}</p> : null}
          <ul>
            {entries.map((entry, index) => (
              <li key={index}>
                <Statement field={field} entry={entry} /> {origin(entry)} {asItStands(entry)} {wrong(index)}
              </li>
            ))}
          </ul>
          <Button onClick={() => setEditing(0)}>{t.edit(field.label)}</Button>
          {source && UNCONFIRMED.has(source) ? (
            <Button
              onClick={() =>
                save(field, specification[field.name], t.confirmedSaved(field.label))
              }
            >
              {t.confirmCorrect(field.label)}
            </Button>
          ) : null}
          {idKey && source && UNCONFIRMED.has(source) ? (
            <p className="muted">
              {t.listNote}
            </p>
          ) : null}
        </>
      ) : (
        <Editor
          door={door}
          field={field}
          specification={specification}
          interview={interview}
          focus={editing}
          save={save}
          close={() => setEditing(undefined)}
        />
      )}
    </section>
  );
}
