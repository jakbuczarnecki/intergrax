import { useEffect, useRef, type FormEvent } from "react";
import { FlagField } from "../../components/Checkbox";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { useDraft, useDraftStored } from "../shared/drafts";
import { Preview } from "../shared/Preview";
import { type Door } from "../shared/reads";
import { EDITED_PARTS_STAY, type InterviewState } from "../shared/statements";
import type { Specification } from "../shared/types";
import { editsFor, fromEntries, newEntry, toEntries, type Entry, type FieldShape, type Member } from "./fields";
import { draftKey, shown, type Save, type FieldDraft } from "./entries";

export function Statement({ field, entry }: { field: FieldShape; entry: Entry }) {
  if (field.shape !== "list") {
    return (
      <>
        {field.members.map((member) => (
          <span key={member.key} className="user-text">
            {field.shape === "record" ? `${member.label}: ` : ""}
            {shown(member, entry[member.key])}{" "}
          </span>
        ))}
      </>
    );
  }
  const main = field.members.find((member) => member.key === field.main);
  return (
    <>
      <span className="user-text">{main ? shown(main, entry[main.key]) : ""}</span>
      <span className="muted">
        {" "}
        {field.members
          .filter((member) => member.key !== field.main && !member.key.endsWith("_id"))
          .map((member) => `${member.label}: ${shown(member, entry[member.key]).toLowerCase()}`)
          .join("; ")}
      </span>
    </>
  );
}

/** One member of an entry, in the control that fits its type. */
function MemberField({
  member,
  value,
  first,
  onChange,
}: {
  member: Member;
  value: unknown;
  first: boolean;
  onChange: (value: unknown) => void;
}) {
  if (member.type === "flag") {
    return <FlagField label={member.label} checked={Boolean(value)} onChange={onChange} />;
  }
  if (member.type === "choice") {
    return (
      <SelectField
        label={member.label}
        autoFocus={first}
        value={String(value ?? "")}
        options={[["", "choose"], ...member.options.map((option) => [option, shown(member, option).toLowerCase()] as const)]}
        onChange={onChange}
      />
    );
  }
  return (
    <TextField
      label={member.label}
      autoFocus={first}
      type={member.type === "number" ? "number" : "text"}
      value={value === null || value === undefined ? "" : String(value)}
      onChange={(typed) => onChange(member.type !== "number" ? typed : typed === "" ? null : Number(typed))}
    />
  );
}

export function Editor({
  door,
  field,
  specification,
  interview,
  focus,
  save,
  close,
}: {
  door: Door;
  field: FieldShape;
  specification: Specification;
  interview: InterviewState | null;
  focus: number;
  save: Save;
  close: () => void;
}) {
  const stored = JSON.stringify(specification[field.name]);
  const [draft, setDraft, clear, unsaved] = useDraft<FieldDraft>(draftKey(specification, field), {
    base: stored,
    interview,
    entries: toEntries(field, specification),
  });
  const draftStored = useDraftStored<FieldDraft>(draftKey(specification, field));
  const latest = useRef({ draft, unsaved });
  const open = useRef(false);
  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
    };
  }, []);
  useEffect(() => {
    latest.current = { draft, unsaved };
  }, [draft, unsaved]);
  const { entries } = draft;
  const changedElsewhere = draft.base !== stored;
  const newerAnswers = !changedElsewhere && draft.interview?.facts !== interview?.facts;
  const blocked = changedElsewhere
    ? "The stored value changed."
    : newerAnswers
      ? "Decide first about the newer interview answers."
      : undefined;
  const setEntries = (next: Entry[]) => setDraft({ ...draft, entries: next });
  const set = (index: number, key: string, value: unknown) =>
    setEntries(entries.map((entry, at) => (at === index ? { ...entry, [key]: value } : entry)));
  const discard = () => {
    clear();
    close();
  };

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!blocked) {
      save(field, fromEntries(field, entries), `${field.label}: the correction was saved as a new version.`, () => {
        draftStored(draft);
        // Input written while this was being saved stays on the screen, and so does an editor opened after this one.
        if (open.current && (!latest.current.unsaved || latest.current.draft === draft)) {
          close();
        }
      });
    }
  }

  return (
    <form onSubmit={submit} noValidate aria-label={`Edit ${field.label}`}>
      {entries.map((entry, index) => (
        <fieldset key={index}>
          <legend>{field.shape === "list" ? `${field.label} ${index + 1}` : field.label}</legend>
          {field.members.map((member) => (
            <MemberField
              key={member.key}
              member={member}
              value={entry[member.key]}
              first={index === focus && member.key === (field.main ?? field.members[0]?.key)}
              onChange={(value) => set(index, member.key, value)}
            />
          ))}
          {field.shape === "list" ? (
            <Button onClick={() => setEntries(entries.filter((_, at) => at !== index))}>
              Remove {field.label} {index + 1}
            </Button>
          ) : null}
        </fieldset>
      ))}
      {field.shape === "list" ? (
        <Button onClick={() => setEntries([...entries, newEntry(field)])}>Add an entry</Button>
      ) : null}
      {changedElsewhere ? (
        <p role="alert">
          This part has a newer version than the one you started from. Discard your changes and edit the new version.
        </p>
      ) : null}
      <p>
        A saved version is final: it cannot be changed or taken back. You can always save a further correction as a new
        version.
      </p>
      <Preview
        door={door}
        scenarioId={specification.scenario_id}
        slug={specification.scenario_slug}
        edits={editsFor(specification, field.name, fromEntries(field, entries))}
      />
      {newerAnswers ? (
        <>
          <p role="alert">
            The interview changed after you started editing. Preview before you decide: the preview holds the newer
            answers. {EDITED_PARTS_STAY}
          </p>
          <Button onClick={() => setDraft({ ...draft, interview })}>Keep my input and take in the newer answers</Button>
        </>
      ) : null}
      <Button type="submit" disabledReason={blocked}>
        Save correction
      </Button>
      <Button onClick={discard}>Discard changes</Button>
    </form>
  );
}
