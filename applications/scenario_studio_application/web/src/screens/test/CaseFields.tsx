import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import type { Schemas } from "../shared/api";

type Kind = Schemas["TruthCase"]["kind"];

export type Truth = Schemas["AcceptanceTruth"];

interface CaseEntry {
  kind: Kind | "";
  description: string;
  outcome: string;
  fixture: string;
}

export interface Entry {
  main: CaseEntry;
  refused: CaseEntry;
}

const EMPTY: CaseEntry = { kind: "", description: "", outcome: "", fixture: "" };

export const BLANK: Entry = { main: EMPTY, refused: EMPTY };

export const MAIN_KINDS = [
  ["POSITIVE", "A normal case that must succeed"],
  ["NEGATIVE", "A case that must be refused or handled as wrong"],
  ["SECURITY", "An attempt to misuse the system"],
  ["EVAL", "A case judged by an evaluation"],
] as const;

export const REFUSED_KINDS = MAIN_KINDS.filter(([kind]) => kind === "NEGATIVE" || kind === "SECURITY");

export const touched = (entry: CaseEntry) =>
  Boolean(entry.kind || entry.description.trim() || entry.outcome.trim() || entry.fixture.trim());

export const filled = (entry: CaseEntry) => Boolean(entry.kind && entry.description.trim() && entry.outcome.trim());

export const truthCase = (caseId: string, entry: CaseEntry): Schemas["TruthCase"] =>
  ({
    case_id: caseId,
    kind: entry.kind as Kind,
    description: entry.description.trim(),
    fixture_ref: entry.fixture.trim() || null,
    expected_outcome: entry.outcome.trim(),
  }) as Schemas["TruthCase"];

export function CaseFields({
  title,
  entry,
  kinds,
  onChange,
}: {
  title: string;
  entry: CaseEntry;
  kinds: readonly (readonly [string, string])[];
  onChange: (entry: CaseEntry) => void;
}) {
  return (
    <>
      <SelectField
        label={`${title}: kind of case`}
        value={entry.kind}
        options={[["", "Choose"], ...kinds]}
        onChange={(kind) => onChange({ ...entry, kind: kind as Kind | "" })}
      />
      {(
        [
          ["description", "what happens"],
          ["outcome", "what must come out"],
          ["fixture", "released input it uses (optional)"],
        ] as const
      ).map(([key, text]) => (
        <TextField
          key={key}
          label={`${title}: ${text}`}
          type="text"
          value={entry[key]}
          onChange={(typed) => onChange({ ...entry, [key]: typed })}
        />
      ))}
    </>
  );
}
