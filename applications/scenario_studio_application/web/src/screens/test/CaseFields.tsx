import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import type { Schemas } from "../shared/api";
import { useWords } from "../shared/words";
import { testMissionTexts } from "../../language/catalog/screens/testMission";
import { useTexts } from "../../language/context";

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

export const MAIN_KINDS = ["POSITIVE", "NEGATIVE", "SECURITY", "EVAL"] as const;

export const REFUSED_KINDS = ["NEGATIVE", "SECURITY"] as const;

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
  kinds: readonly Kind[];
  onChange: (entry: CaseEntry) => void;
}) {
  const t = useTexts(testMissionTexts);
  const { words } = useWords();
  return (
    <>
      <SelectField
        label={`${title}: ${t.kindOfCase}`}
        value={entry.kind}
        options={[["", t.choose], ...kinds.map((kind) => [kind, words(kind)] as const)]}
        onChange={(kind) => onChange({ ...entry, kind: kind as Kind | "" })}
      />
      {(
        [
          ["description", t.whatHappens],
          ["outcome", t.whatComesOut],
          ["fixture", t.fixture],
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
