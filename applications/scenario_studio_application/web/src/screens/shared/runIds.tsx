// The identifiers of one evaluated run. The API lists no runs, so the person names the run; kept per scenario.
import { Field } from "../../components/Field";
import { useDraft } from "../common-c/drafts";

export interface RunIds {
  missionId: string;
  candidateId: string;
  runId: string;
}

export function useRunIds(scenarioId: string) {
  const [ids, setIds] = useDraft<RunIds>(`run ${scenarioId}`, { missionId: "", candidateId: "", runId: "" });
  const complete = Boolean(ids.missionId.trim() && ids.candidateId.trim() && ids.runId.trim());
  return { ids, setIds, complete, missing: complete ? undefined : "Enter the mission, candidate and run IDs." };
}

export function RunIdFields({ ids, onChange }: { ids: RunIds; onChange: (ids: RunIds) => void }) {
  const fields = [
    ["missionId", "Mission ID"],
    ["candidateId", "Candidate ID"],
    ["runId", "Run ID"],
  ] as const;
  return (
    <>
      <p className="muted">The API lists no runs: enter the identifiers the command line or the mission printed.</p>
      {fields.map(([key, text]) => (
        <Field key={key} label={text}>
          {(control) => (
            <input {...control} type="text" value={ids[key]} onChange={(e) => onChange({ ...ids, [key]: e.target.value })} />
          )}
        </Field>
      ))}
    </>
  );
}
