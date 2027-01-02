// The evaluated run a screen works on, chosen from the lists of the server; kept per scenario.
import type { ReactNode } from "react";
import { SelectField, type Option } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { runTexts } from "../../language/catalog/runs";
import { useTexts } from "../../language/context";
import { useWords } from "./words";
import { useDraft } from "./drafts";
import type { Schemas, Scope } from "./api";
import { useLoad, useScope } from "./hooks";
import { Load, Tech } from "./parts";
import { OpenRecord } from "./record";
import { useCodes } from "./serverCodes";

export type RunSummary = Schemas["SandboxRunSummary"];

export interface RunIds {
  missionId: string;
  candidateId: string;
  runId: string;
  /** The design version the run executed, when the server recorded it. */
  blueprintVersion?: number | null;
}

const NOTHING: RunIds = { missionId: "", candidateId: "", runId: "" };

export function useRunIds(scenarioId: string) {
  const [ids, setIds] = useDraft<RunIds>(`run ${scenarioId}`, NOTHING, { unsaved: false });
  const t = useTexts(runTexts);
  const complete = Boolean(ids.missionId.trim() && ids.candidateId.trim() && ids.runId.trim());
  return { ids, setIds, complete, missing: complete ? undefined : t.chooseFirst };
}

/** A record together with the run it was asked for. */
export interface OfRun<T> {
  ids: RunIds;
  record: T;
}

const sameRun = (a: RunIds, b: RunIds) =>
  (["missionId", "candidateId", "runId"] as const).every((key) => a[key].trim() === b[key].trim());

/** Shows a record only while its own run is the chosen one, and names that run. */
export function ForRun<T>({
  held,
  ids,
  what,
  none,
  children,
}: {
  held: OfRun<T> | undefined;
  ids: RunIds;
  what: string;
  /** Shown while no record of the chosen run is there. */
  none: ReactNode;
  children: (record: T) => ReactNode;
}) {
  const t = useTexts(runTexts);
  if (!held) {
    return none;
  }
  const { missionId, candidateId, runId } = held.ids;
  if (!sameRun(held.ids, ids)) {
    return (
      <>
        <p>
          {t.otherRunStart(what)} <code>{runId}</code>, {t.attempt} <code>{candidateId}</code>. {t.otherRunEnd}
        </p>
        {none}
      </>
    );
  }
  return (
    <>
      <p className="muted">
        {t.ofRun(what)} <code>{runId}</code>, {t.attempt} <code>{candidateId}</code>, {t.mission}{" "}
        <code>{missionId}</code>.
      </p>
      {children(held.record)}
    </>
  );
}

type ListOperation =
  | "list_sandbox_runs"
  | "list_missions"
  | "list_candidates"
  | "list_metric_declarations"
  | "list_comparisons";

/** Every page of one list of the scenario. */
export async function pages<T>(
  scope: Scope,
  operation: ListOperation,
  extra: Record<string, unknown>,
  items: (record: never) => T[],
): Promise<T[]> {
  const found: T[] = [];
  let after: string | null = null;
  do {
    const { record }: { record: { next_after_id: string | null } } = await scope.client.call(
      operation,
      { workspace_id: scope.workspace, scenario_id: scope.scenarioId, after_id: after, limit: 50, ...extra },
      { workspace: scope.workspace },
    );
    found.push(...items(record as never));
    after = record.next_after_id;
  } while (after);
  return found;
}

export const listRuns = (scope: Scope) =>
  pages(scope, "list_sandbox_runs", {}, (record: Schemas["SandboxRunListView"]) => record.runs);
export const listMissions = (scope: Scope) =>
  pages(scope, "list_missions", {}, (record: Schemas["MissionListView"]) => record.missions);
export const listCandidates = (scope: Scope, missionId: string) =>
  pages(scope, "list_candidates", { mission_id: missionId }, (record: Schemas["CandidateListView"]) => record.candidates);

export function Choice({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: readonly Option[];
  onChange: (value: string) => void;
}) {
  const t = useTexts(runTexts);
  const known = options.some(([key]) => key === value);
  const typed: Option[] = value && !known ? [[value, t.typedId]] : [];
  return <SelectField label={label} value={value} options={[["", t.choose], ...typed, ...options]} onChange={onChange} />;
}

/** Shown only for a run without a recorded evaluation, which would have named both. */
function CandidateChoice({
  scope,
  ids,
  turn,
  onChange,
}: {
  scope: Scope;
  ids: RunIds;
  turn: number;
  onChange: (ids: RunIds) => void;
}) {
  const t = useTexts(runTexts);
  const { when, designVersion } = useWords();
  const { codeText, missionPhase } = useCodes();
  const missions = useLoad(`missions ${scope.workspace} ${scope.scenarioId}`, () => listMissions(scope), turn);
  const candidates = useLoad(
    `candidates ${scope.workspace} ${scope.scenarioId} ${ids.missionId}`,
    async () => (ids.missionId ? listCandidates(scope, ids.missionId) : []),
    turn,
  );
  return (
    <Load state={missions} label={t.theMissions}>
      {(found) =>
        found.length === 0 ? (
          <p>{t.noMission}</p>
        ) : (
          <>
            <Choice
              label={t.missionLabel}
              value={ids.missionId}
              options={found.map((item) => [
                item.mission_id,
                t.missionOption(
                  when(item.created_at),
                  missionPhase(item).toLowerCase(),
                  designVersion(item.blueprint_version),
                ),
              ])}
              onChange={(missionId) => onChange({ ...ids, missionId, candidateId: "" })}
            />
            {ids.missionId ? (
              <Load state={candidates} label={t.theCandidates}>
                {(items) =>
                  items.length === 0 ? (
                    <p>{t.noIteration}</p>
                  ) : (
                    <Choice
                      label={t.candidateLabel}
                      value={ids.candidateId}
                      options={items.map((item) => [
                        item.candidate_id,
                        t.candidateOption(
                          item.candidate_revision,
                          when(item.created_at),
                          codeText(item.phase).toLowerCase(),
                          designVersion(item.blueprint_version),
                        ),
                      ])}
                      onChange={(candidateId) => onChange({ ...ids, candidateId })}
                    />
                  )
                }
              </Load>
            ) : null}
          </>
        )
      }
    </Load>
  );
}

/** Where the run was executed, as its record states it. */
function RunPlace({ run }: { run: RunSummary }) {
  const t = useTexts(runTexts);
  return <p>{run.isolation ? t.inSandbox(run.isolation.provider_id, run.isolation.isolation_tier) : t.onHost}</p>;
}

export function RunChooser({
  scenarioId,
  ids,
  onChange,
  turn = 0,
}: {
  scenarioId: string;
  ids: RunIds;
  onChange: (ids: RunIds) => void;
  /** Changes after a new run, so the list is read again. */
  turn?: number;
}) {
  const t = useTexts(runTexts);
  const { words, designVersion } = useWords();
  const scope = useScope(scenarioId);
  const runs = useLoad(`runs ${scope.workspace} ${scenarioId}`, () => listRuns(scope), turn);

  function choose(found: RunSummary[], runId: string) {
    const run = found.find((item) => item.run_id === runId);
    const only = run?.evaluations.length === 1 ? run.evaluations[0] : undefined;
    onChange({
      missionId: only?.mission_id ?? "",
      candidateId: only?.candidate_id ?? "",
      runId,
      blueprintVersion: run?.blueprint_version ?? null,
    });
  }

  return (
    <fieldset>
      <legend>{t.whichRun}</legend>
      <Load state={runs} label={t.theRuns}>
        {(found) => {
          const run = found.find((item) => item.run_id === ids.runId);
          return (
            <>
              {found.length === 0 ? (
                <p>{t.noRun}</p>
              ) : (
                <Choice
                  label={t.runLabel}
                  value={ids.runId}
                  options={found.map((item) => [
                    item.run_id,
                    t.runOption(
                      // Seconds tell runs of the same minute apart.
                      `${item.finished_at.slice(0, 19).replace("T", " ")} UTC`,
                      words(item.code_verdict).toLowerCase(),
                      designVersion(item.blueprint_version),
                    ),
                  ])}
                  onChange={(runId) => choose(found, runId)}
                />
              )}
              {run ? <RunPlace run={run} /> : null}
              {run && run.evaluations.length > 1 ? (
                <Choice
                  label={t.evaluationLabel}
                  value={ids.candidateId ? `${ids.missionId}/${ids.candidateId}` : ""}
                  options={run.evaluations.map((item, index) => [
                    `${item.mission_id}/${item.candidate_id}`,
                    t.evaluationOption(index + 1, words(item.business_verdict).toLowerCase()),
                  ])}
                  onChange={(key) => {
                    const item = run.evaluations.find((each) => `${each.mission_id}/${each.candidate_id}` === key);
                    onChange({ ...ids, missionId: item?.mission_id ?? "", candidateId: item?.candidate_id ?? "" });
                  }}
                />
              ) : null}
              {run && run.evaluations.length === 0 ? (
                <>
                  <p>{t.noEvaluation}</p>
                  <CandidateChoice scope={scope} ids={ids} turn={turn} onChange={onChange} />
                </>
              ) : null}
              {run?.run_report_ref ? (
                <OpenRecord scenarioId={scenarioId} target={run.run_report_ref} name={t.openRunReport} />
              ) : null}{" "}
              {run?.safety_report_ref ? (
                <OpenRecord scenarioId={scenarioId} target={run.safety_report_ref} name={t.openSafetyReport} />
              ) : null}
            </>
          );
        }}
      </Load>
      <Tech>
        <p>{t.idsBehind}</p>
        {(["missionId", "candidateId", "runId"] as const).map((key) => (
          <TextField
            key={key}
            label={t[key]}
            type="text"
            value={ids[key]}
            onChange={(typed) => onChange({ ...ids, blueprintVersion: null, [key]: typed })}
          />
        ))}
      </Tech>
    </fieldset>
  );
}
