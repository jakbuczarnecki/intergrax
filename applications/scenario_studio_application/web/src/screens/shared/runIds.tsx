// The evaluated run a screen works on, chosen from the lists of the server; kept per scenario.
import type { ReactNode } from "react";
import { SelectField, type Option } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { when, missionPhase, words } from "./words";
import { useDraft } from "./drafts";
import type { Schemas, Scope } from "./api";
import { useLoad, useScope } from "./hooks";
import { Load, Tech } from "./parts";
import { OpenRecord } from "./record";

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
  const complete = Boolean(ids.missionId.trim() && ids.candidateId.trim() && ids.runId.trim());
  return { ids, setIds, complete, missing: complete ? undefined : "Choose a run and its business evaluation first." };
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
  if (!held) {
    return none;
  }
  const { missionId, candidateId, runId } = held.ids;
  if (!sameRun(held.ids, ids)) {
    return (
      <>
        <p>
          The {what} read before belongs to run <code>{runId}</code>, attempt <code>{candidateId}</code>. That is not the
          chosen run, so it is not shown.
        </p>
        {none}
      </>
    );
  }
  return (
    <>
      <p className="muted">
        The {what} of run <code>{runId}</code>, attempt <code>{candidateId}</code>, mission <code>{missionId}</code>.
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

export const design = (version: number | null) => (version === null ? "design version not recorded" : `design version ${version}`);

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
  const known = options.some(([key]) => key === value);
  const typed: Option[] = value && !known ? [[value, "The ID typed below"]] : [];
  return <SelectField label={label} value={value} options={[["", "Choose"], ...typed, ...options]} onChange={onChange} />;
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
  const missions = useLoad(`missions ${scope.workspace} ${scope.scenarioId} ${turn}`, () => listMissions(scope));
  const candidates = useLoad(`candidates ${scope.workspace} ${scope.scenarioId} ${ids.missionId} ${turn}`, async () =>
    ids.missionId ? listCandidates(scope, ids.missionId) : [],
  );
  return (
    <Load state={missions} label="the missions">
      {(found) =>
        found.length === 0 ? (
          <p>
            No mission is recorded for this scenario, so there is no candidate to choose. On the Test step, lock the
            mission and record the iteration first.
          </p>
        ) : (
          <>
            <Choice
              label="Mission"
              value={ids.missionId}
              options={found.map((item) => [
                item.mission_id,
                `Started ${when(item.created_at)}, ${missionPhase(item).toLowerCase()}, ${design(item.blueprint_version)}`,
              ])}
              onChange={(missionId) => onChange({ ...ids, missionId, candidateId: "" })}
            />
            {ids.missionId ? (
              <Load state={candidates} label="the candidates">
                {(items) =>
                  items.length === 0 ? (
                    <p>No iteration is recorded for this mission. Record it on the Test step.</p>
                  ) : (
                    <Choice
                      label="Candidate"
                      value={ids.candidateId}
                      options={items.map((item) => [
                        item.candidate_id,
                        `Attempt ${item.candidate_revision} of ${when(item.created_at)}, ${words(item.phase).toLowerCase()}, ${design(item.blueprint_version)}`,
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
  return (
    <p>
      {run.isolation
        ? `This run was executed in the platform sandbox ${run.isolation.provider_id} (${run.isolation.isolation_tier}), which attested that outgoing network traffic is denied.`
        : "This run was executed on the Studio host, not in a platform sandbox."}
    </p>
  );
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
  const scope = useScope(scenarioId);
  const runs = useLoad(`runs ${scope.workspace} ${scenarioId} ${turn}`, () => listRuns(scope));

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
      <legend>Which run</legend>
      <Load state={runs} label="the recorded runs">
        {(found) => {
          const run = found.find((item) => item.run_id === ids.runId);
          return (
            <>
              {found.length === 0 ? (
                <p>No sandbox run is recorded for this scenario yet.</p>
              ) : (
                <Choice
                  label="Sandbox run"
                  value={ids.runId}
                  options={found.map((item) => [
                    item.run_id,
                    `${item.finished_at.slice(0, 19).replace("T", " ")} UTC, code run ${words(item.code_verdict).toLowerCase()}, ${design(item.blueprint_version)}`,
                  ])}
                  onChange={(runId) => choose(found, runId)}
                />
              )}
              {run ? <RunPlace run={run} /> : null}
              {run && run.evaluations.length > 1 ? (
                <Choice
                  label="Business evaluation"
                  value={ids.candidateId ? `${ids.missionId}/${ids.candidateId}` : ""}
                  options={run.evaluations.map((item, index) => [
                    `${item.mission_id}/${item.candidate_id}`,
                    `Evaluation ${index + 1}: ${words(item.business_verdict).toLowerCase()}`,
                  ])}
                  onChange={(key) => {
                    const item = run.evaluations.find((each) => `${each.mission_id}/${each.candidate_id}` === key);
                    onChange({ ...ids, missionId: item?.mission_id ?? "", candidateId: item?.candidate_id ?? "" });
                  }}
                />
              ) : null}
              {run && run.evaluations.length === 0 ? (
                <>
                  <p>No business evaluation of this run is recorded. Choose the candidate it belongs to.</p>
                  <CandidateChoice scope={scope} ids={ids} turn={turn} onChange={onChange} />
                </>
              ) : null}
              {run?.run_report_ref ? (
                <OpenRecord scenarioId={scenarioId} target={run.run_report_ref} name="Open the recorded report of this run" />
              ) : null}{" "}
              {run?.safety_report_ref ? (
                <OpenRecord scenarioId={scenarioId} target={run.safety_report_ref} name="Open the safety report of this run" />
              ) : null}
            </>
          );
        }}
      </Load>
      <Tech>
        <p>The IDs behind the choice. Type them only for a run that is not in the list.</p>
        {(
          [
            ["missionId", "Mission ID"],
            ["candidateId", "Candidate ID"],
            ["runId", "Run ID"],
          ] as const
        ).map(([key, text]) => (
          <TextField
            key={key}
            label={text}
            type="text"
            value={ids[key]}
            onChange={(typed) => onChange({ ...ids, blueprintVersion: null, [key]: typed })}
          />
        ))}
      </Tech>
    </fieldset>
  );
}
