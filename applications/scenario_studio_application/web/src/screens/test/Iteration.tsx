// The person who leads a mission names the candidate a delivered job is an attempt of. Every ID that exists is chosen
// from the lists of the server; only a new attempt gets a name.
import { SelectField } from "../../components/SelectField";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import type { Scope } from "../shared/api";
import { useDraft, useDraftStored } from "../shared/drafts";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Load } from "../shared/parts";
import { Choice, listCandidates, listMissions } from "../shared/runIds";
import { when } from "../shared/words";
import { humanLed } from "./PlanTests";
import { codeText, missionPhase } from "../shared/serverCodes";

const NEW = "new";

const EMPTY = { mission: "", job: "", candidate: NEW, name: "candidate-1", hypothesis: "" };

export function Iteration({
  scope,
  jobs,
  turn,
  onRecorded,
}: {
  scope: Scope;
  jobs: string[];
  turn: number;
  onRecorded: (missionId: string, candidateId: string) => void;
}) {
  const key = `iteration ${scope.scenarioId}`;
  const [draft, setDraft] = useDraft(key, EMPTY);
  const stored = useDraftStored<typeof EMPTY>(key);
  const { mission, job, candidate, name, hypothesis } = draft;
  const change = (next: Partial<typeof EMPTY>) => setDraft({ ...draft, ...next });
  const action = useAction();
  const missions = useLoad(
    `iteration missions ${scope.workspace} ${scope.scenarioId}`,
    async () => (await listMissions(scope)).filter(humanLed),
    turn,
  );
  const chosenMission = mission || (missions.data ?? missions.kept)?.at(-1)?.mission_id || "";
  const chosenJob = job || jobs.at(-1) || "";
  const candidates = useLoad(
    `iteration candidates ${scope.workspace} ${scope.scenarioId} ${chosenMission}`,
    async () => (chosenMission ? listCandidates(scope, chosenMission) : []),
    turn,
  );
  const candidateId = (candidate === NEW ? name : candidate).trim();

  return (
    <section aria-label="Record the iteration">
      <h2>Record the iteration</h2>
      <p>You say which attempt a delivered build is. It is recorded in your name; the evaluation needs it.</p>
      <Load state={missions} label="the missions">
        {(found) =>
          found.length === 0 ? (
            <p>Lock the mission first.</p>
          ) : (
            <>
              <Choice
                label="Mission"
                value={chosenMission}
                options={found.map((item) => [
                  item.mission_id,
                  `Started ${when(item.created_at)}, ${missionPhase(item).toLowerCase()}`,
                ])}
                onChange={(value) => change({ mission: value, candidate: NEW })}
              />
              <SelectField
                label="Delivered build job"
                value={chosenJob}
                options={jobs.map((id) => [id, id] as const)}
                onChange={(value) => change({ job: value })}
              />
              <Load state={candidates} label="the earlier attempts">
                {(items) => (
                  <SelectField
                    label="Attempt"
                    value={candidate}
                    options={[
                      [NEW, "A new attempt"],
                      ...[...new Map(items.map((item) => [item.candidate_id, item])).values()].map(
                        (item) => [item.candidate_id, `${item.candidate_id}, ${codeText(item.phase).toLowerCase()}`] as const,
                      ),
                    ]}
                    onChange={(value) => change({ candidate: value })}
                  />
                )}
              </Load>
              {candidate === NEW ? (
                <TextField label="Name of the new attempt" hint="Letters, digits and . _ : / - only." type="text" value={name} onChange={(value) => change({ name: value })} />
              ) : null}
              <TextArea
                label="What should be better this time (optional)"
                maxLength={2000}
                value={hypothesis}
                onChange={(value) => change({ hypothesis: value })}
              />
            </>
          )
        }
      </Load>
      <Button
        authority="L2"
        disabledReason={
          !chosenMission
            ? "Lock the mission first."
            : !chosenJob
              ? "There is no build job."
              : !candidateId
                ? "Name the attempt."
                : undefined
        }
        onClick={() =>
          action.run(async () => {
            await scope.client.call(
              "record_iteration",
              {
                workspace_id: scope.workspace,
                scenario_id: scope.scenarioId,
                job_id: chosenJob,
                mission_id: chosenMission,
                candidate_id: candidateId,
                improvement_hypothesis: hypothesis.trim() || null,
              },
              { workspace: scope.workspace },
            );
            stored(draft);
            onRecorded(chosenMission, candidateId);
            return "The iteration is recorded.";
          })
        }
      >
        Record the iteration
      </Button>
      <ActionFeedback action={action} />
    </section>
  );
}
