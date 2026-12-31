// The person who leads a mission names the candidate a delivered job is an attempt of. Every ID that exists is chosen
// from the lists of the server; only a new attempt gets a name.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import type { Scope } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Load } from "../shared/parts";
import { Choice, listCandidates, listMissions } from "../shared/runIds";
import { missionPhase, words } from "../shared/words";
import { when } from "../common-c/words";
import { humanLed } from "./PlanTests";

const NEW = "new";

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
  const [mission, setMission] = useState("");
  const [job, setJob] = useState("");
  const [candidate, setCandidate] = useState(NEW);
  const [name, setName] = useState("candidate-1");
  const [hypothesis, setHypothesis] = useState("");
  const action = useAction();
  const missions = useLoad(`iteration missions ${scope.workspace} ${scope.scenarioId} ${turn}`, async () =>
    (await listMissions(scope)).filter(humanLed),
  );
  const chosenMission = mission || (missions.data ?? missions.kept)?.at(-1)?.mission_id || "";
  const chosenJob = job || jobs.at(-1) || "";
  const candidates = useLoad(`iteration candidates ${scope.scenarioId} ${chosenMission} ${turn}`, async () =>
    chosenMission ? listCandidates(scope, chosenMission) : [],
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
                onChange={(value) => {
                  setMission(value);
                  setCandidate(NEW);
                }}
              />
              <Field label="Delivered build job">
                {(control) => (
                  <select {...control} value={chosenJob} onChange={(event) => setJob(event.target.value)}>
                    {jobs.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                  </select>
                )}
              </Field>
              <Field label="Attempt">
                {(control) => (
                  <select {...control} value={candidate} onChange={(event) => setCandidate(event.target.value)}>
                    <option value={NEW}>A new attempt</option>
                    {[...new Map((candidates.data ?? []).map((item) => [item.candidate_id, item])).values()].map((item) => (
                      <option key={item.candidate_id} value={item.candidate_id}>
                        {item.candidate_id}, {words(item.phase).toLowerCase()}
                      </option>
                    ))}
                  </select>
                )}
              </Field>
              {candidate === NEW ? (
                <Field label="Name of the new attempt" hint="Letters, digits and . _ : / - only.">
                  {(control) => <input {...control} type="text" value={name} onChange={(e) => setName(e.target.value)} />}
                </Field>
              ) : null}
              <Field label="What should be better this time (optional)">
                {(control) => (
                  <textarea
                    {...control}
                    maxLength={2000}
                    value={hypothesis}
                    onChange={(event) => setHypothesis(event.target.value)}
                  />
                )}
              </Field>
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
