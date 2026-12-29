// The mission cockpit (SFS-W4-03): what a mission may do, what it did, and the controls a person has over it.
import { useState, type ReactNode } from "react";
import { when } from "../common-c/words";
import type { Scope } from "../shared/api";
import { useLoad, useScope } from "../shared/hooks";
import { Load, NotAvailable, ScreenFrame } from "../shared/parts";
import { Choice, design } from "../shared/runIds";
import { Comparison } from "./Comparison";
import { NotProduction } from "./Confirmed";
import { Controls } from "./Controls";
import { AcceptanceChecklist, Goal, GrantPanel, Mode, StateBadge } from "./Dashboard";
import { Iterations } from "./Iterations";
import { openCockpit, readChecklist, readGrant, readProgress, sendMission, type Mission, type MissionAddress } from "./requests";
import { say } from "./words";

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section aria-label={title}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

function MissionView({ scope, known, address }: { scope: Scope; known: Mission; address: MissionAddress }) {
  // Every change reads the server again: no state is assumed from the click.
  const [turn, setTurn] = useState(0);
  const changed = () => setTurn((value) => value + 1);
  const key = `${turn} ${scope.workspace} ${scope.scenarioId} ${address.missionId}`;
  const status = useLoad(key, () => sendMission(scope, address, "mission_status", "Read by the Studio"));
  const grant = useLoad(key, () => readGrant(scope, address));
  const progress = useLoad(key, () => readProgress(scope, known));

  return (
    <>
      <Part title="Mission state">
        <Load state={status} label="the mission state">
          {(found) => <StateBadge status={found} />}
        </Load>
        <Load state={progress} label="the mission">
          {({ mission }) => <Goal mission={mission} grant={grant.data?.grant ?? null} />}
        </Load>
      </Part>
      <Part title="Controls">
        <Controls scope={scope} address={address} onChanged={changed} />
      </Part>
      <Part title="Working mode">
        <Mode mission={progress.data?.mission ?? known} />
      </Part>
      <Part title="Grant and limits">
        <Load state={grant} label="the grant">
          {(found) => <GrantPanel data={found} />}
        </Load>
      </Part>
      <Part title="Acceptance checklist">
        <Load state={progress} label="the results">
          {(found) =>
            // The grant names the goal, so the criteria wait for it; without a readable grant the newest ones are shown.
            grant.loading ? null : (
              <Criteria scope={scope} readKey={key} progress={found} goal={grant.data?.grant.envelope.goal_digest ?? null} />
            )
          }
        </Load>
      </Part>
      <Part title="Iterations">
        <Load state={progress} label="the candidates">
          {(found) => (
            <Iterations
              scenarioId={scope.scenarioId}
              progress={found}
              grant={grant.data === undefined ? undefined : (grant.data?.grant ?? null)}
            />
          )}
        </Load>
      </Part>
      <Part title="Compare candidates">
        <Comparison scope={scope} address={address} onChanged={changed} />
      </Part>
    </>
  );
}

function Criteria({
  scope,
  readKey,
  progress,
  goal,
}: {
  scope: Scope;
  readKey: string;
  progress: Parameters<typeof readChecklist>[1];
  goal: string | null;
}) {
  const state = useLoad(`${readKey} ${goal ?? ""}`, () => readChecklist(scope, progress, goal));
  return (
    <Load state={state} label="the acceptance criteria">
      {(found) => <AcceptanceChecklist data={found} champion={progress.mission.champion_candidate_id} />}
    </Load>
  );
}

export function Cockpit({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const [chosen, setChosen] = useState("");
  const opening = useLoad(`${scope.workspace} ${scenarioId}`, () => openCockpit(scope));
  return (
    <ScreenFrame title="Mission" scenarioId={scenarioId}>
      <p>
        <NotProduction />
      </p>
      <p>Everything here happens in the sandbox. Nothing on this page releases or changes a production system.</p>
      <Load state={opening} label="the missions">
        {({ missions, owner }) => {
          if (missions.length === 0) {
            return <p>No mission is recorded for this scenario yet.</p>;
          }
          const mission = missions.length === 1 ? missions[0] : missions.find((item) => item.mission_id === chosen);
          return (
            <>
              {missions.length > 1 ? (
                <Choice
                  label="Mission"
                  value={chosen}
                  options={missions.map((item) => [
                    item.mission_id,
                    `Started ${when(item.created_at)}, ${say(item.phase).toLowerCase()}, ${design(item.blueprint_version)}`,
                  ])}
                  onChange={setChosen}
                />
              ) : null}
              {!mission ? null : owner ? (
                <MissionView
                  key={mission.mission_id}
                  scope={scope}
                  known={mission}
                  address={{ ...owner, missionId: mission.mission_id }}
                />
              ) : (
                <NotAvailable
                  what="Mission state and controls"
                  why="No lifecycle record names the work item, and every mission request must carry it."
                />
              )}
            </>
          );
        }}
      </Load>
    </ScreenFrame>
  );
}
