// The mission cockpit (SFS-W4-03): what a mission may do, what it did, and the controls a person has over it.
import { useState, type ReactNode } from "react";
import { useCodes } from "../shared/serverCodes";
import { useWords } from "../shared/words";
import { useTexts } from "../../language/context";
import { cockpitScreenTexts, MISSION_READ_REASON } from "../../language/catalog/screens/cockpit";
import type { Scope } from "../shared/api";
import { useLoad, useScope } from "../shared/hooks";
import { Load, NotAvailable, ScreenFrame } from "../shared/parts";
import { Choice } from "../shared/runIds";
import { Comparison } from "./Comparison";
import { NotProduction } from "./Confirmed";
import { Controls } from "./Controls";
import { AcceptanceChecklist, Goal, GrantPanel, Mode, StateBadge } from "./Dashboard";
import { Iterations } from "./Iterations";
import {
  openCockpit,
  readChecklist,
  readGrant,
  readProgress,
  sendMission,
  type Mission,
  type MissionAddress,
} from "./requests";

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
  const t = useTexts(cockpitScreenTexts);
  const key = `${scope.workspace} ${scope.scenarioId} ${address.missionId}`;
  const status = useLoad(key, () => sendMission(scope, address, "mission_status", MISSION_READ_REASON), turn);
  const grant = useLoad(key, () => readGrant(scope, address), turn);
  const progress = useLoad(key, () => readProgress(scope, known), turn);

  return (
    <>
      <Part title={t.part.state}>
        <Load state={status} label={t.loading.state}>
          {(found) => <StateBadge status={found} />}
        </Load>
        <Load state={progress} label={t.loading.mission}>
          {({ mission }) => <Goal mission={mission} />}
        </Load>
      </Part>
      <Part title={t.part.controls}>
        <Controls scope={scope} address={address} onChanged={changed} />
      </Part>
      <Part title={t.part.mode}>
        <Mode mission={progress.data?.mission ?? known} />
      </Part>
      <Part title={t.part.grant}>
        <Load state={grant} label={t.loading.grant}>
          {(found) => <GrantPanel data={found} />}
        </Load>
      </Part>
      <Part title={t.part.acceptance}>
        <Load state={progress} label={t.loading.results}>
          {(found) => <Criteria scope={scope} readKey={key} progress={found} />}
        </Load>
      </Part>
      <Part title={t.part.iterations}>
        <Load state={progress} label={t.loading.candidates}>
          {(found) => (
            <Iterations
              scenarioId={scope.scenarioId}
              progress={found}
              grant={grant.data === undefined ? undefined : (grant.data?.grant ?? null)}
            />
          )}
        </Load>
      </Part>
      <Part title={t.part.compare}>
        <Comparison
          scope={scope}
          address={address}
          readKey={key}
          turn={turn}
          ruledOut={progress.data?.championRuledOut ? (progress.data.mission.champion_candidate_id ?? null) : null}
          onChanged={changed}
        />
      </Part>
    </>
  );
}

function Criteria({
  scope,
  readKey,
  progress,
}: {
  scope: Scope;
  readKey: string;
  progress: Parameters<typeof readChecklist>[1];
}) {
  // New progress of the same mission asks for its results again.
  const state = useLoad(readKey, () => readChecklist(scope, progress), progress);
  const t = useTexts(cockpitScreenTexts);
  return (
    <Load state={state} label={t.loading.checks}>
      {(found) => <AcceptanceChecklist
          data={found}
          champion={progress.mission.champion_candidate_id}
          ruledOut={progress.championRuledOut}
        />}
    </Load>
  );
}

export function Cockpit({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const [chosen, setChosen] = useState("");
  const t = useTexts(cockpitScreenTexts);
  const { when, designVersion } = useWords();
  const { missionPhase } = useCodes();
  const opening = useLoad(`${scope.workspace} ${scenarioId}`, () => openCockpit(scope));
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <p>
        <NotProduction />
      </p>
      <p>{t.sandboxIntro}</p>
      <Load state={opening} label={t.missions}>
        {({ missions, owner }) => {
          if (missions.length === 0) {
            return <p>{t.noMission}</p>;
          }
          const mission = missions.length === 1 ? missions[0] : missions.find((item) => item.mission_id === chosen);
          return (
            <>
              {missions.length > 1 ? (
                <Choice
                  label={t.missionChoice}
                  value={chosen}
                  options={missions.map((item) => [
                    item.mission_id,
                    t.missionOption(when(item.created_at), missionPhase(item).toLowerCase(), designVersion(item.blueprint_version)),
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
                  what={t.noControls}
                  why={t.noWorkItem}
                />
              )}
            </>
          );
        }}
      </Load>
    </ScreenFrame>
  );
}
