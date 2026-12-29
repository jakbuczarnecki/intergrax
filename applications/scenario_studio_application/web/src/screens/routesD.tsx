// The lifecycle steps and views of package D (Build to Improve, dossier, timeline) and the mission cockpit.
import type { ComponentType } from "react";
import { useParams } from "react-router";
import { ScenarioName, ScenarioState } from "../shell/ScenarioState";
import type { StepSlug } from "../shell/steps";
import { ScenarioProvider } from "./common-c/scenario";
import { Approve } from "./approvals/Approve";
import { Build } from "./build-job/Build";
import { Cockpit } from "./cockpit/Cockpit";
import { Dossier } from "./dossier/Dossier";
import { Improve } from "./improve/Improve";
import { Present } from "./present/Present";
import { Run } from "./run/Run";
import { Test } from "./test/Test";
import { Timeline } from "./timeline/Timeline";

export const STEP_SCREENS_D: Partial<Record<StepSlug, ComponentType<{ scenarioId: string }>>> = {
  approve: Approve,
  build: Build,
  test: Test,
  run: Run,
  present: Present,
  improve: Improve,
};

/** Remounted per scenario, so no result of one scenario is shown on another. */
function Scenario({ view: View }: { view: ComponentType<{ scenarioId: string }> }) {
  const { scenarioId = "" } = useParams();
  return (
    <ScenarioProvider key={scenarioId} scenarioId={scenarioId}>
      <p>
        Scenario <ScenarioName /> <ScenarioState />
      </p>
      <View scenarioId={scenarioId} />
    </ScenarioProvider>
  );
}

export const DossierRoute = () => <Scenario view={Dossier} />;
export const TimelineRoute = () => <Scenario view={Timeline} />;
export const CockpitRoute = () => <Scenario view={Cockpit} />;
