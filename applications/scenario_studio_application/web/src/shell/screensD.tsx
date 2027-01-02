// The lifecycle steps and views of package D (Build to Improve, dossier, timeline) and the mission cockpit.
import { shellTexts } from "../language/catalog/shell";
import { useTexts } from "../language/context";
import type { ComponentType } from "react";
import { useParams } from "react-router";
import { ScenarioName, ScenarioState } from "../screens/shared/ScenarioState";
import type { StepSlug } from "../screens/shared/steps";
import { ScenarioProvider } from "../screens/shared/scenario";
import { Approve } from "../screens/approvals/Approve";
import { Build } from "../screens/build-job/Build";
import { Cockpit } from "../screens/cockpit/Cockpit";
import { Dossier } from "../screens/dossier/Dossier";
import { Improve } from "../screens/improve/Improve";
import { Measurement } from "../screens/measurement/Measurement";
import { Monitoring } from "../screens/monitoring/Monitoring";
import { Operation } from "../screens/operation/Operation";
import { Path } from "../screens/path/Path";
import { Results } from "../screens/results/Results";
import { Present } from "../screens/present/Present";
import { Proposal } from "../screens/proposal/Proposal";
import { Run } from "../screens/run/Run";
import { Test } from "../screens/test/Test";
import { Timeline } from "../screens/timeline/Timeline";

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
  const t = useTexts(shellTexts);
  const { scenarioId = "" } = useParams();
  return (
    <ScenarioProvider key={scenarioId} scenarioId={scenarioId}>
      <p>
        {t.scenario} <ScenarioName /> <ScenarioState />
      </p>
      <View scenarioId={scenarioId} />
    </ScenarioProvider>
  );
}

export const DossierRoute = () => <Scenario view={Dossier} />;
export const ProposalRoute = () => <Scenario view={Proposal} />;
export const MeasurementRoute = () => <Scenario view={Measurement} />;
export const MonitoringRoute = () => <Scenario view={Monitoring} />;
export const ResultsRoute = () => <Scenario view={Results} />;
export const OperationRoute = () => <Scenario view={Operation} />;
export const PathRoute = () => <Scenario view={Path} />;
export const TimelineRoute = () => <Scenario view={Timeline} />;
export const CockpitRoute = () => <Scenario view={Cockpit} />;
