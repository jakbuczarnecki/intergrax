import { useParams } from "react-router";
import { NotBuilt, NotFound } from "../screens/NotBuilt";
import { ScenarioProvider, useScenario } from "../screens/common-c/scenario";
import { STEP_SCREENS_D } from "../screens/routesD";
import { SCREENS_C } from "./screensC";
import { RightRail } from "./RightRail";
import { ScenarioName, ScenarioState } from "./ScenarioState";
import { Stepper } from "./Stepper";
import { findStep } from "./steps";
import { StepsProvider, useSteps } from "./useSteps";

/** The stepper with the statuses the service gave. */
function Steps() {
  const { data: scenario, scenarioId } = useScenario();
  const { data, error } = useSteps();
  const missing = scenario !== undefined && scenario.summary === null;
  return (
    <Stepper
      scenarioId={scenarioId}
      {...(data ? { statuses: Object.fromEntries(data.steps.map((step) => [step.step_id, step.status])) } : {})}
      failed={Boolean(error) || missing}
    />
  );
}

export function ScenarioShell() {
  const { scenarioId = "", step: slug, version } = useParams();
  const step = findStep(slug);
  if (!step) {
    return <NotFound />;
  }
  const Screen = SCREENS_C[step.slug];
  const LaterScreen = STEP_SCREENS_D[step.slug];
  return (
    <ScenarioProvider key={scenarioId} scenarioId={scenarioId}>
      <StepsProvider step={step.slug}>
        <div className="scenario-shell">
          <div className="scenario-head">
            <p>
              Scenario <ScenarioName /> <ScenarioState />
            </p>
            <Steps />
          </div>
          <div>
            {Screen ? (
              <Screen key={step.slug} />
            ) : LaterScreen ? (
              <LaterScreen key={step.slug} scenarioId={scenarioId} />
            ) : (
              <NotBuilt name={step.label} />
            )}
          </div>
          <RightRail slug={step.slug} version={version} />
        </div>
      </StepsProvider>
    </ScenarioProvider>
  );
}
