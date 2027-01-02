import { shellTexts } from "../language/catalog/shell";
import { useTexts } from "../language/context";
import { useParams } from "react-router";
import { NotBuilt, NotFound } from "../screens/NotBuilt";
import { ScenarioProvider, useScenario } from "../screens/shared/scenario";
import { STEP_SCREENS_D } from "./screensD";
import { SCREENS_C } from "./screensC";
import { RightRail } from "./RightRail";
import { ScenarioName, ScenarioState } from "../screens/shared/ScenarioState";
import { Stepper } from "./Stepper";
import { findStep } from "../screens/shared/steps";
import { StepsProvider, useSteps } from "./useSteps";
import { OldContent } from "../screens/shared/parts";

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
      error={error}
    />
  );
}

/** The title and state in the head stay after a failed read; this says that they are old. */
function OldScenario() {
  const t = useTexts(shellTexts);
  const { data, error, stale } = useScenario();
  return data && stale ? <OldContent label={t.theScenario} error={error} /> : null;
}

export function ScenarioShell() {
  const { scenarioId = "", step: slug, version } = useParams();
  const t = useTexts(shellTexts);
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
              {t.scenario} <ScenarioName /> <ScenarioState />
            </p>
            <OldScenario />
            <Steps />
          </div>
          <div>
            {Screen ? (
              <Screen key={step.slug} />
            ) : LaterScreen ? (
              <LaterScreen key={step.slug} scenarioId={scenarioId} />
            ) : (
              <NotBuilt name={t.step[step.slug]} />
            )}
          </div>
          <RightRail slug={step.slug} version={version} />
        </div>
      </StepsProvider>
    </ScenarioProvider>
  );
}
