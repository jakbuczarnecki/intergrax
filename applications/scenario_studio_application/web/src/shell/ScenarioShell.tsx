import { useParams } from "react-router";
import { NotBuilt, NotFound } from "../screens/NotBuilt";
import { ScenarioProvider, useScenario } from "../screens/common-c/scenario";
import { stateWords } from "../screens/common-c/words";
import { SCREENS_C } from "./screensC";
import { StateChip, Stepper } from "./Stepper";
import { findStep } from "./steps";

function RightRail({ version }: { version: string | undefined }) {
  return (
    <aside className="right-rail" aria-label="Context">
      <h2>Why?</h2>
      <p className="muted">Explanations are not built yet.</p>
      <h2>Validation issues</h2>
      <p className="muted">Nothing is loaded.</p>
      <h2>Evidence</h2>
      <p className="muted">Nothing is loaded.</p>
      <h2>Version</h2>
      <p className="muted">{version ? `The link names version ${version}.` : "The link names no version."}</p>
    </aside>
  );
}

function State() {
  const { data } = useScenario();
  return <StateChip {...(data?.summary ? { state: stateWords(data.summary.state) } : {})} />;
}

export function ScenarioShell() {
  const { scenarioId = "", step: slug, version } = useParams();
  const step = findStep(slug);
  if (!step) {
    return <NotFound />;
  }
  const Screen = SCREENS_C[step.slug];
  return (
    <ScenarioProvider key={scenarioId} scenarioId={scenarioId}>
      <div className="scenario-shell">
        <div className="scenario-head">
          <p>
            Scenario <code>{scenarioId}</code> <State />
          </p>
          <Stepper scenarioId={scenarioId} />
        </div>
        <div>{Screen ? <Screen key={step.slug} /> : <NotBuilt name={step.label} />}</div>
        <RightRail version={version} />
      </div>
    </ScenarioProvider>
  );
}
