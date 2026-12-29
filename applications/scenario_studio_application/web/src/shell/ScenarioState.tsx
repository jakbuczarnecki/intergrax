// The one display of a scenario's lifecycle state, read from the server's summary.
import { useScenario } from "../screens/common-c/scenario";
import { stateWords } from "../screens/common-c/words";
import { StateChip } from "./Stepper";

/** The scenario's title; its ID is a detail, and stands alone only until the title is known. */
export function ScenarioName() {
  const { data, scenarioId } = useScenario();
  const title = data?.summary?.title;
  return title ? (
    <>
      <strong className="user-text">{title}</strong> <span className="muted">(ID {scenarioId})</span>
    </>
  ) : (
    <>
      <code>{scenarioId}</code>
      {data?.summary ? <span className="muted"> (no title yet)</span> : null}
    </>
  );
}

export function ScenarioState() {
  const { data } = useScenario();
  return <StateChip {...(data?.summary ? { state: stateWords(data.summary.state) } : {})} />;
}
