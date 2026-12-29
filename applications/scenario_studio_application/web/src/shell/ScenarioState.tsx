// The one display of a scenario's lifecycle state, read from the server's summary.
import { useScenario } from "../screens/common-c/scenario";
import { stateWords } from "../screens/common-c/words";
import { StateChip } from "./Stepper";

export function ScenarioState() {
  const { data } = useScenario();
  return <StateChip {...(data?.summary ? { state: stateWords(data.summary.state) } : {})} />;
}
