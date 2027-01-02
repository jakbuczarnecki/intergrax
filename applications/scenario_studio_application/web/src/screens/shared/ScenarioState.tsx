// The one display of a scenario's lifecycle state and of the status of a step, both read from the server.
import { sharedTexts } from "../../language/catalog/shared";
import { useTexts } from "../../language/context";
import { StatusChip, type Tone } from "../../components/StatusChip";
import { useScenario } from "./scenario";
import type { StepStatus } from "./steps";
import { useWords } from "./words";

const TONE: Record<StepStatus, Tone> = {
  not_started: "neutral",
  in_progress: "info",
  done: "ok",
  blocked: "danger",
  invalidated: "warning",
};

export function StepStatusChip({ status }: { status: StepStatus }) {
  const t = useTexts(sharedTexts);
  return <StatusChip tone={TONE[status]} label={t.status[status]} />;
}

/** The scenario's title; its ID is a detail, and stands alone only until the title is known. */
export function ScenarioName() {
  const t = useTexts(sharedTexts);
  const { data, scenarioId } = useScenario();
  const title = data?.summary?.title;
  return title ? (
    <>
      <strong className="user-text">{title}</strong> <span className="muted">{t.idOf(scenarioId)}</span>
    </>
  ) : (
    <>
      <code>{scenarioId}</code>
      {data?.summary ? <span className="muted"> {t.noTitleYet}</span> : null}
    </>
  );
}

/** The lifecycle state of the scenario, separate from the steps: they are not one to one. */
function StateChip({ state }: { state?: string }) {
  const t = useTexts(sharedTexts);
  return <StatusChip tone={state ? "info" : "neutral"} label={t.state(state ?? t.stateNotLoaded)} />;
}

export function ScenarioState() {
  const { data } = useScenario();
  const { stateWords } = useWords();
  return <StateChip {...(data?.summary ? { state: stateWords(data.summary.state) } : {})} />;
}
