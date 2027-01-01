// The one display of a scenario's lifecycle state and of the status of a step, both read from the server.
import { StatusChip, type Tone } from "../../components/StatusChip";
import { useScenario } from "./scenario";
import type { StepStatus } from "./steps";
import { stateWords } from "./words";

const STATUS: Record<StepStatus, { tone: Tone; label: string }> = {
  not_started: { tone: "neutral", label: "Not started" },
  in_progress: { tone: "info", label: "In progress" },
  done: { tone: "ok", label: "Done" },
  blocked: { tone: "danger", label: "Blocked" },
  invalidated: { tone: "warning", label: "Invalidated" },
};

export function StepStatusChip({ status }: { status: StepStatus }) {
  return <StatusChip {...STATUS[status]} />;
}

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

/** The lifecycle state of the scenario, separate from the steps: they are not one to one. */
function StateChip({ state }: { state?: string }) {
  return <StatusChip tone={state ? "info" : "neutral"} label={`State: ${state ?? "not loaded"}`} />;
}

export function ScenarioState() {
  const { data } = useScenario();
  return <StateChip {...(data?.summary ? { state: stateWords(data.summary.state) } : {})} />;
}
