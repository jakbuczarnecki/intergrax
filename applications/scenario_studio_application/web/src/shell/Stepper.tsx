import { NavLink } from "react-router";
import { StatusChip, type Tone } from "../components/StatusChip";
import { STEPS, stepPath, type StepSlug, type StepStatus } from "./steps";

const STATUS: Record<StepStatus, { tone: Tone; label: string }> = {
  not_started: { tone: "neutral", label: "Not started" },
  in_progress: { tone: "info", label: "In progress" },
  done: { tone: "ok", label: "Done" },
  blocked: { tone: "danger", label: "Blocked" },
  invalidated: { tone: "warning", label: "Invalidated" },
};

/** Every step is readable; a status is shown only when the service gave one. */
export function Stepper({ scenarioId, statuses }: { scenarioId: string; statuses?: Partial<Record<StepSlug, StepStatus>> }) {
  return (
    <nav aria-label="Lifecycle steps">
      <ol className="stepper">
        {STEPS.map((step) => {
          const status = statuses?.[step.slug];
          return (
            <li key={step.slug}>
              <NavLink to={stepPath(scenarioId, step.slug)}>{step.label}</NavLink>
              {status ? <StatusChip {...STATUS[status]} /> : null}
            </li>
          );
        })}
      </ol>
      {statuses ? null : <p className="muted">Step statuses are not loaded.</p>}
    </nav>
  );
}

/** The lifecycle state of the scenario, separate from the steps: they are not one to one. */
export function StateChip({ state }: { state?: string }) {
  return <StatusChip tone={state ? "info" : "neutral"} label={`State: ${state ?? "not loaded"}`} />;
}
