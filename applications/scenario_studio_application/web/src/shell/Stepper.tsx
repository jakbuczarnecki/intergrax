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

export function StepStatusChip({ status }: { status: StepStatus }) {
  return <StatusChip {...STATUS[status]} />;
}

interface StepperProps {
  scenarioId: string;
  /** `null` for a step: the service could not say. */
  statuses?: Partial<Record<StepSlug, StepStatus | null>>;
  failed?: boolean;
}

/** Every step is readable; a status is shown only when the service gave one. */
export function Stepper({ scenarioId, statuses, failed = false }: StepperProps) {
  return (
    <nav aria-label="Lifecycle steps">
      <ol className="stepper">
        {STEPS.map((step) => {
          const status = statuses?.[step.slug];
          return (
            <li key={step.slug}>
              <NavLink to={stepPath(scenarioId, step.slug)}>{step.label}</NavLink>
              {status ? (
                <StepStatusChip status={status} />
              ) : status === null ? (
                <StatusChip tone="neutral" label="Not known" />
              ) : null}
            </li>
          );
        })}
      </ol>
      {statuses ? null : <p className="muted">{failed ? "Step statuses could not be read." : "Step statuses are not loaded yet."}</p>}
    </nav>
  );
}

/** The lifecycle state of the scenario, separate from the steps: they are not one to one. */
export function StateChip({ state }: { state?: string }) {
  return <StatusChip tone={state ? "info" : "neutral"} label={`State: ${state ?? "not loaded"}`} />;
}
