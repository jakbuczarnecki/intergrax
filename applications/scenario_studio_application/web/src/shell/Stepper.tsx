import { NavLink } from "react-router";
import { StatusChip } from "../components/StatusChip";
import { StepStatusChip } from "../screens/shared/ScenarioState";
import { STEPS, stepPath, type StepSlug, type StepStatus } from "../screens/shared/steps";
import type { SfxError } from "../api/errors";
import { OldContent } from "../screens/shared/parts";

interface StepperProps {
  scenarioId: string;
  /** `null` for a step: the service could not say. */
  statuses?: Partial<Record<StepSlug, StepStatus | null>>;
  failed?: boolean;
  /** Why the statuses shown are old, when a later read of them failed. */
  error?: SfxError | undefined;
}

/** Every step is readable; a status is shown only when the service gave one. */
export function Stepper({ scenarioId, statuses, failed = false, error }: StepperProps) {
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
      {statuses && failed ? <OldContent label="the step statuses" error={error} /> : null}
      {statuses ? null : <p className="muted">{failed ? "Step statuses could not be read." : "Step statuses are not loaded yet."}</p>}
    </nav>
  );
}
