import { shellTexts } from "../language/catalog/shell";
import { useTexts } from "../language/context";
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
  const t = useTexts(shellTexts);
  return (
    <nav aria-label={t.stepsNav}>
      <ol className="stepper">
        {STEPS.map((step) => {
          const status = statuses?.[step.slug];
          return (
            <li key={step.slug}>
              <NavLink to={stepPath(scenarioId, step.slug)}>{t.step[step.slug]}</NavLink>
              {status ? (
                <StepStatusChip status={status} />
              ) : status === null ? (
                <StatusChip tone="neutral" label={t.notKnown} />
              ) : null}
            </li>
          );
        })}
      </ol>
      {statuses && failed ? <OldContent label={t.theStatuses} error={error} /> : null}
      {statuses ? null : <p className="muted">{failed ? t.statusesUnread : t.statusesNotLoaded}</p>}
    </nav>
  );
}
