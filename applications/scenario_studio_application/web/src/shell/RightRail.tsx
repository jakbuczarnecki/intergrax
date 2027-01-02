// The right rail of UX section 2: why the step is where it is, what to correct, its evidence and its version.
import { Button } from "../components/Button";
import { ErrorPanel } from "../screens/shared/ErrorPanel";
import { StatusChip } from "../components/StatusChip";
import { useScenario } from "../screens/shared/scenario";
import { when } from "../screens/shared/words";
import { Tech } from "../screens/shared/parts";
import { OpenRecord } from "../screens/shared/record";
import { StepStatusChip } from "../screens/shared/ScenarioState";
import type { StepSlug } from "../screens/shared/steps";
import { useSteps, type StepView } from "./useSteps";
import { issueText, serverText } from "../screens/shared/serverCodes";
import { OldContent } from "../screens/shared/parts";

const ISSUES_IN_VIEW = 5;

export function RightRail({ slug, version }: { slug: StepSlug; version: string | undefined }) {
  const { data: scenario } = useScenario();
  const { data, error, stale, reload } = useSteps();
  const step = data?.steps.find((item) => item.step_id === slug);
  return (
    <aside className="right-rail" aria-label="Context">
      {error ? (
        <>
          <ErrorPanel error={error} />
          <Button onClick={reload}>Read the steps again</Button>
        </>
      ) : null}
      {step && stale ? <OldContent label="the explanation of this step" error={error} /> : null}
      {step ? (
        <Context step={step} />
      ) : (
        <>
          <h2>Why?</h2>
          <p className="muted">
            {scenario && !scenario.summary
              ? "This workspace has no scenario with this ID."
              : error
                ? "The explanation of this step could not be read."
                : "The explanation of this step is not loaded yet."}
          </p>
        </>
      )}
      <h2>Version</h2>
      {step ? (
        <p>{step.record_ref ? `Version ${step.record_ref.version} is current.` : "Nothing is stored for this step yet."}</p>
      ) : null}
      {version ? <p>The link names version {version}.</p> : null}
    </aside>
  );
}

function Context({ step }: { step: StepView }) {
  const { scenarioId } = useScenario();
  return (
    <>
      <h2>Why?</h2>
      <p>{serverText(step.purpose)}</p>
      <p>
        {step.status ? <StepStatusChip status={step.status} /> : <StatusChip tone="neutral" label="Status not known" />}
      </p>
      {step.reason ? <p>{serverText(step.reason)}</p> : null}
      {step.since ? <p>Since {when(step.since)}.</p> : null}
      <h3>Needed to go on</h3>
      <p>{serverText(step.needed)}</p>
      <h2>Validation issues</h2>
      <Issues issues={step.issues} />
      <h2>Evidence</h2>
      {step.evidence.length === 0 ? (
        <p className="muted">No evidence is stored for this step.</p>
      ) : (
        <ul>
          {step.evidence.map((item) => {
            const target = item.artifact_ref ?? item.evidence_ref;
            return (
              <li key={target ? JSON.stringify(target) : item.name}>
                {target ? <OpenRecord scenarioId={scenarioId} target={target} name={item.name} /> : item.name}
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}

function Issues({ issues }: { issues: StepView["issues"] }) {
  if (issues.length === 0) {
    return <p className="muted">No issue is recorded for this step.</p>;
  }
  const list = (
    <ul>
      {issues.map((issue, index) => (
        <li key={index} className="user-text">
          {issueText(issue.message)}
        </li>
      ))}
    </ul>
  );
  const coded = issues.filter((issue) => issue.code);
  return (
    <>
      {issues.length > ISSUES_IN_VIEW ? (
        <details>
          <summary>{issues.length} issues</summary>
          {list}
        </details>
      ) : (
        list
      )}
      {coded.length === 0 ? null : (
        <Tech>
          <ul>
            {coded.map((issue, index) => (
              <li key={index}>
                <code>{issue.code}</code> {issue.pointer ? <code>{issue.pointer}</code> : null}
              </li>
            ))}
          </ul>
        </Tech>
      )}
    </>
  );
}
