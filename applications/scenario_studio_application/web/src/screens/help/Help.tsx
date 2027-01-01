// The Help page: the same step texts the right rail shows, from the same operation.
import { useCallback } from "react";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { useSession } from "../../auth/session";
import { Button } from "../../components/Button";
import { ErrorPanel } from "../../components/ErrorPanel";
import { LoadingState } from "../../components/states";
import { StepStatusChip } from "../shared/ScenarioState";
import type { StepStatus } from "../shared/steps";
import { NeedsWorkspace } from "../shared/parts";
import { useLatest } from "../shared/hooks";
import type { Schemas } from "../shared/api";
import { OldContent } from "../shared/parts";

const MEANING: [StepStatus, string][] = [
  ["not_started", "Nothing is stored for the step yet."],
  ["in_progress", "The step was begun and is not finished."],
  ["done", "What the step needs is stored and fits the current version."],
  ["blocked", "The step cannot go on until something is corrected. The step says what."],
  ["invalidated", "The step was finished for an earlier version. It has to be repeated for the current one."],
];

export function Help() {
  const { client, workspace } = useSession();
  const load = useCallback(async (): Promise<Schemas["StepListView"]> => {
    const { record } = await client.call("read_steps", { workspace_id: workspace, scenario_id: null }, { workspace });
    return record;
  }, [client, workspace]);
  const { data, error, stale, reload } = useLatest(workspace ? load : undefined);

  return (
    <section aria-label="Help">
      <h1>Help</h1>
      <p>
        A scenario goes through eleven steps, from a business problem to a tested package. Every step can be opened and
        read at any time. In a scenario, the panel beside a step says why it is where it is.
      </p>
      <h2>The steps</h2>
      {error ? (
        <>
          <ErrorPanel error={error} />
          <Button onClick={reload}>Try again</Button>
        </>
      ) : null}
      {data && stale ? <OldContent label="the steps" error={error} /> : null}
      {!workspace ? (
        <NeedsWorkspace />
      ) : data ? (
        <ol>
          {data.steps.map((step) => (
            <li key={step.step_id}>
              <h3>{step.title}</h3>
              <p>{step.purpose}</p>
              <p>Needed to go on: {step.needed}</p>
            </li>
          ))}
        </ol>
      ) : error ? null : (
        <LoadingState label="the steps" />
      )}
      <h2>What the status of a step means</h2>
      <DescriptionList>
        {MEANING.map(([status, text]) => (
          <div key={status}>
            <Term name={<StepStatusChip status={status} />}>{text}</Term>
          </div>
        ))}
      </DescriptionList>
      <h2>About</h2>
      <p>
        Scenario Studio. {data ? `Version of the interface to the service: ${data.api_version}.` : null} Everything here
        runs in the sandbox only; nothing reaches production.
      </p>
    </section>
  );
}
