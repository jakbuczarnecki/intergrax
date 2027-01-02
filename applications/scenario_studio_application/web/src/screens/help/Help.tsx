// The Help page: the same step texts the right rail shows, from the same operation.
import { helpTexts } from "../../language/catalog/home";
import { useTexts } from "../../language/context";
import { useCallback } from "react";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { useSession } from "../../auth/session";
import { Button } from "../../components/Button";
import { ErrorPanel } from "../shared/ErrorPanel";
import { LoadingState } from "../../components/states";
import { StepStatusChip } from "../shared/ScenarioState";
import type { StepStatus } from "../shared/steps";
import { NeedsWorkspace } from "../shared/parts";
import { useLatest } from "../shared/hooks";
import type { Schemas } from "../shared/api";
import { OldContent } from "../shared/parts";
import { ServiceSentence } from "../shared/ServiceSentence";
import { shellTexts } from "../../language/catalog/shell";

const MEANING: StepStatus[] = ["not_started", "in_progress", "done", "blocked", "invalidated"];

export function Help() {
  const t = useTexts(helpTexts);
  const { step: stepNames } = useTexts(shellTexts);
  const { client, workspace } = useSession();
  const load = useCallback(async (): Promise<Schemas["StepListView"]> => {
    const { record } = await client.call("read_steps", { workspace_id: workspace, scenario_id: null }, { workspace });
    return record;
  }, [client, workspace]);
  const { data, error, stale, reload } = useLatest(workspace ? load : undefined);

  return (
    <section aria-label={t.heading}>
      <h1>{t.heading}</h1>
      <p>{t.intro}</p>
      <h2>{t.steps}</h2>
      {error ? (
        <>
          <ErrorPanel error={error} />
          <Button onClick={reload}>{t.tryAgain}</Button>
        </>
      ) : null}
      {data && stale ? <OldContent label={t.theSteps} error={error} /> : null}
      {!workspace ? (
        <NeedsWorkspace />
      ) : data ? (
        <ol>
          {data.steps.map((step) => (
            <li key={step.step_id}>
              <h3>{stepNames[step.step_id]}</h3>
              <p>
                <ServiceSentence message={step.purpose} />
              </p>
              <p>
                {t.needed("")}
                <ServiceSentence message={step.needed} />
              </p>
            </li>
          ))}
        </ol>
      ) : error ? null : (
        <LoadingState label={t.theSteps} />
      )}
      <h2>{t.statusHeading}</h2>
      <DescriptionList>
        {MEANING.map((status) => (
          <div key={status}>
            <Term name={<StepStatusChip status={status} />}>{t.meaning[status]}</Term>
          </div>
        ))}
      </DescriptionList>
      <h2>{t.about}</h2>
      <p>
        {t.product} {data ? t.interfaceVersion(data.api_version) : null} {t.sandbox}
      </p>
    </section>
  );
}
