// Monitoring of one scenario: the limits of its deployed versions, the measurements, alerts and replays.
import { EmptyState } from "../../components/states";
import { monitoringTexts } from "../../language/catalog/screens/monitoring";
import { useTexts } from "../../language/context";
import { idPart, latestOfKind, ofKind, type Artifact } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Load, NeedsWorkspace, ScreenFrame } from "../shared/parts";
import { useScenario } from "../shared/scenario";
import { ScreenIntro } from "../shared/ScreenIntro";
import { BackTests, type BackTest } from "./BackTests";
import { Deployed, type Alert, type Evaluation, type IndicatorPlan } from "./Deployed";
import type { Plan } from "./limits";

const KINDS = ["indicator-plan", "production-evaluation", "production-alert", "back-test"];

export function Monitoring({ scenarioId }: { scenarioId: string }) {
  const t = useTexts(monitoringTexts);
  const { door } = useScenario();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <ScreenIntro question={t.question} next={t.next} />
      <p>
        <strong>{t.laboratory}</strong>
      </p>
      {door.workspace ? <Loaded /> : <NeedsWorkspace />}
    </ScreenFrame>
  );
}

function Loaded() {
  const t = useTexts(monitoringTexts);
  const scenario = useScenario();
  const action = useAction();
  return (
    <>
      <ActionFeedback action={action} banner />
      <Load state={scenario} label={t.theRecords}>
        {({ summary, artifacts }) =>
          summary ? (
            <Records artifacts={artifacts} workItemId={summary.work_item_id} action={action} />
          ) : (
            <p>{t.unknownScenario}</p>
          )
        }
      </Load>
    </>
  );
}

interface Props {
  artifacts: Artifact[];
  workItemId: string;
  action: ReturnType<typeof useAction>;
}

function Records({ artifacts, workItemId, action }: Props) {
  const t = useTexts(monitoringTexts);
  const { door, scenarioId, reload } = useScenario();
  const { client, workspace } = door;
  const scope = { client, workspace, scenarioId };
  const versions = KINDS.flatMap((kind) => ofKind(artifacts, kind))
    .map((item) => `${item.artifact_id}@${item.latest_version}`)
    .join(",");
  const records = useLoad(`monitoring:${workspace}:${scenarioId}:${versions}`, async () => ({
    plans: await latestOfKind<IndicatorPlan>(scope, artifacts, "indicator-plan"),
    evaluations: await latestOfKind<Evaluation>(scope, artifacts, "production-evaluation"),
    alerts: await latestOfKind<Alert>(scope, artifacts, "production-alert"),
    replays: await latestOfKind<BackTest>(scope, artifacts, "back-test"),
  }));
  const ids = ofKind(artifacts, "deployment-record").map((item) => idPart(item.artifact_id));

  const declare = (deploymentId: string, plan: Plan, recorded: () => void) =>
    action.run(async () => {
      const { record } = await client.call(
        "declare_indicator_plan",
        {
          workspace_id: workspace,
          scenario_id: scenarioId,
          work_item_id: workItemId,
          deployment_id: deploymentId,
          ...plan,
        },
        { workspace },
      );
      recorded();
      reload();
      return t.form.done((record as IndicatorPlan).version);
    });

  return (
    <Load state={records} label={t.theRecords}>
      {({ plans, evaluations, alerts, replays }) => (
        <>
          {ids.length === 0 ? (
            <EmptyState title={t.emptyTitle}>
              <p>{t.emptyText}</p>
            </EmptyState>
          ) : null}
          {ids.map((id) => (
            <Deployed
              key={id}
              deploymentId={id}
              plan={plans.find((item) => item.deployment_id === id)}
              evaluation={evaluations.find((item) => item.deployment_id === id)}
              alerts={alerts.filter((item) => item.deployment_id === id)}
              onDeclare={(plan, recorded) => declare(id, plan, recorded)}
            />
          ))}
          <BackTests records={replays} />
        </>
      )}
    </Load>
  );
}
