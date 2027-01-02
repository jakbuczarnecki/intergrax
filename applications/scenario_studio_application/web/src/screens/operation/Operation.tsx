// What runs of one scenario: the deployed versions, their schedules, and how to stop them.
import { EmptyState } from "../../components/states";
import { operationTexts } from "../../language/catalog/screens/operation";
import { useTexts } from "../../language/context";
import { idPart, latestOfKind, ofKind, type Artifact } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Load, NeedsWorkspace, ScreenFrame } from "../shared/parts";
import { useScenario } from "../shared/scenario";
import { ScreenIntro } from "../shared/ScreenIntro";
import { Deployment, type Schedule } from "./Deployment";
import { hitWords, type Incident } from "./Incidents";

export function Operation({ scenarioId }: { scenarioId: string }) {
  const t = useTexts(operationTexts);
  const { door } = useScenario();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <ScreenIntro question={t.question} next={t.next} />
      <p>
        <strong>{t.syntheticOnly}</strong>
      </p>
      <p className="muted">{t.cannotSchedule}</p>
      {door.workspace ? <Loaded /> : <NeedsWorkspace />}
    </ScreenFrame>
  );
}

function Loaded() {
  const t = useTexts(operationTexts);
  const scenario = useScenario();
  const action = useAction();
  return (
    <>
      <ActionFeedback action={action} banner />
      <Load state={scenario} label={t.theRecords}>
        {({ summary, artifacts }) =>
          summary ? <Deployments artifacts={artifacts} action={action} /> : <p>{t.unknownScenario}</p>
        }
      </Load>
    </>
  );
}

function Deployments({ artifacts, action }: { artifacts: Artifact[]; action: ReturnType<typeof useAction> }) {
  const t = useTexts(operationTexts);
  const { door, scenarioId, reload } = useScenario();
  const { client, workspace } = door;
  const scope = { client, workspace, scenarioId };
  const versions = [...ofKind(artifacts, "diagnosis-schedule"), ...ofKind(artifacts, "incident-record")]
    .map((item) => `${item.artifact_id}@${item.latest_version}`)
    .join(",");
  const records = useLoad(`operation:${workspace}:${scenarioId}:${versions}`, async () => ({
    schedules: await latestOfKind<Schedule>(scope, artifacts, "diagnosis-schedule"),
    incidents: await latestOfKind<Incident>(scope, artifacts, "incident-record"),
  }));
  const ids = ofKind(artifacts, "deployment-record").map((item) => idPart(item.artifact_id));
  if (ids.length === 0) {
    return (
      <EmptyState title={t.emptyTitle}>
        <p>{t.emptyText}</p>
      </EmptyState>
    );
  }

  const halt = (done: string, send: () => Promise<{ record: unknown }>) =>
    action.run(async () => {
      const { record } = await send();
      reload();
      return `${done} ${hitWords(t, (record as Incident).dependents)}`;
    });
  const target = (deploymentId: string) => ({
    workspace_id: workspace,
    scenario_id: scenarioId,
    deployment_id: deploymentId,
  });

  return (
    <Load state={records} label={t.theRecords}>
      {({ schedules, incidents }) =>
        ids.map((id) => (
          <Deployment
            key={id}
            deploymentId={id}
            schedule={schedules.find((item) => item.deployment_id === id)}
            incidents={incidents.filter((item) => item.deployment_id === id)}
            onStop={() => halt(t.stop.done, () => client.call("stop_diagnosis", target(id), { workspace }))}
            onSuspend={(cause) =>
              halt(t.suspend.done, () =>
                client.call("deployment_suspend", { ...target(id), cause_code: cause }, { workspace }),
              )
            }
          />
        ))
      }
    </Load>
  );
}
