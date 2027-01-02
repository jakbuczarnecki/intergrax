// A declared reuse that waits: the exact version is read on request and a person approves that version.
import { useState } from "react";
import { Button } from "../../components/Button";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { registerTexts } from "../../language/catalog/screens/register";
import { useTexts } from "../../language/context";
import type { Schemas } from "../shared/api";
import { versionRef } from "../shared/authoring";
import { useAction } from "../shared/hooks";
import { ActionFeedback, Code } from "../shared/parts";
import type { Door } from "../shared/reads";
import { VersionApproval } from "../shared/VersionApproval";

interface Props {
  door: Door;
  scenarioId: string;
  systemId: string;
  sourceScenarioId: string;
  onApproved: () => void;
}

export function UseApproval({ door, scenarioId, systemId, sourceScenarioId, onApproved }: Props) {
  const t = useTexts(registerTexts);
  const action = useAction();
  const [view, setView] = useState<Schemas["IntegrationUseView"]>();
  const { client, workspace } = door;

  const open = () =>
    action.run(async () => {
      const { record } = await client.call(
        "register_read_use",
        { workspace_id: workspace, scenario_id: scenarioId, system_id: systemId, source_scenario_id: sourceScenarioId },
        { workspace },
      );
      setView(record);
      return "";
    });

  return (
    <>
      <ActionFeedback action={action} />
      {view ? (
        <section aria-label={`${t.review.title}: ${systemId}`}>
          <h4>
            {t.review.title}: <code>{systemId}</code>
          </h4>
          <p>{t.review.rule}</p>
          <DescriptionList>
            <Term name={t.operations}>{view.use.operation_ids.join(", ")}</Term>
            <Term name={t.review.data}>
              <Code value={view.use.data_origin} />
            </Term>
            <Term name={t.connection}>
              <code>{view.use.connection_ref}</code>
            </Term>
            <Term name={t.review.version}>{view.use.configuration_version}</Term>
          </DescriptionList>
          <VersionApproval
            version={view.use.version}
            digest={view.use.canonical_digest}
            draftKey={view.use.artifact_id}
            action={action}
            approve={async (reason) => {
              await client.call(
                "register_approve_use",
                {
                  workspace_id: workspace,
                  scenario_id: scenarioId,
                  use_ref: versionRef(view.use),
                  reviewed_digest: view.use.canonical_digest,
                  reason,
                },
                { workspace },
              );
              onApproved();
              return t.review.done;
            }}
          />
        </section>
      ) : (
        <p>
          <Button onClick={open}>
            {t.review.open}: {systemId}
          </Button>
        </p>
      )}
    </>
  );
}
