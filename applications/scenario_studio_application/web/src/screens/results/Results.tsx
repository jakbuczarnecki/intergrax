// Results of one scenario that others use: publishing, withdrawing and the receipts of both sides.
import { useState } from "react";
import { Table } from "../../components/Table";
import { resultsTexts } from "../../language/catalog/screens/results";
import { useTexts } from "../../language/context";
import type { Schemas } from "../shared/api";
import { base64 } from "../shared/files";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Code, Load, NeedsWorkspace, ScreenFrame } from "../shared/parts";
import type { Door } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import { ScreenIntro } from "../shared/ScreenIntro";
import { Lookup } from "./Lookup";
import { Publish, type Publication } from "./Publish";

export function Results({ scenarioId }: { scenarioId: string }) {
  const t = useTexts(resultsTexts);
  const { door } = useScenario();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <ScreenIntro question={t.question} next={t.next} />
      {door.workspace ? <Loaded door={door} scenarioId={scenarioId} /> : <NeedsWorkspace />}
    </ScreenFrame>
  );
}

async function readReceipts(door: Door, scenarioId: string): Promise<Schemas["ResultReceipt"][]> {
  const found: Schemas["ResultReceipt"][] = [];
  let after: string | null = null;
  do {
    const { record }: { record: Schemas["ReceiptPageView"] } = await door.client.call(
      "handover_receipts",
      { workspace_id: door.workspace, scenario_id: scenarioId, after_artifact_id: after, limit: 50 },
      { workspace: door.workspace },
    );
    found.push(...record.receipts);
    after = record.next_after_artifact_id;
  } while (after);
  return found;
}

function Loaded({ door, scenarioId }: { door: Door; scenarioId: string }) {
  const t = useTexts(resultsTexts);
  const action = useAction();
  const [turn, setTurn] = useState(0);
  const receipts = useLoad(`receipts:${door.workspace}:${scenarioId}`, () => readReceipts(door, scenarioId), turn);
  const reload = () => setTurn((value) => value + 1);
  const { client, workspace } = door;

  const publish = ({ file, ...item }: Publication) =>
    action.run(async () => {
      const { record } = await client.call(
        "handover_publish",
        {
          workspace_id: workspace,
          scenario_id: scenarioId,
          ...item,
          content_base64: await base64(file),
          media_type: file.type || "application/octet-stream",
          evidence: [],
          run_id: null,
          proof_level: null,
        },
        { workspace },
      );
      reload();
      return t.publish.done((record as Schemas["ScenarioResult"]).version);
    });

  return (
    <>
      <ActionFeedback action={action} banner />
      <Publish scenarioId={scenarioId} onPublish={publish} />
      <Lookup door={door} scenarioId={scenarioId} action={action} onChanged={reload} />
      <section aria-label={t.receipts.title} className="panel">
        <h2>{t.receipts.title}</h2>
        <Load state={receipts} label={t.theRecords}>
          {(rows) => <Receipts rows={rows} />}
        </Load>
      </section>
    </>
  );
}

function Receipts({ rows }: { rows: Schemas["ResultReceipt"][] }) {
  const t = useTexts(resultsTexts).receipts;
  return (
    <Table
      caption={t.title}
      emptyText={t.empty}
      rows={rows}
      rowKey={(item) => item.artifact_id}
      columns={[
        { header: t.columns.from, cell: (item) => <code>{item.source_scenario_id}</code> },
        { header: t.columns.to, cell: (item) => <code>{item.scenario_id}</code> },
        { header: t.columns.result, cell: (item) => `${item.output_id} ${item.result_key}` },
        { header: t.columns.outcome, cell: (item) => <Code value={item.outcome} /> },
        { header: t.columns.reason, cell: (item) => item.reason ?? t.none },
        {
          header: t.columns.steps,
          cell: (item) => item.steps.map((step) => `${step.run_id} ${step.step_id}`).join("; ") || t.none,
        },
      ]}
    />
  );
}
