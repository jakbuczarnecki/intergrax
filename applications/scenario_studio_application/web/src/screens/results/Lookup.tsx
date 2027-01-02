// Looking up one published result and withdrawing it.
import { useState } from "react";
import { Button } from "../../components/Button";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { Digest } from "../../components/Digest";
import { Table } from "../../components/Table";
import { TextField } from "../../components/TextField";
import { resultsTexts } from "../../language/catalog/screens/results";
import { useTexts } from "../../language/context";
import { notFound, type Schemas } from "../shared/api";
import { ConfirmAction } from "../shared/ConfirmAction";
import type { useAction } from "../shared/hooks";
import { Code } from "../shared/parts";
import type { Door } from "../shared/reads";

interface Props {
  door: Door;
  scenarioId: string;
  action: ReturnType<typeof useAction>;
  onChanged: () => void;
}

interface Asked {
  output_id: string;
  result_key: string;
}

export function Lookup({ door, scenarioId, action, onChanged }: Props) {
  const t = useTexts(resultsTexts);
  const [output, setOutput] = useState("");
  const [key, setKey] = useState("");
  const [result, setResult] = useState<Schemas["ScenarioResult"]>();
  const [reached, setReached] = useState<Schemas["WithdrawalView"]>();
  const { client, workspace } = door;
  const where = { workspace_id: workspace, scenario_id: scenarioId };

  const read = async (asked: Asked) => {
    const { record } = await client.call("handover_read_result", { ...where, ...asked }, { workspace });
    setResult(record);
  };

  const find = () =>
    action.run(async () => {
      setResult(undefined);
      setReached(undefined);
      try {
        await read({ output_id: output.trim(), result_key: key.trim() });
      } catch (error) {
        if (notFound(error)) {
          return { blocked: t.find.none };
        }
        throw error;
      }
      return "";
    });

  const withdraw = ({ output_id, result_key }: Asked, reason: string) =>
    action.run(async () => {
      const asked = { output_id, result_key };
      const { record } = await client.call("handover_withdraw", { ...where, ...asked, reason }, { workspace });
      setReached(record);
      await read(asked);
      onChanged();
      return t.withdraw.done;
    });

  return (
    <section aria-label={t.find.title} className="panel">
      <h2>{t.find.title}</h2>
      <TextField label={t.publish.output} value={output} onChange={setOutput} />
      <TextField label={t.publish.key} value={key} onChange={setKey} />
      <p>
        <Button disabledReason={output.trim() && key.trim() ? undefined : t.find.missing} onClick={find}>
          {t.find.button}
        </Button>
      </p>
      {result ? <Found result={result} onWithdraw={(reason) => withdraw(result, reason)} /> : null}
      {reached ? <Reached view={reached} /> : null}
    </section>
  );
}

function Found({ result, onWithdraw }: { result: Schemas["ScenarioResult"]; onWithdraw: (reason: string) => void }) {
  const t = useTexts(resultsTexts);
  const [reason, setReason] = useState("");
  return (
    <>
      <h3>{t.find.found(result.version)}</h3>
      <DescriptionList>
        <Term name={t.find.state}>
          <Code value={result.state} />
        </Term>
        <Term name={t.find.digest}>
          <Digest value={result.content_digest} />
        </Term>
        <Term name={t.find.type}>{result.media_type}</Term>
        <Term name={t.find.origin}>
          <Code value={result.data_origin} />
        </Term>
        <Term name={t.find.simulated}>{result.simulated ? t.find.yes : t.find.no}</Term>
        <Term name={t.find.proof}>
          {result.proof_level ? <Code value={result.proof_level} /> : t.find.notStated}
        </Term>
        {result.withdrawal_reason ? <Term name={t.find.reason}>{result.withdrawal_reason}</Term> : null}
      </DescriptionList>
      <p>{t.find.content}</p>
      {result.state === "PUBLISHED" ? (
        <>
          <TextField label={t.withdraw.reason} value={reason} maxLength={2000} onChange={setReason} />
          <ConfirmAction
            label={t.withdraw.button}
            authority="L2"
            title={t.withdraw.title}
            confirm={t.withdraw.button}
            disabledReason={reason.trim() ? undefined : t.withdraw.reasonMissing}
            onConfirm={() => onWithdraw(reason.trim())}
          >
            <p>{t.withdraw.text}</p>
          </ConfirmAction>
        </>
      ) : null}
    </>
  );
}

function Reached({ view }: { view: Schemas["WithdrawalView"] }) {
  const t = useTexts(resultsTexts).withdraw;
  return (
    <Table
      caption={t.reached}
      emptyText={t.reachedNone}
      rows={view.dependents}
      rowKey={(item) => item.scenario_id}
      columns={[
        { header: t.reached, cell: (item) => <code>{item.scenario_id}</code> },
        { header: t.steps, cell: (item) => item.steps.map((step) => `${step.run_id} ${step.step_id}`).join("; ") },
        { header: t.effects, cell: (item) => item.recorded_effects.join("; ") || t.noEffect },
      ]}
    />
  );
}
