// One repeated diagnosis after one measured effect: ask for it, see the requests, compare with the earlier result.
import { useState } from "react";
import { useSession } from "../../auth/session";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { SelectField } from "../../components/SelectField";
import { Table } from "../../components/Table";
import { mapTexts } from "../../language/catalog/screens/customerMap";
import { useTexts } from "../../language/context";
import type { Schemas } from "../shared/api";
import { useAction, useLoad } from "../shared/hooks";
import { ActionFeedback, Load } from "../shared/parts";
import { ScreenIntro } from "../shared/ScreenIntro";
import { amountsText, type Result, type Scenario } from "./useCustomerMap";
import { ServiceSentence } from "../shared/ServiceSentence";

type View = Schemas["RediagnosisView"];

interface Props {
  effect: Result;
  scenarios: readonly Scenario[];
  close: () => void;
}

export function Rediagnosis({ effect, scenarios, close }: Props) {
  const t = useTexts(mapTexts).again;
  const ids = [...new Set(scenarios.map((item) => item.scenario_id))];
  const deployments = [
    ...new Set(
      scenarios
        .filter((item) => item.scenario_id === effect.scenario_id)
        .flatMap((item) => item.deployments.map((d) => d.deployment_id)),
    ),
  ];
  const [diagnosis, setDiagnosis] = useState(effect.scenario_id);
  const [deployment, setDeployment] = useState(deployments[0] ?? "");
  return (
    <section aria-label={t.title(effect.scenario_id, effect.artifact_ref.version)}>
      <h2>{t.title(effect.scenario_id, effect.artifact_ref.version)}</h2>
      <SelectField
        label={t.diagnosisScenario}
        value={diagnosis}
        options={ids.map((id) => [id, id] as const)}
        onChange={setDiagnosis}
      />
      {deployments.length ? (
        <SelectField
          label={t.deployment}
          value={deployment}
          options={deployments.map((id) => [id, id] as const)}
          onChange={setDeployment}
        />
      ) : (
        <p className="muted">{t.noDeployment}</p>
      )}
      {/* Keyed: a message or a result of one choice is never shown beside another. */}
      <Requests key={diagnosis} effect={effect} diagnosis={diagnosis} deployment={deployment} />
      <Button onClick={close}>{t.close}</Button>
    </section>
  );
}

function Requests({ effect, diagnosis, deployment }: { effect: Result; diagnosis: string; deployment: string }) {
  const t = useTexts(mapTexts).again;
  const { client, workspace } = useSession();
  const asked = { workspace_id: workspace, effect_ref: effect.artifact_ref, diagnosis_scenario_id: diagnosis };
  const state = useLoad(`rediagnosis ${workspace} ${effect.artifact_ref.canonical_digest} ${diagnosis}`, async () => {
    const call = (after: number | null) =>
      client.call("read_rediagnosis", { ...asked, after_version: after, limit: 50 }, { workspace });
    let { record } = await call(null);
    const history = [...record.history];
    while (record.next_after_version !== null) {
      ({ record } = await call(record.next_after_version));
      history.push(...record.history);
    }
    return { history, comparison: record.comparison };
  });
  const action = useAction();
  const last = state.data?.history.at(-1);
  const comparison = state.data?.comparison;
  const next = comparison
    ? t.nextNone
    : !last
      ? t.nextRequest
      : last.refused_run_id
        ? t.nextRefused
        : t.nextCompare;

  const request = () =>
    action.run(async () => {
      await client.call(
        "request_rediagnosis",
        { ...asked, effect_scenario_id: effect.scenario_id, deployment_id: deployment },
        { workspace },
      );
      state.reload();
      return t.requested;
    });
  const compare = () =>
    action.run(async () => {
      await client.call("compare_rediagnosis", asked, { workspace });
      state.reload();
      return t.compared;
    });

  return (
    <>
      <ScreenIntro question={t.question} next={next} />
      <Load state={state} label={t.what}>
        {(view) => (
          <>
            <Table
              caption={t.history}
              emptyText={t.noHistory}
              rows={view.history}
              rowKey={(row) => `${row.version}`}
              columns={[
                { header: t.attempt, cell: (row) => row.attempt },
                { header: t.asked, cell: (row) => row.earlier_run_id },
                {
                  header: t.outcome,
                  cell: (row) => (row.refused_reason ? `${t.refused}: ${row.refused_reason}` : t.waiting),
                },
              ]}
            />
            {view.comparison ? <Comparison delta={view.comparison} /> : null}
          </>
        )}
      </Load>
      <Button authority="L1" disabledReason={deployment ? undefined : t.noDeployment} onClick={request}>
        {t.request}
      </Button>{" "}
      <Button authority="L1" onClick={compare}>
        {t.compare}
      </Button>
      <ActionFeedback action={action} />
    </>
  );
}

function Comparison({ delta }: { delta: NonNullable<View["comparison"]> }) {
  const t = useTexts(mapTexts).again;
  return (
    <>
      <Banner tone={delta.nothing_new ? "ok" : "warning"}>{delta.nothing_new ? t.nothingNew : t.somethingNew}</Banner>
      <p>
        <ServiceSentence message={delta.statement} source={delta.statement} />
      </p>
      {delta.same_rules ? null : <p>{t.otherRules}</p>}
      <Table
        caption={t.items}
        emptyText={t.noItems}
        rows={delta.items.map((item, index) => ({ ...item, index }))}
        rowKey={(row) => `${row.index}`}
        columns={[
          { header: t.status, cell: (row) => t.itemStatus[row.status] },
          { header: t.reason, cell: (row) => row.reason },
          { header: t.earlier, cell: (row) => amountsText(row.earlier_amounts) },
          { header: t.later, cell: (row) => amountsText(row.later_amounts) },
        ]}
      />
    </>
  );
}
