// One deployed version: its declared limits, the latest measurement against them and the alerts.
import { Table } from "../../components/Table";
import { monitoringTexts } from "../../language/catalog/screens/monitoring";
import { useLanguage, useTexts } from "../../language/context";
import { formatDuration, formatMoment, formatNumber } from "../../language/format";
import type { Language } from "../../language/language";
import type { Schemas } from "../shared/api";
import { useWords } from "../shared/words";
import { PlanForm } from "./PlanForm";
import type { Plan } from "./limits";

export type IndicatorPlan = Schemas["ProductionIndicatorPlan"];
export type Evaluation = Schemas["ProductionEvaluationRecord"];
export type Alert = Schemas["ProductionAlert"];

/** The name the service keeps for the alert about the judged sample. */
const SAMPLE_SUBJECT = "sample-evaluation";

const percent = (basisPoints: number, language: Language) => `${formatNumber(language, basisPoints / 100)}%`;

interface Props {
  deploymentId: string;
  plan: IndicatorPlan | undefined;
  evaluation: Evaluation | undefined;
  alerts: readonly Alert[];
  onDeclare: (plan: Plan, recorded: () => void) => void;
}

export function Deployed({ deploymentId, plan, evaluation, alerts, onDeclare }: Props) {
  const t = useTexts(monitoringTexts);
  return (
    <section aria-label={`${t.deployment} ${deploymentId}`} className="panel">
      <h2>
        {t.deployment} <code>{deploymentId}</code>
      </h2>
      {plan ? <Limits plan={plan} /> : <p>{t.noPlan}</p>}
      {plan ? evaluation ? <Measured evaluation={evaluation} plan={plan} /> : <p>{t.noEvaluation}</p> : null}
      <Alerts alerts={alerts} />
      <PlanForm deploymentId={deploymentId} onDeclare={onDeclare} />
    </section>
  );
}

function Limits({ plan }: { plan: IndicatorPlan }) {
  const t = useTexts(monitoringTexts);
  const { language } = useLanguage();
  const { words } = useWords();
  return (
    <>
      <h3>{t.plan(plan.version)}</h3>
      <Table
        caption={t.indicators}
        emptyText={t.noPlan}
        rows={plan.indicators}
        rowKey={(item) => item.indicator_id}
        columns={[
          { header: t.columns.name, cell: (item) => item.indicator_id },
          { header: t.columns.kind, cell: (item) => t.kinds[item.kind] },
          {
            header: t.columns.limit,
            cell: (item) => `${words(item.bound)} ${formatNumber(language, item.limit)} ${item.unit}`,
          },
          { header: t.columns.age, cell: (item) => formatDuration(language, item.max_age_seconds) },
        ]}
      />
      <p>{t.detect(formatDuration(language, plan.detect_within_seconds))}</p>
      <p>{t.sampling(formatNumber(language, plan.sampling.size), percent(plan.sampling.min_pass, language))}</p>
    </>
  );
}

function Measured({ evaluation, plan }: { evaluation: Evaluation; plan: IndicatorPlan }) {
  const t = useTexts(monitoringTexts);
  const { language } = useLanguage();
  const { words } = useWords();
  const { sample } = evaluation;
  const unit = (id: string) => plan.indicators.find((item) => item.indicator_id === id)?.unit ?? "";
  return (
    <>
      <h3>
        {t.latest} ({formatMoment(language, evaluation.created_at)})
      </h3>
      <Table
        caption={t.latest}
        emptyText={t.noEvaluation}
        rows={evaluation.indicators}
        rowKey={(item) => item.indicator_id}
        columns={[
          { header: t.columns.name, cell: (item) => item.indicator_id },
          {
            header: t.columns.value,
            cell: (item) =>
              item.value === null
                ? t.notMeasured
                : `${formatNumber(language, item.value)} ${unit(item.indicator_id)}`,
          },
          { header: t.columns.status, cell: (item) => words(item.status) },
          {
            header: t.columns.when,
            cell: (item) => (item.measured_at ? formatMoment(language, item.measured_at) : t.notMeasured),
          },
        ]}
      />
      <h4>{t.sample.title}</h4>
      <p>
        {t.sample.drawn(sample.sample_size, sample.population_size)} {words(sample.status)}.
      </p>
      <p>
        {t.sample.rate}: {sample.pass_rate === null ? t.notMeasured : percent(sample.pass_rate, language)}.{" "}
        {t.sample.minimum}: {percent(sample.min_pass, language)}. {t.sample.judge}:{" "}
        {sample.evaluator.principal.principal_id}.
      </p>
    </>
  );
}

function Alerts({ alerts }: { alerts: readonly Alert[] }) {
  const t = useTexts(monitoringTexts);
  const { language } = useLanguage();
  const { words } = useWords();
  return (
    <Table
      caption={t.alerts}
      emptyText={t.noAlert}
      rows={alerts}
      rowKey={(item) => item.artifact_id}
      columns={[
        {
          header: t.alertColumns.subject,
          cell: (item) => (item.subject === SAMPLE_SUBJECT ? t.sampleSubject : item.subject),
        },
        { header: t.alertColumns.cause, cell: (item) => words(item.cause) },
        {
          header: t.alertColumns.began,
          cell: (item) => (item.condition_began_at ? formatMoment(language, item.condition_began_at) : t.notMeasured),
        },
        {
          header: t.alertColumns.noticed,
          cell: (item) =>
            item.detection_seconds === null
              ? t.notMeasured
              : `${formatDuration(language, item.detection_seconds)}, ${item.within_declared_time ? t.inTime : t.late}`,
        },
      ]}
    />
  );
}
