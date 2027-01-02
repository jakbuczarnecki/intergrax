// The measurement plan of one scenario: state it, change it with a reason and approve one exact version.
import { EmptyState } from "../../components/states";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { Table } from "../../components/Table";
import { measurementTexts } from "../../language/catalog/screens/measurement";
import { useLanguage, useTexts } from "../../language/context";
import { formatMoment } from "../../language/format";
import { ActionFeedback, Load, NeedsWorkspace, ScreenFrame } from "../shared/parts";
import { useScenario } from "../shared/scenario";
import { ScreenIntro } from "../shared/ScreenIntro";
import { VersionApproval } from "../shared/VersionApproval";
import { TermsForm } from "./TermsForm";
import { useMeasurement, type Measurements, type VersionEntry } from "./useMeasurement";

export function Measurement({ scenarioId }: { scenarioId: string }) {
  const t = useTexts(measurementTexts);
  const { door } = useScenario();
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <ScreenIntro question={t.question} next={t.next} />
      {door.workspace ? <Loaded scenarioId={scenarioId} /> : <NeedsWorkspace />}
    </ScreenFrame>
  );
}

function Loaded({ scenarioId }: { scenarioId: string }) {
  const t = useTexts(measurementTexts);
  const model = useMeasurement(scenarioId);
  const scenario = useScenario();
  return (
    <>
      <ActionFeedback action={model.action} banner />
      <Load state={scenario} label={t.thePlan}>
        {({ summary }) =>
          summary ? (
            <Load state={model.plans} label={t.thePlan}>
              {(entries) => <Plans entries={entries} workItemId={summary.work_item_id} model={model} />}
            </Load>
          ) : (
            <p>{t.unknownScenario}</p>
          )
        }
      </Load>
    </>
  );
}

function Plans({ entries, workItemId, model }: { entries: VersionEntry[]; workItemId: string; model: Measurements }) {
  const t = useTexts(measurementTexts);
  const latest = entries.at(-1);
  if (!latest) {
    return (
      <>
        <EmptyState title={t.emptyTitle}>
          <p>{t.emptyText}</p>
        </EmptyState>
        <TermsForm
          draftKey={`${workItemId}:first`}
          busy={model.action.busy}
          title={t.propose.title}
          button={t.propose.button}
          send={(terms, _reason, recorded) => model.propose(workItemId, terms, t.propose.done, recorded)}
        />
      </>
    );
  }
  const { plan, approval } = latest;
  return (
    <>
      <p>
        <strong>{t.noClaim}</strong>
      </p>
      <Terms entry={latest} />
      <h2>{t.approval.title}</h2>
      {approval ? (
        <>
          <p>{t.approvedBy(approval.approver.principal_id)}</p>
          <p>
            <code className="full-digest">{plan.canonical_digest}</code>
          </p>
        </>
      ) : (
        <VersionApproval
          version={plan.version}
          digest={plan.canonical_digest}
          draftKey={plan.artifact_id}
          action={model.action}
          approve={async (reason) => {
            await model.approve(plan.canonical_digest, reason);
            return t.approval.done(plan.version);
          }}
        />
      )}
      <p className="muted">{t.approval.lost}</p>
      <History entries={entries} />
      <TermsForm
        key={plan.version}
        draftKey={`${plan.artifact_id}:${plan.version}`}
        current={plan.terms}
        busy={model.action.busy}
        title={t.change.title}
        button={t.change.button}
        send={(terms, reason, recorded) => model.change(terms, reason, t.change.done, recorded)}
      />
    </>
  );
}

function Terms({ entry }: { entry: VersionEntry }) {
  const t = useTexts(measurementTexts);
  const { terms, version } = entry.plan;
  const shown: [string, string][] = [
    [t.fields.metric, terms.metric],
    [t.fields.unit, terms.unit],
    [t.fields.baseline, terms.baseline],
    [t.fields.start, terms.period.start.slice(0, 10)],
    [t.fields.end, terms.period.end.slice(0, 10)],
    [t.fields.source, terms.source],
    [t.fields.calculation, terms.calculation],
    [t.fields.owner, terms.owner.principal_id],
  ];
  return (
    <section className="panel" aria-label={t.current(version)}>
      <h2>{t.current(version)}</h2>
      <DescriptionList>
        {shown.map(([name, value]) => (
          <Term key={name} name={name}>
            <span className="user-text">{value}</span>
          </Term>
        ))}
      </DescriptionList>
    </section>
  );
}

function History({ entries }: { entries: VersionEntry[] }) {
  const t = useTexts(measurementTexts);
  const { language } = useLanguage();
  return (
    <Table
      caption={t.history}
      emptyText={t.emptyTable}
      rows={entries}
      rowKey={(row) => String(row.plan.version)}
      columns={[
        { header: t.columns.version, cell: (row) => row.plan.version },
        { header: t.columns.when, cell: (row) => formatMoment(language, row.plan.created_at) },
        { header: t.columns.who, cell: (row) => row.plan.created_by.principal_id },
        { header: t.columns.why, cell: (row) => row.plan.change_reason ?? t.first },
        {
          header: t.columns.approval,
          cell: (row) => (row.approval ? t.approvedBy(row.approval.approver.principal_id) : t.notShown),
        },
      ]}
    />
  );
}
