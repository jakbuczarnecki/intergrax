// SCR-11: the report of one sandbox run. Every number carries the evidence of the run or says there is none.
import { useState } from "react";
import { GeneratedNotCertifiedBanner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { useWords } from "../shared/words";
import { runResultTexts } from "../../language/catalog/screens/runResults";
import { useLanguage, useTexts } from "../../language/context";
import { useAction, useScope } from "../shared/hooks";
import { ActionFeedback, NotAvailable, ScreenFrame, Tech } from "../shared/parts";
import { EvidenceLinks } from "../shared/record";
import { ForRun, type OfRun, RunChooser, useRunIds } from "../shared/runIds";
import { makeRunReport, type RunReport } from "../shared/runReport";

const MEASUREMENTS = [
  "cost_minor_units",
  "tokens_total",
  "latency_p50_ms",
  "latency_p95_ms",
  "throughput_per_minute",
] as const;

function Report({ scenarioId, data }: { scenarioId: string; data: RunReport }) {
  const t = useTexts(runResultTexts);
  const { when, words } = useWords();
  const { report } = data;
  const { measurements } = report;
  return (
    <div>
      <p>
        <StatusChip
          tone={report.outcome === "SUCCEEDED" ? "info" : "danger"}
          label={t.technicalOutcome(words(report.outcome))}
        />
      </p>
      <p>{t.period(when(report.started_at), when(report.finished_at))}</p>
      <Table
        caption={t.measurements}
        rows={MEASUREMENTS}
        rowKey={(key) => key}
        emptyText={t.noMeasurement}
        columns={[
          { header: t.measurementColumn, cell: (key) => t.measurement[key] },
          {
            header: t.value,
            cell: (key) => {
              const value = measurements[key];
              if (value === null) {
                return t.notMeasured;
              }
              if (report.evidence_refs.length === 0) {
                return t.noEvidence;
              }
              return key === "cost_minor_units" ? `${value} ${measurements.currency ?? t.currencyNotRecorded}` : value;
            },
          },
        ]}
      />
      <div>
        <p>{t.wholeRunEvidence}</p>
        <EvidenceLinks scenarioId={scenarioId} of={t.thisRun} refs={report.evidence_refs} />
      </div>
      <Table
        caption={t.testResults}
        rows={report.test_results}
        rowKey={(row) => row.test_id}
        emptyText={t.noTest}
        columns={[
          {
            header: t.test,
            cell: (row) => (
              <>
                {data.cases.get(row.test_id) ?? t.notNamed} <code>({row.test_id})</code>
              </>
            ),
          },
          {
            header: t.result,
            cell: (row) => <StatusChip tone={row.status === "PASS" ? "ok" : "danger"} label={words(row.status)} />,
          },
          {
            header: t.evidence,
            cell: (row) => (
              <EvidenceLinks scenarioId={scenarioId} of={row.test_id} refs={row.evidence_ref ? [row.evidence_ref] : []} />
            ),
          },
        ]}
      />
      <Tech>
        <p>
          {t.packageWord} {report.package.package_id} {report.package.package_version}{" "}
          <Digest value={report.package.package_checksum} />
        </p>
        <p>
          {t.reportVersion(report.version)} <Digest value={data.ref.canonical_digest} />
        </p>
      </Tech>
      <NotAvailable what={t.notAvailableWhat} why={t.notAvailableWhy} />
    </div>
  );
}

export function Run({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const { ids, setIds, missing } = useRunIds(scenarioId);
  const [data, setData] = useState<OfRun<RunReport>>();
  const action = useAction();
  const { language } = useLanguage();
  const t = runResultTexts[language];
  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <GeneratedNotCertifiedBanner />
      <RunChooser scenarioId={scenarioId} ids={ids} onChange={setIds} />
      <Button
        authority="L1"
        disabledReason={missing}
        onClick={() =>
          action.run(async () => {
            setData(undefined);
            const made = await makeRunReport(scope, ids, language);
            if ("blocked" in made) {
              return made;
            }
            setData({ ids, record: made });
            return t.recorded;
          })
        }
      >
        {t.action}
      </Button>
      <p className="muted">{t.explains}</p>
      <ActionFeedback action={action} />
      <ForRun held={data} ids={ids} what={t.report} none={<p>{t.noReport}</p>}>
        {(report) => <Report scenarioId={scenarioId} data={report} />}
      </ForRun>
    </ScreenFrame>
  );
}
