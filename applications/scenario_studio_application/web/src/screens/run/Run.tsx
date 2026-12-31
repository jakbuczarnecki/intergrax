// SCR-11: the report of one sandbox run. Every number carries the evidence of the run or says there is none.
import { useState } from "react";
import { GeneratedNotCertifiedBanner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { when } from "../common-c/words";
import { useAction, useScope } from "../shared/hooks";
import { ActionFeedback, NotAvailable, ScreenFrame, Tech } from "../shared/parts";
import { EvidenceLinks } from "../shared/record";
import { ForRun, type OfRun, RunChooser, useRunIds } from "../shared/runIds";
import { makeRunReport, type RunReport } from "../shared/runReport";
import { words } from "../shared/words";

const MEASUREMENTS = [
  ["cost_minor_units", "Cost, in the smallest unit of the currency"],
  ["tokens_total", "Model tokens"],
  ["latency_p50_ms", "Typical response time (ms)"],
  ["latency_p95_ms", "Slow response time, 95th percentile (ms)"],
  ["throughput_per_minute", "Cases per minute"],
] as const;

function Report({ scenarioId, data }: { scenarioId: string; data: RunReport }) {
  const { report } = data;
  const { measurements } = report;
  return (
    <div>
      <p>
        <StatusChip
          tone={report.outcome === "SUCCEEDED" ? "info" : "danger"}
          label={`Technical outcome: ${words(report.outcome)}`}
        />
      </p>
      <p>Sandbox run. Started {when(report.started_at)}, finished {when(report.finished_at)}.</p>
      <Table
        caption="Measurements"
        rows={MEASUREMENTS}
        rowKey={([key]) => key}
        emptyText="No measurement."
        columns={[
          { header: "Measurement", cell: ([, text]) => text },
          {
            header: "Value",
            cell: ([key]) => {
              const value = measurements[key];
              if (value === null) {
                return "not measured";
              }
              if (report.evidence_refs.length === 0) {
                return "No evidence - not shown";
              }
              return key === "cost_minor_units" ? `${value} ${measurements.currency ?? "(currency not recorded)"}` : value;
            },
          },
        ]}
      />
      <div>
        <p>Evidence of the whole run (the report does not tie one reference to one number):</p>
        <EvidenceLinks scenarioId={scenarioId} of="this run" refs={report.evidence_refs} />
      </div>
      <Table
        caption="Test results in this report"
        rows={report.test_results}
        rowKey={(row) => row.test_id}
        emptyText="The report lists no test."
        columns={[
          {
            header: "Test",
            cell: (row) => (
              <>
                {data.cases.get(row.test_id) ?? "Not named in the test plan"} <code>({row.test_id})</code>
              </>
            ),
          },
          {
            header: "Result",
            cell: (row) => <StatusChip tone={row.status === "PASS" ? "ok" : "danger"} label={words(row.status)} />,
          },
          {
            header: "Evidence",
            cell: (row) => (
              <EvidenceLinks scenarioId={scenarioId} of={row.test_id} refs={row.evidence_ref ? [row.evidence_ref] : []} />
            ),
          },
        ]}
      />
      <Tech>
        <p>
          Package {report.package.package_id} {report.package.package_version}{" "}
          <Digest value={report.package.package_checksum} />
        </p>
        <p>
          Report version {report.version} <Digest value={data.ref.canonical_digest} />
        </p>
      </Tech>
      <NotAvailable what="Output records and the cases sent to a person" why="The run report carries neither." />
    </div>
  );
}

export function Run({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const { ids, setIds, missing } = useRunIds(scenarioId);
  const [data, setData] = useState<OfRun<RunReport>>();
  const action = useAction();
  return (
    <ScreenFrame title="Run results" scenarioId={scenarioId}>
      <GeneratedNotCertifiedBanner />
      <RunChooser scenarioId={scenarioId} ids={ids} onChange={setIds} />
      <Button
        authority="L1"
        disabledReason={missing}
        onClick={() =>
          action.run(async () => {
            setData(undefined);
            const made = await makeRunReport(scope, ids);
            if ("blocked" in made) {
              return made;
            }
            setData({ ids, record: made });
            return "Run report recorded and shown below.";
          })
        }
      >
        Make and show the run report
      </Button>
      <p className="muted">Records the report of this run and shows it.</p>
      <ActionFeedback action={action} />
      <ForRun held={data} ids={ids} what="run report" none={<p>No run report is loaded.</p>}>
        {(report) => <Report scenarioId={scenarioId} data={report} />}
      </ForRun>
    </ScreenFrame>
  );
}
