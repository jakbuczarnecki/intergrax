// SCR-12: a value estimate from numbers a person states. No money is shown before they are stated.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import type { Schemas } from "../shared/api";
import { useDraft } from "../common-c/drafts";
import { useAction, useScope } from "../shared/hooks";
import { ActionFeedback, Code, NotAvailable, ScreenFrame } from "../shared/parts";
import { EvidenceLinks } from "../shared/record";
import { ForRun, type OfRun, RunChooser, useRunIds } from "../shared/runIds";
import { makeRunReport } from "../shared/runReport";
import { words } from "../shared/words";

type Source = Schemas["DeclaredNumber"]["source"];
type ValueReport = Schemas["ScenarioValueReport"];

const INPUTS = [
  ["manual_minutes_per_case", "Minutes a person needs for one case", false],
  ["cases_per_month", "Cases per month", false],
  ["cost_per_hour", "Cost of one hour of work (smallest currency unit)", true],
  ["run_cost_per_case", "Running cost of one case (smallest currency unit)", true],
  ["automated_share_bp", "Cases handled without a person, in hundredths of a percent", false],
  ["one_off_cost", "One-off cost, optional (smallest currency unit)", true],
] as const;

type Key = (typeof INPUTS)[number][0];

interface Entry {
  value: string;
  source: string;
  reference: string;
}

const EMPTY: Entry = { value: "", source: "", reference: "" };

function problem(entries: Partial<Record<Key, Entry>>, currency: string): string | undefined {
  for (const [key, text, money] of INPUTS) {
    const entry = entries[key];
    if (!entry?.value.trim()) {
      continue;
    }
    if (!/^\d+$/.test(entry.value.trim())) {
      return `${text}: enter a whole number.`;
    }
    if (!entry.source || !entry.reference.trim()) {
      return `${text}: say how the number is known and where it comes from.`;
    }
    if (money && !currency.trim()) {
      return "Enter the currency.";
    }
  }
  return undefined;
}

function Estimate({ scenarioId, report, evidence }: { scenarioId: string; report: ValueReport; evidence: string[] }) {
  return (
    <div>
      <p>
        <StatusChip
          tone={report.basis === "MEASURED" ? "info" : "warning"}
          label={report.basis === "MEASURED" ? "Measured value" : "Estimate, not a measured result"}
        />
      </p>
      <Table
        caption="Assumptions of this estimate"
        rows={report.assumptions}
        rowKey={(row) => row.assumption_id}
        emptyText="The report lists no assumption."
        columns={[
          { header: "Assumption", cell: (row) => row.statement },
          { header: "How it is known", cell: (row) => <Code value={row.source} /> },
        ]}
      />
      <dl>
        <dt>Saving per month ({words(report.basis).toLowerCase()})</dt>
        <dd>
          {report.estimate.savings_per_month_minor_units} {report.currency}, in the smallest unit of the currency
        </dd>
        <dt>Months to pay back the one-off cost</dt>
        <dd>{report.estimate.payback_months ?? "not available"}</dd>
      </dl>
      <div>
        Evidence of the run behind it: <EvidenceLinks scenarioId={scenarioId} of="the value estimate" refs={evidence} />
      </div>
      <NotAvailable what="Hours saved, the formula and what is left out" why="The value report carries none of them." />
    </div>
  );
}

export function Present({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const { ids, setIds, missing } = useRunIds(scenarioId);
  const [entries, setEntries] = useDraft<Partial<Record<Key, Entry>>>(`value ${scenarioId}`, {});
  const [currency, setCurrency] = useDraft(`currency ${scenarioId}`, "");
  // The same inputs are sent with the same time again, so a repeat after a lost answer is the same request.
  const [sent, setSent] = useDraft<{ content: string; at: string } | null>(`value sent ${scenarioId}`, null, {
    unsaved: false,
  });
  const [result, setResult] = useState<
    OfRun<{ report: ValueReport; evidence: string[]; entries: typeof entries; currency: string }>
  >();
  // An estimate rests on the numbers it was made from, not on the ones typed since.
  const outdated = result && (result.record.entries !== entries || result.record.currency !== currency);
  const action = useAction();

  function estimate() {
    action.run(async () => {
      setResult(undefined);
      const run = await makeRunReport(scope, ids);
      if ("blocked" in run) {
        return run;
      }
      const number = (key: Key) => {
        const entry = entries[key];
        return entry?.value.trim()
          ? { value: Number(entry.value), source: entry.source as Source, reference: entry.reference.trim() }
          : null;
      };
      const money = (key: Key) => {
        const entry = number(key);
        return entry ? { ...entry, currency: currency.trim() } : null;
      };
      const request = {
        schema_version: "sfx.scenario_value_request.v1" as const,
        workspace_id: scope.workspace,
        scenario_id: scenarioId,
        runs: [{ mission_id: ids.missionId.trim(), candidate_id: ids.candidateId.trim(), run_report_ref: run.ref }],
        manual_minutes_per_case: number("manual_minutes_per_case"),
        cases_per_month: number("cases_per_month"),
        cost_per_hour: money("cost_per_hour"),
        run_cost_per_case: money("run_cost_per_case"),
        automated_share_bp: number("automated_share_bp"),
        one_off_cost: money("one_off_cost"),
      };
      const content = JSON.stringify(request);
      const at = sent?.content === content ? sent.at : new Date().toISOString().replace("Z", "000Z");
      setSent({ content, at });
      const { record } = await scope.client.call(
        "value_estimate",
        { ...request, requested_at: at },
        { workspace: scope.workspace },
      );
      setResult({ ids, record: { report: record, evidence: run.report.evidence_refs, entries, currency } });
      return "Value report recorded and shown below.";
    });
  }

  return (
    <ScreenFrame title="Report and value" scenarioId={scenarioId}>
      <p>No money figure is shown until you state the numbers it rests on. The server calculates; this page does not.</p>
      <RunChooser scenarioId={scenarioId} ids={ids} onChange={setIds} />
      {INPUTS.map(([key, text]) => {
        const entry = entries[key] ?? EMPTY;
        const change = (next: Partial<Entry>) => setEntries({ ...entries, [key]: { ...entry, ...next } });
        return (
          <fieldset key={key}>
            <legend>{text}</legend>
            <Field label="Number">
              {(control) => (
                <input {...control} inputMode="numeric" value={entry.value} onChange={(e) => change({ value: e.target.value })} />
              )}
            </Field>
            <Field label="How it is known">
              {(control) => (
                <select {...control} value={entry.source} onChange={(e) => change({ source: e.target.value })}>
                  <option value="">Choose</option>
                  <option value="OPERATOR_PROVIDED">{words("OPERATOR_PROVIDED")}</option>
                  <option value="ESTIMATED">{words("ESTIMATED")}</option>
                  <option value="MEASURED">{words("MEASURED")}</option>
                </select>
              )}
            </Field>
            <Field label="Where it comes from" hint="A reference without spaces, for example a document or ticket code.">
              {(control) => (
                <input {...control} value={entry.reference} onChange={(e) => change({ reference: e.target.value })} />
              )}
            </Field>
          </fieldset>
        );
      })}
      <Field label="Currency" hint="Three capital letters, for example EUR.">
        {(control) => <input {...control} value={currency} onChange={(e) => setCurrency(e.target.value)} />}
      </Field>
      <p className="muted">Unsaved input stays while you are signed in; reloading the page loses it.</p>
      <Button authority="L2" disabledReason={missing ?? problem(entries, currency)} onClick={estimate}>
        Record the value estimate
      </Button>
      <ActionFeedback action={action} />
      {outdated ? <p>A number was changed after the last estimate, so that estimate is not shown.</p> : null}
      <ForRun
        held={outdated ? undefined : result}
        ids={ids}
        what="value report"
        none={<p>No value report is loaded.</p>}
      >
        {({ report, evidence }) => <Estimate scenarioId={scenarioId} report={report} evidence={evidence} />}
      </ForRun>
    </ScreenFrame>
  );
}
