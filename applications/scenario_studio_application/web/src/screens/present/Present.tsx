// SCR-12: a value estimate from numbers a person states. No money is shown before they are stated.
import { useState } from "react";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import type { Schemas } from "../shared/api";
import { useDraft } from "../shared/drafts";
import { useAction, useScope } from "../shared/hooks";
import { ActionFeedback, Code, NotAvailable, ScreenFrame } from "../shared/parts";
import { EvidenceLinks } from "../shared/record";
import { ForRun, type OfRun, RunChooser, useRunIds } from "../shared/runIds";
import { makeRunReport } from "../shared/runReport";
import { useWords } from "../shared/words";
import { useLanguage, useTexts } from "../../language/context";
import { presentScreenTexts } from "../../language/catalog/screens/present";
import type { Language } from "../../language/language";

type Source = Schemas["DeclaredNumber"]["source"];
type ValueReport = Schemas["ScenarioValueReport"];

// The order of the inputs; the flag marks money.
const INPUTS = [
  ["manual_minutes_per_case", false],
  ["cases_per_month", false],
  ["cost_per_hour", true],
  ["run_cost_per_case", true],
  ["automated_share_bp", false],
  ["one_off_cost", true],
] as const;

type Key = (typeof INPUTS)[number][0];

interface Entry {
  value: string;
  source: string;
  reference: string;
}

const EMPTY: Entry = { value: "", source: "", reference: "" };

function problem(entries: Partial<Record<Key, Entry>>, currency: string, language: Language): string | undefined {
  const t = presentScreenTexts[language];
  for (const [key, money] of INPUTS) {
    const entry = entries[key];
    if (!entry?.value.trim()) {
      continue;
    }
    if (!/^\d+$/.test(entry.value.trim())) {
      return t.notWhole(t.input[key]);
    }
    if (!entry.source || !entry.reference.trim()) {
      return t.noSource(t.input[key]);
    }
    if (money && !currency.trim()) {
      return t.noCurrency;
    }
  }
  return undefined;
}

function Estimate({ scenarioId, report, evidence }: { scenarioId: string; report: ValueReport; evidence: string[] }) {
  const t = useTexts(presentScreenTexts);
  const { words } = useWords();
  return (
    <div>
      <p>
        <StatusChip
          tone={report.basis === "MEASURED" ? "info" : "warning"}
          label={report.basis === "MEASURED" ? t.measured : t.estimated}
        />
      </p>
      <Table
        caption={t.assumptions}
        rows={report.assumptions}
        rowKey={(row) => row.assumption_id}
        emptyText={t.noAssumption}
        columns={[
          { header: t.assumption, cell: (row) => row.statement },
          { header: t.howKnown, cell: (row) => <Code value={row.source} text={words(row.source)} /> },
        ]}
      />
      <DescriptionList>
        <Term name={t.saving(words(report.basis).toLowerCase())}>
          {t.savingValue(report.estimate.savings_per_month_minor_units, report.currency)}
        </Term>
        <Term name={t.payback}>{report.estimate.payback_months ?? t.notAvailable}</Term>
      </DescriptionList>
      <div>
        {t.evidence} <EvidenceLinks scenarioId={scenarioId} of={t.theEstimate} refs={evidence} />
      </div>
      <NotAvailable what={t.missingFigures} why={t.notCarried} />
    </div>
  );
}

export function Present({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const t = useTexts(presentScreenTexts);
  const { language } = useLanguage();
  const { words } = useWords();
  const { ids, setIds, missing } = useRunIds(scenarioId);
  const [entries, setEntries] = useDraft<Partial<Record<Key, Entry>>>(`value ${scenarioId}`, {});
  const [currency, setCurrency] = useDraft(`currency ${scenarioId}`, "");
  // The same inputs are sent with the same time again, so a repeat after a lost answer is the same request.
  const [sent, setSent] = useDraft<{ content: string; at: string } | null>(`value-sent ${scenarioId}`, null, {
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
      const run = await makeRunReport(scope, ids, language);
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
      return t.recorded;
    });
  }

  return (
    <ScreenFrame title={t.title} scenarioId={scenarioId}>
      <p>{t.intro}</p>
      <RunChooser scenarioId={scenarioId} ids={ids} onChange={setIds} />
      {INPUTS.map(([key]) => {
        const entry = entries[key] ?? EMPTY;
        const change = (next: Partial<Entry>) => setEntries({ ...entries, [key]: { ...entry, ...next } });
        return (
          <fieldset key={key}>
            <legend>{t.input[key]}</legend>
            <TextField
              label={t.number}
              inputMode="numeric"
              value={entry.value}
              onChange={(value) => change({ value })}
            />
            <SelectField
              label={t.howKnown}
              value={entry.source}
              options={[
                ["", t.choose],
                ...(["OPERATOR_PROVIDED", "ESTIMATED", "MEASURED"] as const).map((source) => [source, words(source)] as const),
              ]}
              onChange={(source) => change({ source })}
            />
            <TextField
              label={t.reference}
              hint={t.referenceHint}
              value={entry.reference}
              onChange={(reference) => change({ reference })}
            />
          </fieldset>
        );
      })}
      <TextField label={t.currency} hint={t.currencyHint} value={currency} onChange={setCurrency} />
      <p className="muted">{t.unsaved}</p>
      <Button authority="L2" disabledReason={missing ?? problem(entries, currency, language)} onClick={estimate}>
        {t.record}
      </Button>
      <ActionFeedback action={action} />
      {outdated ? <p>{t.outdated}</p> : null}
      <ForRun
        held={outdated ? undefined : result}
        ids={ids}
        what={t.valueReport}
        none={<p>{t.noReport}</p>}
      >
        {({ report, evidence }) => <Estimate scenarioId={scenarioId} report={report} evidence={evidence} />}
      </ForRun>
    </ScreenFrame>
  );
}
