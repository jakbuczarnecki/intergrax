// The measures of a mission: what is declared, and the form that declares them once. No value is preset or suggested.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { Field } from "../../components/Field";
import { Table } from "../../components/Table";
import { when, who } from "../common-c/words";
import type { Scope } from "../shared/api";
import type { Loaded } from "../shared/hooks";
import { Load } from "../shared/parts";
import { Choice } from "../shared/runIds";
import { Confirmed } from "./Confirmed";
import { declareMetrics, type Declaration, type MetricRule, type MissionAddress } from "./requests";

const METRICS: Record<MetricRule["metric"], string> = {
  acceptance_pass_rate_bp: "Acceptance pass rate, in hundredths of a percent",
  runtime_ms_p50: "Run time, in milliseconds",
  cost_total_minor: "Total cost, in the smallest unit of the currency",
};

const DIRECTIONS: Record<MetricRule["direction"], string> = {
  HIGHER_IS_BETTER: "Higher is better; the threshold is the least accepted",
  LOWER_IS_BETTER: "Lower is better; the threshold is the most accepted",
};

function Rules({ rules, caption }: { rules: readonly MetricRule[]; caption: string }) {
  return (
    <Table
      caption={caption}
      columns={[
        { header: "Priority", cell: (row) => rules.indexOf(row) + 1 },
        { header: "Measure", cell: (row) => METRICS[row.metric] },
        { header: "Direction", cell: (row) => DIRECTIONS[row.direction] },
        { header: "Threshold", cell: (row) => row.threshold },
      ]}
      rows={[...rules]}
      rowKey={(row) => row.metric}
      emptyText="No measure is added yet."
    />
  );
}

/** The whole number the text states, or `null`. */
function threshold(text: string): number | null {
  const value = /^\d+$/.test(text) ? Number(text) : Number.NaN;
  return Number.isSafeInteger(value) ? value : null;
}

function Form({ scope, address, onChanged }: { scope: Scope; address: MissionAddress; onChanged: () => void }) {
  const [rules, setRules] = useState<MetricRule[]>([]);
  const [metric, setMetric] = useState("");
  const [direction, setDirection] = useState("");
  const [text, setText] = useState("");
  const value = threshold(text.trim());
  const open = Object.entries(METRICS).filter(([key]) => !rules.some((rule) => rule.metric === key));
  return (
    <Confirmed
      name="Declare the measures"
      does="Records which measures candidates are compared on, in the order of their priority, before the first result."
      undo="No. The declaration cannot be changed afterwards."
      confirm="Yes, declare them for good"
      disabledReason={rules.length > 0 ? undefined : "Add at least one measure first."}
      send={async () => {
        await declareMetrics(scope, address, rules);
        onChanged();
        return "The measures are declared.";
      }}
    >
      <Choice label="Measure" value={metric} options={open} onChange={setMetric} />
      <Choice label="Direction" value={direction} options={Object.entries(DIRECTIONS)} onChange={setDirection} />
      <Field label="Threshold" hint="A whole number, zero or more.">
        {(input) => (
          <input {...input} type="text" inputMode="numeric" value={text} onChange={(event) => setText(event.target.value)} />
        )}
      </Field>
      <Button
        disabledReason={metric && direction && value !== null ? undefined : "Choose a measure, a direction and a threshold."}
        onClick={() => {
          setRules([
            ...rules,
            {
              metric: metric as MetricRule["metric"],
              direction: direction as MetricRule["direction"],
              threshold: value as number,
            },
          ]);
          setMetric("");
          setDirection("");
          setText("");
        }}
      >
        Add the measure
      </Button>
      <Rules rules={rules} caption="Measures to be declared" />
      {rules.length > 0 ? <Button onClick={() => setRules([])}>Start over</Button> : null}
    </Confirmed>
  );
}

export function Declarations({
  scope,
  address,
  declarations,
  onChanged,
}: {
  scope: Scope;
  address: MissionAddress;
  declarations: Loaded<Declaration[]>;
  onChanged: () => void;
}) {
  return (
    <>
      <Load state={declarations} label="the declared measures">
        {(found) => (
          <>
            {found.map((item) => (
              <div key={item.declaration_digest}>
                <Rules rules={item.rules} caption="Declared measures of this mission" />
                <p>
                  Declared {when(item.declared_at)} by {who(item.declared_by)}. <Digest value={item.declaration_digest} />
                </p>
                {item.confirmed ? null : (
                  <p>The server does not show that these came before the first result, so no comparison uses them.</p>
                )}
              </div>
            ))}
            {found.length === 0 ? <p>No measures are declared for this mission.</p> : null}
          </>
        )}
      </Load>
      {declarations.data && !declarations.data.some((item) => item.confirmed) ? (
        <Form scope={scope} address={address} onChanged={onChanged} />
      ) : null}
    </>
  );
}
