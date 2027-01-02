// The terms a person states: a first plan, or a change of the current one with its reason.
import { Button } from "../../components/Button";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { measurementTexts } from "../../language/catalog/screens/measurement";
import { useTexts } from "../../language/context";
import { useDraft } from "../shared/drafts";
import type { Terms } from "./useMeasurement";

const LIMIT = 2000;
const NUMBER = /^-?[0-9]{1,18}(\.[0-9]{1,9})?$/;

interface Fields {
  metric: string;
  unit: string;
  baseline: string;
  start: string;
  end: string;
  source: string;
  calculation: string;
  owner: string;
}

const EMPTY: Fields = {
  metric: "",
  unit: "",
  baseline: "",
  start: "",
  end: "",
  source: "",
  calculation: "",
  owner: "",
};

function fieldsOf(terms: Terms): Fields {
  const { metric, unit, baseline, source, calculation, period, owner } = terms;
  return {
    metric,
    unit,
    baseline,
    source,
    calculation,
    start: period.start.slice(0, 10),
    end: period.end.slice(0, 10),
    owner: owner.principal_id,
  };
}

/** A day that was not edited keeps the recorded moment. */
const stamp = (day: string, recorded: string | undefined) =>
  recorded?.startsWith(day) ? recorded : `${day}T00:00:00Z`;

interface Props {
  draftKey: string;
  /** The current terms, when the form changes a recorded plan. */
  current?: Terms | undefined;
  busy: boolean;
  title: string;
  button: string;
  send: (terms: Terms, reason: string, recorded: () => void) => void;
}

export function TermsForm({ draftKey, current, busy, title, button, send }: Props) {
  const t = useTexts(measurementTexts);
  const [fields, setFields, clearFields] = useDraft<Fields>(
    `plan-terms:${draftKey}`,
    current ? fieldsOf(current) : EMPTY,
  );
  const [reason, setReason, clearReason] = useDraft(`plan-reason:${draftKey}`, "");
  const set = (name: keyof Fields) => (value: string) => setFields({ ...fields, [name]: value });

  const missing = Object.values(fields).some((value) => !value.trim())
    ? t.missing
    : !NUMBER.test(fields.baseline.trim())
      ? t.badBaseline
      : fields.start >= fields.end
        ? t.badPeriod
        : current && !reason.trim()
          ? t.reasonMissing
          : undefined;

  function submit() {
    const terms: Terms = {
      metric: fields.metric.trim(),
      unit: fields.unit.trim(),
      baseline: fields.baseline.trim(),
      period: { start: stamp(fields.start, current?.period.start), end: stamp(fields.end, current?.period.end) },
      source: fields.source.trim(),
      calculation: fields.calculation.trim(),
      owner: { actor_kind: "HUMAN", principal_id: fields.owner.trim() },
    };
    send(terms, reason.trim(), () => {
      clearFields();
      clearReason();
    });
  }

  return (
    <section className="panel" aria-label={title}>
      <h2>{title}</h2>
      <TextArea label={t.fields.metric} rows={2} maxLength={LIMIT} value={fields.metric} onChange={set("metric")} />
      <TextField label={t.fields.unit} maxLength={64} value={fields.unit} onChange={set("unit")} />
      <TextField label={t.fields.baseline} inputMode="decimal" value={fields.baseline} onChange={set("baseline")} />
      <TextField label={t.fields.start} type="date" hint={t.days} value={fields.start} onChange={set("start")} />
      <TextField label={t.fields.end} type="date" value={fields.end} onChange={set("end")} />
      <TextArea label={t.fields.source} rows={2} maxLength={LIMIT} value={fields.source} onChange={set("source")} />
      <TextArea
        label={t.fields.calculation}
        rows={2}
        maxLength={LIMIT}
        value={fields.calculation}
        onChange={set("calculation")}
      />
      <TextField label={t.fields.owner} value={fields.owner} onChange={set("owner")} />
      {current ? <TextArea label={t.reason} rows={2} maxLength={LIMIT} value={reason} onChange={setReason} /> : null}
      <Button authority="L1" disabledReason={busy ? undefined : missing} onClick={submit}>
        {button}
      </Button>
    </section>
  );
}
