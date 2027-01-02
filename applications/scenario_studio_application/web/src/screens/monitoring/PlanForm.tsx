// The form in which a person declares the limits of one deployed version.
import { useState } from "react";
import { Button } from "../../components/Button";
import { SelectField } from "../../components/SelectField";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { Disclosure } from "../../components/Disclosure";
import { monitoringTexts } from "../../language/catalog/screens/monitoring";
import { useTexts } from "../../language/context";
import { useDraft } from "../shared/drafts";
import { useWords } from "../shared/words";
import { added, EMPTY, planOf, type Fields, type Plan, type Row } from "./limits";

interface Props {
  deploymentId: string;
  onDeclare: (plan: Plan, recorded: () => void) => void;
}

export function PlanForm({ deploymentId, onDeclare }: Props) {
  const t = useTexts(monitoringTexts);
  const { words } = useWords();
  const [fields, setFields, clear] = useDraft<Fields>(`indicator-plan:${deploymentId}`, EMPTY);
  const [problem, setProblem] = useState<string>();
  const set = (name: "detect" | "size" | "seed" | "pass" | "authors") => (value: string) =>
    setFields({ ...fields, [name]: value });

  const edit = (index: number, change: Partial<Row>) =>
    setFields({ ...fields, rows: fields.rows.map((row, at) => (at === index ? { ...row, ...change } : row)) });

  function send() {
    const plan = planOf(fields);
    if (typeof plan === "string") {
      setProblem(t.form[plan]);
      return;
    }
    setProblem(undefined);
    onDeclare(plan, clear);
  }

  return (
    <Disclosure summary={`${t.form.title} (${deploymentId})`}>
      <p>{t.form.intro}</p>
      {fields.rows.map((row, index) => (
        <section key={index} aria-label={t.form.indicator(index + 1)}>
          <h4>{t.form.indicator(index + 1)}</h4>
          <TextField
            label={t.form.name}
            hint={t.form.nameHint}
            value={row.name}
            onChange={(name) => edit(index, { name })}
          />
          <SelectField
            label={t.form.kind}
            value={row.kind}
            options={Object.entries(t.kinds)}
            onChange={(kind) => edit(index, { kind: kind as Row["kind"] })}
          />
          <SelectField
            label={t.form.bound}
            value={row.bound}
            options={(["AT_MOST", "AT_LEAST"] as const).map((bound) => [bound, words(bound)])}
            onChange={(bound) => edit(index, { bound: bound as Row["bound"] })}
          />
          <TextField label={t.form.limit} value={row.limit} onChange={(limit) => edit(index, { limit })} />
          <TextField label={t.form.unit} value={row.unit} maxLength={32} onChange={(unit) => edit(index, { unit })} />
          <TextField label={t.form.age} value={row.age} inputMode="numeric" onChange={(age) => edit(index, { age })} />
          {fields.rows.length > 2 ? (
            <p>
              <Button onClick={() => setFields({ ...fields, rows: fields.rows.filter((_, at) => at !== index) })}>
                {t.form.remove}
              </Button>
            </p>
          ) : null}
        </section>
      ))}
      <p>
        <Button onClick={() => setFields(added(fields))}>{t.form.add}</Button>
      </p>
      <TextField label={t.form.detect} value={fields.detect} inputMode="numeric" onChange={set("detect")} />
      <TextField label={t.form.size} value={fields.size} inputMode="numeric" onChange={set("size")} />
      <TextField label={t.form.seed} hint={t.form.seedHint} value={fields.seed} onChange={set("seed")} />
      <TextField label={t.form.pass} value={fields.pass} inputMode="decimal" onChange={set("pass")} />
      <TextArea label={t.form.authors} hint={t.form.authorsHint} value={fields.authors} rows={3} onChange={set("authors")} />
      <p>
        <Button authority="L2" onClick={send}>
          {t.form.button}
        </Button>
      </p>
      {problem ? <p role="alert">{problem}</p> : null}
    </Disclosure>
  );
}
