// Adds a provider, or replaces the one of the same name.
import { Button } from "../../components/Button";
import { Checkbox } from "../../components/Checkbox";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { useDraft } from "../shared/drafts";
import { connectionOf, EMPTY, missing, type ConnectionInput } from "./connectionInput";
import type { Models } from "./useModels";
import { useModelWords, type Configuration } from "./words";

export function ConnectionForm({ view, models }: { view: Configuration; models: Models }) {
  const [input, setInput, clear] = useDraft<ConnectionInput>("models:connection", EMPTY);
  const put = (part: Partial<ConnectionInput>) => setInput({ ...input, ...part });
  const provider = view.providers.find((item) => item.provider === input.provider);
  const { texts, DATA_CLASS } = useModelWords();
  const t = texts.form;

  return (
    <section className="panel">
      <h2>{t.title}</h2>
      <TextField label={t.name} value={input.name} onChange={(name) => put({ name })} maxLength={40} />
      <SelectField
        label={t.provider}
        value={input.provider}
        options={[
          ["", t.chooseProvider],
          ...view.providers.map(
            (item) => [item.provider, item.local ? t.local(item.provider) : item.provider] as const,
          ),
        ]}
        onChange={(value) => put({ provider: value })}
      />
      <TextField
        label={t.address}
        hint={provider?.local ? t.addressLocal : t.addressRemote}
        value={input.endpoint}
        onChange={(endpoint) => put({ endpoint })}
        maxLength={300}
      />
      <TextField
        label={t.keyReference}
        hint={
          t.keyHint + (provider?.default_key_reference ? ` ${t.keyEmpty(provider.default_key_reference)}` : "")
        }
        value={input.keyReference}
        onChange={(keyReference) => put({ keyReference })}
        autoComplete="off"
        maxLength={200}
      />
      <fieldset>
        <legend>{t.data}</legend>
        {view.data_classes.map((item) => (
          <Checkbox
            key={item}
            checked={input.classes.includes(item)}
            onChange={(checked) =>
              put({ classes: checked ? [...input.classes, item] : input.classes.filter((other) => other !== item) })
            }
          >
            {DATA_CLASS[item]}
          </Checkbox>
        ))}
      </fieldset>
      <TextField label={t.timeout} inputMode="numeric" value={input.timeout} onChange={(timeout) => put({ timeout })} />
      <TextField label={t.retries} inputMode="numeric" value={input.retries} onChange={(retries) => put({ retries })} />
      <TextField label={t.tokens} inputMode="numeric" value={input.tokens} onChange={(tokens) => put({ tokens })} />
      <Button
        authority="L2"
        disabledReason={view.can_change ? missing(input, t) : texts.needsAdmin}
        onClick={() => models.store(connectionOf(input), clear)}
      >
        {t.store}
      </Button>
    </section>
  );
}
