// Adds a provider, or replaces the one of the same name.
import { Button } from "../../components/Button";
import { Checkbox } from "../../components/Checkbox";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { useDraft } from "../shared/drafts";
import { connectionOf, EMPTY, missing, type ConnectionInput } from "./connectionInput";
import type { Models } from "./useModels";
import { DATA_CLASS, NEEDS_ADMIN, type Configuration } from "./words";

export function ConnectionForm({ view, models }: { view: Configuration; models: Models }) {
  const [input, setInput, clear] = useDraft<ConnectionInput>("models connection", EMPTY);
  const put = (part: Partial<ConnectionInput>) => setInput({ ...input, ...part });
  const provider = view.providers.find((item) => item.provider === input.provider);

  return (
    <section className="panel">
      <h2>Add or replace a provider</h2>
      <TextField label="Name" value={input.name} onChange={(name) => put({ name })} maxLength={40} />
      <SelectField
        label="Provider"
        value={input.provider}
        options={[
          ["", "Choose a provider"],
          ...view.providers.map(
            (item) => [item.provider, item.local ? `${item.provider} (runs on your server)` : item.provider] as const,
          ),
        ]}
        onChange={(value) => put({ provider: value })}
      />
      <TextField
        label="Server address"
        hint={provider?.local ? "Leave empty for the default of this host." : "Only for a server you run yourself."}
        value={input.endpoint}
        onChange={(endpoint) => put({ endpoint })}
        maxLength={300}
      />
      <TextField
        label="Key reference"
        hint={
          "The name of an environment variable or a secret reference on the host, never the key itself." +
          (provider?.default_key_reference ? ` Empty: ${provider.default_key_reference}.` : "")
        }
        value={input.keyReference}
        onChange={(keyReference) => put({ keyReference })}
        autoComplete="off"
        maxLength={200}
      />
      <fieldset>
        <legend>Data that may be sent to it</legend>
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
      <TextField label="Time limit in seconds" inputMode="numeric" value={input.timeout} onChange={(timeout) => put({ timeout })} />
      <TextField label="Retries" inputMode="numeric" value={input.retries} onChange={(retries) => put({ retries })} />
      <TextField label="Tokens per reply" inputMode="numeric" value={input.tokens} onChange={(tokens) => put({ tokens })} />
      <Button
        authority="L2"
        disabledReason={view.can_change ? missing(input) : NEEDS_ADMIN}
        onClick={() => models.store(connectionOf(input), clear)}
      >
        Store provider
      </Button>
    </section>
  );
}
