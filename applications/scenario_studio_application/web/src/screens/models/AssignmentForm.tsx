// The model of one purpose and its replacements, in order.
import { Button } from "../../components/Button";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { useDraft } from "../shared/drafts";
import type { Models } from "./useModels";
import { NEEDS_ADMIN, PURPOSE, type Configuration, type Purpose } from "./words";

interface Choice {
  connection_id: string;
  model: string;
}

/** The primary model and up to two replacements, as the service takes them. */
const PLACES = ["Model", "First replacement", "Second replacement"] as const;
const EMPTY: readonly Choice[] = PLACES.map(() => ({ connection_id: "", model: "" }));

const chosen = (choices: readonly Choice[]) =>
  choices
    .map((choice) => ({ connection_id: choice.connection_id, model: choice.model.trim() }))
    .filter((choice) => choice.connection_id || choice.model);

function missing(choices: readonly Choice[]): string | undefined {
  const filled = chosen(choices);
  if (filled.length === 0 || filled.some((choice) => !choice.connection_id || !choice.model)) {
    return "Give a provider and a model for every place you fill.";
  }
  return undefined;
}

export function AssignmentForm({ view, models }: { view: Configuration; models: Models }) {
  const [purpose, setPurpose] = useDraft<Purpose>("models purpose", "DISCOVERY", { unsaved: false });
  const [choices, setChoices, clear] = useDraft("models choices", EMPTY);
  const put = (at: number, part: Partial<Choice>) =>
    setChoices(choices.map((choice, index) => (index === at ? { ...choice, ...part } : choice)));
  const known = (connectionId: string) => {
    const provider = view.connections.find((item) => item.connection_id === connectionId)?.provider;
    return view.providers.find((item) => item.provider === provider)?.known_models ?? [];
  };

  return (
    <section className="panel">
      <h2>Assign models to a purpose</h2>
      <p>Each chosen model is tested first. A replacement is asked only when the one before it cannot be reached.</p>
      <SelectField
        label="Purpose"
        value={purpose}
        options={view.purposes.map((item) => [item, PURPOSE[item]] as const)}
        onChange={(value) => setPurpose(value as Purpose)}
      />
      {PLACES.map((place, at) => {
        const choice = choices[at] ?? { connection_id: "", model: "" };
        const names = known(choice.connection_id);
        return (
          <fieldset key={place}>
            <legend>{place}</legend>
            <SelectField
              label={`${place}: provider`}
              value={choice.connection_id}
              options={[
                ["", "None"],
                ...view.connections.map((item) => [item.connection_id, item.connection_id] as const),
              ]}
              onChange={(connectionId) => put(at, { connection_id: connectionId })}
            />
            <TextField
              label={`${place}: model name`}
              hint={names.length ? `The platform catalog knows: ${names.join(", ")}` : undefined}
              value={choice.model}
              onChange={(model) => put(at, { model })}
              maxLength={200}
            />
          </fieldset>
        );
      })}
      <Button
        authority="L2"
        disabledReason={view.can_change ? missing(choices) : NEEDS_ADMIN}
        onClick={() => models.assign(purpose, chosen(choices), clear)}
      >
        Test and assign
      </Button>
    </section>
  );
}
