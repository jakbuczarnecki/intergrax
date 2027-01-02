// The model of one purpose and its replacements, in order.
import { Button } from "../../components/Button";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { useDraft } from "../shared/drafts";
import type { Models } from "./useModels";
import { useModelWords, type Configuration, type Purpose } from "./words";

interface Choice {
  connection_id: string;
  model: string;
}

/** The primary model and up to two replacements, as the service takes them. */
const PLACES = ["model", "first", "second"] as const;
const EMPTY: readonly Choice[] = PLACES.map(() => ({ connection_id: "", model: "" }));

const chosen = (choices: readonly Choice[]) =>
  choices
    .map((choice) => ({ connection_id: choice.connection_id, model: choice.model.trim() }))
    .filter((choice) => choice.connection_id || choice.model);

function missing(choices: readonly Choice[], said: string): string | undefined {
  const filled = chosen(choices);
  if (filled.length === 0 || filled.some((choice) => !choice.connection_id || !choice.model)) {
    return said;
  }
  return undefined;
}

export function AssignmentForm({ view, models }: { view: Configuration; models: Models }) {
  const [purpose, setPurpose] = useDraft<Purpose>("models:purpose", "DISCOVERY", { unsaved: false });
  const [choices, setChoices, clear] = useDraft("models:choices", EMPTY);
  const { texts, PURPOSE } = useModelWords();
  const t = texts.assign;
  const put = (at: number, part: Partial<Choice>) =>
    setChoices(choices.map((choice, index) => (index === at ? { ...choice, ...part } : choice)));
  const known = (connectionId: string) => {
    const provider = view.connections.find((item) => item.connection_id === connectionId)?.provider;
    return view.providers.find((item) => item.provider === provider)?.known_models ?? [];
  };

  return (
    <section className="panel">
      <h2>{t.title}</h2>
      <p>{t.intro}</p>
      <SelectField
        label={t.purpose}
        value={purpose}
        options={view.purposes.map((item) => [item, PURPOSE[item]] as const)}
        onChange={(value) => setPurpose(value as Purpose)}
      />
      {PLACES.map((key, at) => {
        const place = t.places[key];
        const choice = choices[at] ?? { connection_id: "", model: "" };
        const names = known(choice.connection_id);
        return (
          <fieldset key={key}>
            <legend>{place}</legend>
            <SelectField
              label={t.placeProvider(place)}
              value={choice.connection_id}
              options={[
                ["", t.none],
                ...view.connections.map((item) => [item.connection_id, item.connection_id] as const),
              ]}
              onChange={(connectionId) => put(at, { connection_id: connectionId })}
            />
            <TextField
              label={t.placeModel(place)}
              hint={names.length ? t.known(names.join(", ")) : undefined}
              value={choice.model}
              onChange={(model) => put(at, { model })}
              maxLength={200}
            />
          </fieldset>
        );
      })}
      <Button
        authority="L2"
        disabledReason={view.can_change ? missing(choices, t.missing) : texts.needsAdmin}
        onClick={() => models.assign(purpose, chosen(choices), clear)}
      >
        {t.submit}
      </Button>
    </section>
  );
}
