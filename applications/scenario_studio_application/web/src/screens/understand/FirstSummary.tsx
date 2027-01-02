import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { useDraft } from "../shared/drafts";
import { Preview } from "../shared/Preview";
import { ActionFeedback } from "../shared/parts";
import { type Action } from "../shared/hooks";
import { type Door } from "../shared/reads";
import type { Discovery } from "../shared/types";
import { Source } from "../shared/statements";
import { understandScreenTexts } from "../../language/catalog/screens/understand";
import { useTexts } from "../../language/context";

export function Compose({
  door,
  discovery,
  save,
  action,
}: {
  door: Door;
  discovery: Discovery;
  save: (slug: string, saved: () => void) => void;
  action: Action;
}) {
  const [slug, setSlug, clearSlug] = useDraft(`slug:${discovery.scenario_id}`, "");
  const t = useTexts(understandScreenTexts).compose;
  return (
    <form
      noValidate
      onSubmit={(event) => {
        event.preventDefault();
        if (slug.trim()) {
          save(slug.trim(), clearSlug);
        }
      }}
    >
      <h2>{t.title}</h2>
      <ul>
        {discovery.inferred_facts.map((fact) => (
          <li key={fact.fact_id}>
            <Source source={fact.source} /> <span className="user-text">{fact.statement}</span>
          </li>
        ))}
      </ul>
      <p>{t.none}</p>
      <TextField
        label={t.name}
        hint={t.nameHint}
        type="text"
        value={slug}
        readOnly={action.busy}
        onChange={setSlug}
      />
      <Preview door={door} scenarioId={discovery.scenario_id} slug={slug.trim()} edits={null} />
      <Button type="submit" disabledReason={slug.trim() && !action.busy ? undefined : t.enterName}>
        {t.write}
      </Button>
      <ActionFeedback banner action={action} />
    </form>
  );
}
