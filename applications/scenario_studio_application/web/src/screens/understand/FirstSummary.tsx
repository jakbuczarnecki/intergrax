import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { useDraft } from "../shared/drafts";
import { Preview } from "../shared/Preview";
import { ActionFeedback } from "../shared/parts";
import { type Action } from "../shared/hooks";
import { type Door } from "../shared/reads";
import type { Discovery } from "../shared/types";
import { Source } from "../shared/statements";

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
      <h2>What the interview holds</h2>
      <ul>
        {discovery.inferred_facts.map((fact) => (
          <li key={fact.fact_id}>
            <Source source={fact.source} /> <span className="user-text">{fact.statement}</span>
          </li>
        ))}
      </ul>
      <p>
        No summary is recorded yet. Writing version 1 records it and moves the scenario on; every statement in it can
        then be corrected, and each correction is a new version.
      </p>
      <TextField
        label="Short technical name"
        hint="Lower-case letters, digits and underscores, for example invoice_check."
        type="text"
        value={slug}
        readOnly={action.busy}
        onChange={setSlug}
      />
      <Preview door={door} scenarioId={discovery.scenario_id} slug={slug.trim()} edits={null} />
      <Button type="submit" disabledReason={slug.trim() && !action.busy ? undefined : "Enter a short technical name."}>
        Write the summary
      </Button>
      <ActionFeedback banner action={action} />
    </form>
  );
}
