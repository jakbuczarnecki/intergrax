// The decision of a person: a choice, a reason and a confirmation that repeats the loss that was seen.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Dialog } from "../../components/Dialog";
import { RadioGroup } from "../../components/RadioGroup";
import { TextArea } from "../../components/TextArea";
import { opportunityTexts } from "../../language/catalog/screens/opportunities";
import { useTexts } from "../../language/context";
import { useDraft } from "../shared/drafts";
import { amountsText } from "./parts";
import type { Choice, Entry, Opportunities } from "./useOpportunities";

const LIMIT = 1000;

export function Decide({ entry, model }: { entry: Entry; model: Opportunities }) {
  const t = useTexts(opportunityTexts);
  const d = t.decide;
  const id = entry.opportunity_id;
  const [choice, setChoice] = useDraft<Choice>(`opportunity choice:${id}`, "ACCEPTED");
  const [reason, setReason, clearReason] = useDraft(`opportunity reason:${id}`, "");
  const [asked, setAsked] = useState(false);
  const text = reason.trim();

  function confirm() {
    setAsked(false);
    model.decide(id, choice, text, d.done, clearReason);
  }

  return (
    <section aria-label={d.title}>
      <h3>{d.title}</h3>
      <RadioGroup
        legend={d.legend}
        name={`choice-${id}`}
        value={choice}
        options={[
          ["ACCEPTED", d.ACCEPTED],
          ["DECLINED", d.DECLINED],
        ]}
        onChange={(value) => setChoice(value as Choice)}
      />
      <TextArea
        label={d.reason}
        rows={3}
        maxLength={LIMIT}
        value={reason}
        readOnly={model.action.busy}
        onChange={setReason}
      />
      <Button authority="L2" disabledReason={text ? undefined : d.reasonMissing} onClick={() => setAsked(true)}>
        {d.button}
      </Button>
      <Dialog open={asked} title={d.confirmTitle} onClose={() => setAsked(false)}>
        <p>{d.confirmText(d[choice], amountsText(entry.amounts, t.noAmount))}</p>
        <Button onClick={confirm}>{d.confirm}</Button>
      </Dialog>
    </section>
  );
}
