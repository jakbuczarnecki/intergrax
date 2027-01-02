// What the diagnosis cannot know about the scenario that answers an accepted opportunity.
import { Button } from "../../components/Button";
import { SelectField } from "../../components/SelectField";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { opportunityTexts } from "../../language/catalog/screens/opportunities";
import { useLanguage, useTexts } from "../../language/context";
import { useDraft } from "../shared/drafts";
import type { Entry, Opening, Opportunities } from "./useOpportunities";

type Classification = Opening["data_classification"];

export function OpenScenario({ entry, model }: { entry: Entry; model: Opportunities }) {
  const t = useTexts(opportunityTexts).scenario;
  const { language } = useLanguage();
  const id = entry.opportunity_id;
  const [scenarioLanguage, setLanguage] = useDraft<string>(`opening language:${id}`, language, { unsaved: false });
  const [domain, setDomain, clearDomain] = useDraft(`opening domain:${id}`, "");
  const [objective, setObjective, clearObjective] = useDraft(`opening objective:${id}`, "");
  const [classification, setClassification] = useDraft<Classification>(`opening class:${id}`, "INTERNAL", {
    unsaved: false,
  });
  const missing = domain.trim() && objective.trim() ? undefined : t.missing;

  function send() {
    const order: Opening = {
      opportunity_id: id,
      language: scenarioLanguage,
      domain: domain.trim(),
      business_objective: objective.trim(),
      data_classification: classification,
    };
    model.open(order, t.done, () => {
      clearDomain();
      clearObjective();
    });
  }

  return (
    <section aria-label={t.formTitle}>
      <h3>{t.formTitle}</h3>
      <SelectField
        label={t.language}
        value={scenarioLanguage}
        options={[
          ["en", t.languages.en],
          ["pl", t.languages.pl],
        ]}
        onChange={setLanguage}
      />
      <TextField label={t.domain} value={domain} onChange={setDomain} />
      <TextArea label={t.objective} rows={3} value={objective} onChange={setObjective} />
      <SelectField
        label={t.classification}
        value={classification}
        options={(Object.keys(t.classes) as Classification[]).map((key) => [key, t.classes[key]] as const)}
        onChange={(value) => setClassification(value as Classification)}
      />
      <Button authority="L1" disabledReason={missing} onClick={send}>
        {t.button}
      </Button>
    </section>
  );
}
