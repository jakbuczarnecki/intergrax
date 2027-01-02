// What the diagnosis cannot know about the scenario that answers an accepted opportunity, and the opening of it.
import { Button } from "../../components/Button";
import { SelectField } from "../../components/SelectField";
import { TextArea } from "../../components/TextArea";
import { TextField } from "../../components/TextField";
import { opportunityTexts } from "../../language/catalog/screens/opportunities";
import { useLanguage, useTexts } from "../../language/context";
import type { Schemas } from "./api";
import { useDraft } from "./drafts";

export type Opening = Omit<Schemas["OpenOpportunityScenarioCommand"], "workspace_id">;
type Classification = Opening["data_classification"];

export function OpenScenarioForm({
  opportunityId,
  open,
}: {
  opportunityId: string;
  /** `opened` drops what was typed; the caller calls it after the service answered. */
  open: (order: Opening, opened: () => void) => void;
}) {
  const t = useTexts(opportunityTexts).scenario;
  const { language } = useLanguage();
  const id = opportunityId;
  const [scenarioLanguage, setLanguage] = useDraft<string>(`opening-language:${id}`, language, { unsaved: false });
  const [domain, setDomain, clearDomain] = useDraft(`opening-domain:${id}`, "");
  const [objective, setObjective, clearObjective] = useDraft(`opening-objective:${id}`, "");
  const [classification, setClassification] = useDraft<Classification>(`opening-class:${id}`, "INTERNAL", {
    unsaved: false,
  });
  const missing = domain.trim() && objective.trim() ? undefined : t.missing;

  function send() {
    open(
      {
        opportunity_id: id,
        language: scenarioLanguage,
        domain: domain.trim(),
        business_objective: objective.trim(),
        data_classification: classification,
      },
      () => {
        clearDomain();
        clearObjective();
      },
    );
  }

  return (
    <section aria-label={`${t.formTitle} ${id}`}>
      <h3>{t.formTitle}</h3>
      <SelectField
        label={t.language}
        value={scenarioLanguage}
        // The language of the records of a scenario, not of the interface.
        options={Object.entries(t.languages)}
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
