// Publishing one result of the scenario from a file.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Checkbox } from "../../components/Checkbox";
import { FileField } from "../../components/FileField";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { resultsTexts } from "../../language/catalog/screens/results";
import { useTexts } from "../../language/context";
import type { Schemas } from "../shared/api";
import { useDraft } from "../shared/drafts";

export interface Publication {
  output_id: string;
  result_key: string;
  file: File;
  data_origin: Schemas["PublishResultCommand"]["data_origin"];
  simulated: boolean;
  replaces_version: number | null;
}

const EMPTY = { output: "", key: "", replaces: "" };

export function Publish({ scenarioId, onPublish }: { scenarioId: string; onPublish: (item: Publication) => void }) {
  const t = useTexts(resultsTexts).publish;
  const [typed, setTyped] = useDraft(`publish-result:${scenarioId}`, EMPTY);
  const [file, setFile] = useState<File>();
  const [origin, setOrigin] = useState<Publication["data_origin"]>("SYNTHETIC");
  const [simulated, setSimulated] = useState(false);
  const synthetic = origin === "SYNTHETIC";
  const ready = Boolean(typed.output.trim() && typed.key.trim() && file);
  const replaces = /^[1-9][0-9]{0,8}$/.test(typed.replaces.trim()) ? Number(typed.replaces) : null;

  return (
    <section aria-label={t.title} className="panel">
      <h2>{t.title}</h2>
      <TextField label={t.output} value={typed.output} onChange={(output) => setTyped({ ...typed, output })} />
      <TextField label={t.key} hint={t.keyHint} value={typed.key} onChange={(key) => setTyped({ ...typed, key })} />
      <FileField label={t.file} onFile={setFile} />
      <SelectField
        label={t.origin}
        value={origin}
        options={Object.entries(t.origins)}
        onChange={(value) => setOrigin(value as Publication["data_origin"])}
      />
      {synthetic ? (
        <p>{t.syntheticRule}</p>
      ) : (
        <Checkbox className="check" checked={simulated} onChange={setSimulated}>
          {t.simulated}
        </Checkbox>
      )}
      <TextField
        label={t.replaces}
        hint={t.replacesHint}
        inputMode="numeric"
        value={typed.replaces}
        onChange={(value) => setTyped({ ...typed, replaces: value })}
      />
      <p>
        <Button
          authority="L1"
          disabledReason={ready ? undefined : t.missing}
          onClick={() => {
            if (file) {
              onPublish({
                output_id: typed.output.trim(),
                result_key: typed.key.trim(),
                file,
                data_origin: origin,
                simulated: synthetic || simulated,
                replaces_version: replaces,
              });
            }
          }}
        >
          {t.button}
        </Button>
      </p>
    </section>
  );
}
