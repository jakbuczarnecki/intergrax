// Declaring that one scenario reuses a connection another scenario qualified.
import { useState } from "react";
import { Button } from "../../components/Button";
import { Checkbox } from "../../components/Checkbox";
import { Disclosure } from "../../components/Disclosure";
import { SelectField } from "../../components/SelectField";
import { registerTexts } from "../../language/catalog/screens/register";
import { useTexts } from "../../language/context";
import type { Source } from "./records";

interface Props {
  scenarioId: string;
  sources: readonly Source[];
  onDeclare: (source: Source, operationIds: string[]) => void;
}

export function Reuse({ scenarioId, sources, onDeclare }: Props) {
  const t = useTexts(registerTexts);
  const [key, setKey] = useState("");
  const [unticked, setUnticked] = useState<readonly string[]>([]);
  const source = sources.find((item) => item.key === key) ?? sources[0];
  const operations = source ? source.used.operation_ids.filter((id) => !unticked.includes(id)) : [];

  return (
    <Disclosure summary={`${t.reuse.title} (${scenarioId})`}>
      <p>{t.reuse.intro}</p>
      {source ? (
        <>
          <SelectField
            label={t.reuse.source}
            value={source.key}
            options={sources.map((item) => [
              item.key,
              `${item.used.system_name ?? item.used.system_id} (${item.scenarioId})`,
            ])}
            onChange={(chosen) => {
              setKey(chosen);
              setUnticked([]);
            }}
          />
          <fieldset>
            <legend>{t.reuse.operations}</legend>
            {source.used.operation_ids.map((id) => (
              <Checkbox
                key={id}
                className="check"
                checked={!unticked.includes(id)}
                onChange={(checked) =>
                  setUnticked(checked ? unticked.filter((item) => item !== id) : [...unticked, id])
                }
              >
                {id}
              </Checkbox>
            ))}
          </fieldset>
          <p>
            <Button
              authority="L1"
              disabledReason={operations.length ? undefined : t.reuse.missing}
              onClick={() => onDeclare(source, operations)}
            >
              {t.reuse.button}
            </Button>
          </p>
        </>
      ) : (
        <p>{t.reuse.nothing}</p>
      )}
    </Disclosure>
  );
}
