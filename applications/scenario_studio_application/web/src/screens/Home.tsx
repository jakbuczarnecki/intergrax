import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router";
import { Button } from "../components/Button";
import { Field } from "../components/Field";
import { stepPath } from "../shell/steps";

export function Home() {
  const navigate = useNavigate();
  const [scenarioId, setScenarioId] = useState("");
  const id = scenarioId.trim();

  function open(event: FormEvent) {
    event.preventDefault();
    if (id) {
      navigate(stepPath(id, "describe"));
    }
  }

  return (
    <section className="panel">
      <h1>Scenarios</h1>
      <p>The scenario list is not built yet. You can open a scenario by its ID.</p>
      <form onSubmit={open} noValidate>
        <Field label="Scenario ID">
          {(control) => (
            <input {...control} type="text" value={scenarioId} onChange={(event) => setScenarioId(event.target.value)} />
          )}
        </Field>
        <Button type="submit" disabledReason={id ? undefined : "Enter a scenario ID."}>
          Open
        </Button>
      </form>
    </section>
  );
}
