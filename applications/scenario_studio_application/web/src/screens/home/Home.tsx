// SCR-01 Scenario home: the server's list, and a way back into each scenario.
import { useCallback, useMemo, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router";
import { useSession } from "../../auth/session";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { Table } from "../../components/Table";
import { NeedsWorkspace, Ready } from "../common-c/parts";
import { listScenarios } from "../common-c/reads";
import { useLoad } from "../common-c/useLoad";
import { stateWords, when, who } from "../common-c/words";

export function Home() {
  const { client, workspace } = useSession();
  const door = useMemo(() => ({ client, workspace }), [client, workspace]);
  const navigate = useNavigate();
  const [pages, setPages] = useState<(string | null)[]>([null]);
  const [scenarioId, setScenarioId] = useState("");
  const id = scenarioId.trim();
  const after = pages.at(-1) ?? null;
  const load = useCallback(() => listScenarios(door, after), [door, after]);
  const list = useLoad(workspace ? load : undefined);

  function open(event: FormEvent) {
    event.preventDefault();
    if (id) {
      navigate(`/scenarios/${encodeURIComponent(id)}`);
    }
  }

  return (
    <section className="panel">
      <h1>Scenarios</h1>
      <p>
        <Link to="/new">New scenario</Link>
      </p>
      {workspace ? (
        <Ready load={list} label="the scenarios">
          {(page) => (
            <>
              <Table
                caption="Scenarios of this workspace"
                rows={page.scenarios}
                rowKey={(row) => row.scenario_id}
                emptyText="This workspace has no scenario yet. Start with New scenario."
                columns={[
                  { header: "Scenario", cell: (row) => row.scenario_id },
                  { header: "State", cell: (row) => stateWords(row.state) },
                  { header: "Last step", cell: (row) => row.last_step ?? "not recorded" },
                  { header: "Last actor", cell: (row) => who(row.last_actor) },
                  { header: "Updated", cell: (row) => when(row.updated_at) },
                  {
                    header: "Action",
                    cell: (row) => (
                      <Link to={`/scenarios/${encodeURIComponent(row.scenario_id)}`}>
                        Resume <span className="visually-hidden">{row.scenario_id}</span>
                      </Link>
                    ),
                  },
                ]}
              />
              <p className="muted">The service gives no scenario name, so the ID is shown.</p>
              {pages.length > 1 ? <Button onClick={() => setPages(pages.slice(0, -1))}>Previous page</Button> : null}
              {page.next_after_scenario_id ? (
                <Button onClick={() => setPages([...pages, page.next_after_scenario_id])}>Next page</Button>
              ) : null}
            </>
          )}
        </Ready>
      ) : (
        <NeedsWorkspace />
      )}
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
