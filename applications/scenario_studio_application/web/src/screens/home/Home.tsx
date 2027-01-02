// SCR-01 Scenario home: the server's list, and a way back into each scenario.
import { homeTexts } from "../../language/catalog/home";
import { useTexts } from "../../language/context";
import { useCallback, useMemo, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router";
import { Disclosure } from "../../components/Disclosure";
import { TextField } from "../../components/TextField";
import { useSession } from "../../auth/session";
import { Button } from "../../components/Button";
import { Table } from "../../components/Table";
import { NeedsWorkspace, Load } from "../shared/parts";
import { listScenarios } from "../shared/reads";
import type { ScenarioSummary } from "../shared/types";
import { useLatest } from "../shared/hooks";
import { useWords } from "../shared/words";

function Named({ row }: { row: ScenarioSummary }) {
  const t = useTexts(homeTexts);
  return (
    <>
      <span className="user-text">{row.title ?? t.noTitle}</span>
      <br />
      <span className="muted">{t.id(row.scenario_id)}</span>
    </>
  );
}

export function Home() {
  const { client, workspace } = useSession();
  const t = useTexts(homeTexts);
  const { reasonWords, stateWords, when, who } = useWords();
  const door = useMemo(() => ({ client, workspace }), [client, workspace]);
  const navigate = useNavigate();
  const [pages, setPages] = useState<(string | null)[]>([null]);
  const [scenarioId, setScenarioId] = useState("");
  const id = scenarioId.trim();
  const after = pages.at(-1) ?? null;
  const load = useCallback(() => listScenarios(door, after), [door, after]);
  const list = useLatest(workspace ? load : undefined);

  function open(event: FormEvent) {
    event.preventDefault();
    if (id) {
      navigate(`/scenarios/${encodeURIComponent(id)}`);
    }
  }

  return (
    <section className="panel">
      <h1>{t.heading}</h1>
      <p>
        <Link to="/new">{t.newScenario}</Link>
      </p>
      {workspace ? (
        <Load retry={false} state={list} label={t.theScenarios}>
          {(page) => (
            <>
              <Table
                caption={t.caption}
                rows={page.scenarios}
                rowKey={(row) => row.scenario_id}
                emptyText={t.empty}
                columns={[
                  { header: t.scenario, cell: (row) => <Named row={row} /> },
                  { header: t.state, cell: (row) => stateWords(row.state) },
                  { header: t.lastStep, cell: (row) => (row.last_step ? reasonWords(row.last_step) : t.notRecorded) },
                  { header: t.lastActor, cell: (row) => who(row.last_actor) },
                  { header: t.updated, cell: (row) => when(row.updated_at) },
                  {
                    header: t.action,
                    cell: (row) => (
                      <>
                      <Link to={`/scenarios/${encodeURIComponent(row.scenario_id)}`}>
                        {t.resume} <span className="visually-hidden">{row.title ?? row.scenario_id}</span>
                      </Link>{" "}
                      <Link to={`/scenarios/${encodeURIComponent(row.scenario_id)}/path`}>
                        {t.path} <span className="visually-hidden">{row.title ?? row.scenario_id}</span>
                      </Link>
                      </>
                    ),
                  },
                ]}
              />
              {pages.length > 1 ? <Button onClick={() => setPages(pages.slice(0, -1))}>{t.previousPage}</Button> : null}
              {page.next_after_scenario_id ? (
                <Button onClick={() => setPages([...pages, page.next_after_scenario_id])}>{t.nextPage}</Button>
              ) : null}
            </>
          )}
        </Load>
      ) : (
        <NeedsWorkspace />
      )}
      <Disclosure summary={t.openById}>
        <form onSubmit={open} noValidate>
          <TextField label={t.scenarioId} type="text" value={scenarioId} onChange={setScenarioId} />
          <Button type="submit" disabledReason={id ? undefined : t.enterId}>
            {t.open}
          </Button>
        </form>
      </Disclosure>
    </section>
  );
}
