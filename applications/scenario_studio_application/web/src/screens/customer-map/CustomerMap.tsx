// The customer map: what runs for one customer, what is connected, what is withdrawn and what was measured.
import { useState } from "react";
import { useSession } from "../../auth/session";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Table } from "../../components/Table";
import { EmptyState } from "../../components/states";
import { mapTexts } from "../../language/catalog/screens/customerMap";
import { useTexts } from "../../language/context";
import { useLoad } from "../shared/hooks";
import { Load, NeedsWorkspace } from "../shared/parts";
import { ScreenIntro } from "../shared/ScreenIntro";
import { useWords } from "../shared/words";
import { Picture, Stopped } from "./Overview";
import { Rediagnosis } from "./Rediagnosis";
import { Tables } from "./Tables";
import { readMap, type CustomerMap as Map, type Result } from "./useCustomerMap";

export function CustomerMap() {
  const t = useTexts(mapTexts);
  const { client, workspace } = useSession();
  const state = useLoad(`map ${workspace}`, () => readMap(client, workspace));
  const broken = state.data?.links.some((link) => link.state !== "OK");
  return (
    <section aria-label={t.title}>
      <h1>{t.title}</h1>
      <ScreenIntro question={t.question} next={broken ? t.nextBroken : t.nextCalm} />
      {workspace ? (
        <Load state={state} label={t.what}>
          {(map) => <Content map={map} />}
        </Load>
      ) : (
        <NeedsWorkspace />
      )}
    </section>
  );
}

function Content({ map }: { map: Map }) {
  const t = useTexts(mapTexts);
  const [effect, setEffect] = useState<Result>();
  const empty = !map.scenarios.length && !map.uncovered_needs.length;
  return (
    <>
      {map.complete ? null : <Banner tone="warning">{t.incomplete}</Banner>}
      {empty ? (
        <EmptyState title={t.emptyTitle}>
          <p>{t.empty}</p>
        </EmptyState>
      ) : (
        <>
          <Picture map={map} />
          <Stopped map={map} />
          <Results map={map} choose={setEffect} />
          {effect ? (
            <Rediagnosis
              key={effect.artifact_ref.canonical_digest}
              effect={effect}
              scenarios={map.scenarios}
              close={() => setEffect(undefined)}
            />
          ) : null}
        </>
      )}
      <Tables map={map} />
    </>
  );
}

function Results({ map, choose }: { map: Map; choose: (effect: Result) => void }) {
  const t = useTexts(mapTexts);
  const { words } = useWords();
  const r = t.results;
  return (
    <>
      <Table
        caption={r.title}
        emptyText={r.empty}
        rows={map.results}
        rowKey={(row) => `${row.scenario_id} ${row.kind} ${row.artifact_ref.canonical_digest}`}
        columns={[
          { header: r.scenario, cell: (row) => row.scenario_id },
          { header: r.kind, cell: (row) => words(row.kind) },
          { header: r.version, cell: (row) => row.artifact_ref.version },
          { header: r.outcome, cell: (row) => (row.outcome ? words(row.outcome) : t.notStated) },
          {
            header: r.repeat,
            cell: (row) =>
              row.kind === "VALUE_MEASURED" ? <Button onClick={() => choose(row)}>{r.button}</Button> : null,
          },
        ]}
      />
      {map.results.some((row) => row.kind === "VALUE_MEASURED") ? null : <p className="muted">{r.noEffect}</p>}
    </>
  );
}
