// The ranking of the opportunities by the loss found, and the one the person looks at.
import { useState } from "react";
import { useSession } from "../../auth/session";
import { Button } from "../../components/Button";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import { opportunityTexts } from "../../language/catalog/screens/opportunities";
import { useTexts } from "../../language/context";
import { ActionFeedback, Load, NeedsWorkspace } from "../shared/parts";
import { ScreenIntro } from "../shared/ScreenIntro";
import { Detail } from "./Detail";
import { amountsText, StateChip } from "./parts";
import { byValue, useOpportunities, type Opportunities as Model, type Portfolio } from "./useOpportunities";

export function Opportunities() {
  const { workspace } = useSession();
  const t = useTexts(opportunityTexts);
  return (
    <section aria-label={t.title}>
      <h1>{t.title}</h1>
      <ScreenIntro question={t.question} next={t.next} />
      {workspace ? <Listed /> : <NeedsWorkspace />}
    </section>
  );
}

function Listed() {
  const model = useOpportunities();
  const t = useTexts(opportunityTexts);
  return (
    <>
      <ActionFeedback action={model.action} banner />
      <Load state={model.portfolio} label={t.theList}>
        {(portfolio) => <Ranking portfolio={portfolio} model={model} />}
      </Load>
    </>
  );
}

function Ranking({ portfolio, model }: { portfolio: Portfolio; model: Model }) {
  const t = useTexts(opportunityTexts);
  const [chosen, setChosen] = useState<string>();
  const { rows, ordered } = byValue(portfolio.entries);
  const notListed = portfolio.hypotheses ? <p className="muted">{t.notListed(portfolio.hypotheses)}</p> : null;
  if (rows.length === 0) {
    return (
      <>
        <EmptyState title={t.emptyTitle}>
          <p>{t.emptyText}</p>
        </EmptyState>
        {notListed}
      </>
    );
  }
  const entry = rows.find((item) => item.opportunity_id === chosen);
  return (
    <>
      <p>
        {t.valueNote} {ordered ? t.orderedByValue : t.orderNotByValue}
      </p>
      <p className="muted">{t.costNote}</p>
      <Table
        caption={t.caption}
        emptyText={t.emptyTable}
        rows={rows}
        rowKey={(row) => row.opportunity_id}
        columns={[
          { header: t.columns.opportunity, cell: (row) => <code>{row.opportunity_id}</code> },
          { header: t.columns.value, cell: (row) => amountsText(row.amounts, t.noAmount) },
          { header: t.columns.state, cell: (row) => <StateChip entry={row} /> },
          { header: t.columns.findings, cell: (row) => row.findings.length },
          {
            header: t.columns.open,
            cell: (row) => <Button onClick={() => setChosen(row.opportunity_id)}>{t.show(row.opportunity_id)}</Button>,
          },
        ]}
      />
      {notListed}
      {entry ? <Detail key={entry.opportunity_id} entry={entry} model={model} /> : null}
    </>
  );
}
