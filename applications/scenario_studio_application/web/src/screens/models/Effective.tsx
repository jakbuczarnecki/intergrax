// Which model each purpose asks now, and in what order another one replaces it.
import { Button } from "../../components/Button";
import { Table } from "../../components/Table";
import { useModelWords, type Configuration } from "./words";
import type { Models } from "./useModels";

type Effective = Configuration["effective"][number];

type Words = ReturnType<typeof useModelWords>;

function chain(row: Effective, { texts }: Words): string {
  const t = texts.effective;
  return row.models.map((model) => `${model.model} (${model.provider})`).join(t.then) || t.none;
}

function classes(row: Effective, { texts, DATA_CLASS }: Words): string {
  // The narrowest member of the chain decides: every member has to be allowed.
  const [first, ...rest] = row.models;
  if (!first || row.source !== "CONFIGURATION") {
    return texts.effective.notRestricted;
  }
  const shared = first.data_classes.filter((item) => rest.every((model) => model.data_classes.includes(item)));
  return shared.map((item) => DATA_CLASS[item]).join(", ") || texts.effective.none;
}

export function EffectiveModels({ view, models }: { view: Configuration; models: Models }) {
  const said = useModelWords();
  const { texts, PURPOSE, SOURCE } = said;
  const t = texts.effective;
  return (
    <section className="panel">
      <h2>{t.title}</h2>
      <Table
        caption={t.caption}
        rows={view.effective}
        rowKey={(row) => row.purpose}
        emptyText={t.empty}
        columns={[
          { header: t.purpose, cell: (row) => PURPOSE[row.purpose] },
          { header: t.setBy, cell: (row) => SOURCE[row.source] },
          { header: t.models, cell: (row) => chain(row, said) },
          { header: t.data, cell: (row) => classes(row, said) },
          {
            header: t.change,
            cell: (row) =>
              row.source === "CONFIGURATION" ? (
                <Button
                  authority="L2"
                  disabledReason={view.can_change ? undefined : texts.needsAdmin}
                  onClick={() => models.unassign(row.purpose)}
                >
                  {t.remove}
                </Button>
              ) : null,
          },
        ]}
      />
      <p className="muted">
        {view.version === 0 ? t.nothing : t.version(view.version)} {t.money}
      </p>
    </section>
  );
}
