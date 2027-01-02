// The recorded replays of the scenario on past data.
import { Table } from "../../components/Table";
import { monitoringTexts } from "../../language/catalog/screens/monitoring";
import { useLanguage, useTexts } from "../../language/context";
import { formatMoment, formatNumber } from "../../language/format";
import type { Schemas } from "../shared/api";
import { Tech } from "../shared/parts";
import { useWords } from "../shared/words";

export type BackTest = Schemas["BackTestRecord"];

export function BackTests({ records }: { records: readonly BackTest[] }) {
  const t = useTexts(monitoringTexts);
  const { language } = useLanguage();
  const { words } = useWords();
  const s = t.backTests;
  return (
    <section aria-label={s.title} className="panel">
      <h2>{s.title}</h2>
      <p>{s.note}</p>
      <Table
        caption={s.title}
        emptyText={s.empty}
        rows={records}
        rowKey={(item) => item.artifact_id}
        columns={[
          { header: s.columns.run, cell: (item) => formatMoment(language, item.created_at) },
          { header: s.columns.dataset, cell: (item) => <code>{item.dataset_id}</code> },
          { header: s.columns.moments, cell: (item) => formatNumber(language, item.steps.length) },
          { header: s.columns.same, cell: (item) => (item.compared_with ? words(item.reproducibility) : s.first) },
          {
            header: s.columns.differing,
            cell: (item) => (item.differing_moments.length ? item.differing_moments.join(", ") : s.none),
          },
        ]}
      />
      {records.length ? (
        <Tech>
          {records.map((item) => (
            <p key={item.artifact_id}>
              {s.measuredAt} <code>{item.measurement_sha}</code>
            </p>
          ))}
        </Tech>
      ) : null}
    </section>
  );
}
