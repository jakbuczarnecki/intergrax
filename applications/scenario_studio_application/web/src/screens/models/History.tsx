// Who changed the configuration, when, and what.
import { Table } from "../../components/Table";
import { ServerCode } from "../shared/ServerCode";
import { useWords } from "../shared/words";
import { useModelWords, type Change } from "./words";

/** A purpose is a code of the server; the other targets are the name a person gave to a provider. */
const target = (row: Change, purposes: Readonly<Record<string, string>>) =>
  purposes[row.changed_target] ??
  (row.change.startsWith("PURPOSE_") ? <ServerCode value={row.changed_target} /> : row.changed_target);

export function History({ changes }: { changes: readonly Change[] }) {
  const { texts, PURPOSE, CHANGE } = useModelWords();
  const t = texts.history;
  const { when, who } = useWords();
  return (
    <section className="panel">
      <h2>{t.title}</h2>
      <Table
        caption={t.caption}
        rows={changes}
        rowKey={(row) => String(row.version)}
        emptyText={t.empty}
        columns={[
          { header: t.version, cell: (row) => row.version },
          { header: t.when, cell: (row) => when(row.changed_at) },
          { header: t.who, cell: (row) => who(row.changed_by) },
          { header: t.what, cell: (row) => (
              <>
                {CHANGE[row.change]}: {target(row, PURPOSE)}
              </>
            ),
          },
        ]}
      />
    </section>
  );
}
