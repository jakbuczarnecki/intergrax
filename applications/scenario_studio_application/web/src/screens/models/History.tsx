// Who changed the configuration, when, and what.
import { Table } from "../../components/Table";
import { ServerCode } from "../shared/ServerCode";
import { when, who } from "../shared/words";
import { CHANGE, PURPOSE, type Change, type Purpose } from "./words";

/** A purpose is a code of the server; the other targets are the name a person gave to a provider. */
const target = (row: Change) =>
  PURPOSE[row.changed_target as Purpose] ??
  (row.change.startsWith("PURPOSE_") ? <ServerCode value={row.changed_target} /> : row.changed_target);

export function History({ changes }: { changes: readonly Change[] }) {
  return (
    <section className="panel">
      <h2>History of changes</h2>
      <Table
        caption="Changes, newest first"
        rows={changes}
        rowKey={(row) => String(row.version)}
        emptyText="No change yet."
        columns={[
          { header: "Version", cell: (row) => row.version },
          { header: "When", cell: (row) => when(row.changed_at) },
          { header: "Who", cell: (row) => who(row.changed_by) },
          { header: "What", cell: (row) => (
              <>
                {CHANGE[row.change]}: {target(row)}
              </>
            ),
          },
        ]}
      />
    </section>
  );
}
