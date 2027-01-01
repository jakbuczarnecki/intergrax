// Who changed the configuration, when, and what.
import { Table } from "../../components/Table";
import { when, who } from "../shared/words";
import { CHANGE, PURPOSE, type Change, type Purpose } from "./words";

const target = (row: Change) => PURPOSE[row.changed_target as Purpose] ?? row.changed_target;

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
          { header: "What", cell: (row) => `${CHANGE[row.change]}: ${target(row)}` },
        ]}
      />
    </section>
  );
}
