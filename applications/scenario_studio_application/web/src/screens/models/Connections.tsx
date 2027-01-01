// The stored providers, each with its limits and a connection test.
import { Button } from "../../components/Button";
import { Table } from "../../components/Table";
import { TextField } from "../../components/TextField";
import { useDraft } from "../shared/drafts";
import type { Models } from "./useModels";
import { DATA_CLASS, NEEDS_ADMIN, type Configuration, type Connection } from "./words";

function RowActions({ row, view, models }: { row: Connection; view: Configuration; models: Models }) {
  const [model, setModel] = useDraft(`models test ${row.connection_id}`, "", { unsaved: false });
  const refused = view.can_change ? undefined : NEEDS_ADMIN;
  return (
    <>
      <TextField label={`Model to test at ${row.connection_id}`} value={model} onChange={setModel} maxLength={200} />
      <Button
        authority="L2"
        disabledReason={refused ?? (model.trim() ? undefined : "Name a model first.")}
        onClick={() => models.test(row.connection_id, model.trim())}
      >
        Test connection
      </Button>
      <Button authority="L2" disabledReason={refused} onClick={() => models.remove(row.connection_id)}>
        Remove {row.connection_id}
      </Button>
    </>
  );
}

export function Connections({ view, models }: { view: Configuration; models: Models }) {
  return (
    <section className="panel">
      <h2>Providers</h2>
      <Table
        caption="Stored providers"
        rows={view.connections}
        rowKey={(row) => row.connection_id}
        emptyText="No provider is stored."
        columns={[
          { header: "Name", cell: (row) => row.connection_id },
          { header: "Provider", cell: (row) => row.provider },
          { header: "Address", cell: (row) => row.endpoint ?? "provider default" },
          { header: "Key reference", cell: (row) => row.key_reference ?? "platform default" },
          { header: "Allowed data", cell: (row) => row.data_classes.map((item) => DATA_CLASS[item]).join(", ") },
          {
            header: "Limits",
            cell: (row) =>
              `${row.timeout_seconds} s, ${row.max_retries} retries, ${row.max_output_tokens} tokens per reply`,
          },
          { header: "Actions", cell: (row) => <RowActions row={row} view={view} models={models} /> },
        ]}
      />
    </section>
  );
}
