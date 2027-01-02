// The stored providers, each with its limits and a connection test.
import { Button } from "../../components/Button";
import { Table } from "../../components/Table";
import { TextField } from "../../components/TextField";
import { useDraft } from "../shared/drafts";
import type { Models } from "./useModels";
import { useModelWords, type Configuration, type Connection } from "./words";

function RowActions({ row, view, models }: { row: Connection; view: Configuration; models: Models }) {
  const [model, setModel] = useDraft(`models:test:${row.connection_id}`, "", { unsaved: false });
  const { texts } = useModelWords();
  const t = texts.providers;
  const refused = view.can_change ? undefined : texts.needsAdmin;
  return (
    <>
      <TextField label={t.modelToTest(row.connection_id)} value={model} onChange={setModel} maxLength={200} />
      <Button
        authority="L2"
        disabledReason={refused ?? (model.trim() ? undefined : t.nameModelFirst)}
        onClick={() => models.test(row.connection_id, model.trim())}
      >
        {t.test}
      </Button>
      <Button authority="L2" disabledReason={refused} onClick={() => models.remove(row.connection_id)}>
        {t.remove(row.connection_id)}
      </Button>
    </>
  );
}

export function Connections({ view, models }: { view: Configuration; models: Models }) {
  const { texts, DATA_CLASS } = useModelWords();
  const t = texts.providers;
  return (
    <section className="panel">
      <h2>{t.title}</h2>
      <Table
        caption={t.caption}
        rows={view.connections}
        rowKey={(row) => row.connection_id}
        emptyText={t.empty}
        columns={[
          { header: t.name, cell: (row) => row.connection_id },
          { header: t.provider, cell: (row) => row.provider },
          { header: t.address, cell: (row) => row.endpoint ?? t.providerDefault },
          { header: t.keyReference, cell: (row) => row.key_reference ?? t.platformDefault },
          { header: t.allowedData, cell: (row) => row.data_classes.map((item) => DATA_CLASS[item]).join(", ") },
          {
            header: t.limits,
            cell: (row) => t.limitsOf(row.timeout_seconds, row.max_retries, row.max_output_tokens),
          },
          { header: t.actions, cell: (row) => <RowActions row={row} view={view} models={models} /> },
        ]}
      />
    </section>
  );
}
