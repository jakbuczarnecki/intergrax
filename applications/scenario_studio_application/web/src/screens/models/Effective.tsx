// Which model each purpose asks now, and in what order another one replaces it.
import { Button } from "../../components/Button";
import { Table } from "../../components/Table";
import { NEEDS_ADMIN, DATA_CLASS, PURPOSE, SOURCE, type Configuration } from "./words";
import type { Models } from "./useModels";

type Effective = Configuration["effective"][number];

function chain(row: Effective): string {
  return row.models.map((model) => `${model.model} (${model.provider})`).join(", then ") || "none";
}

function classes(row: Effective): string {
  // The narrowest member of the chain decides: every member has to be allowed.
  const [first, ...rest] = row.models;
  if (!first || row.source !== "CONFIGURATION") {
    return "not restricted here";
  }
  const shared = first.data_classes.filter((item) => rest.every((model) => model.data_classes.includes(item)));
  return shared.map((item) => DATA_CLASS[item]).join(", ") || "none";
}

export function EffectiveModels({ view, models }: { view: Configuration; models: Models }) {
  return (
    <section className="panel">
      <h2>Models in use</h2>
      <Table
        caption="Effective configuration"
        rows={view.effective}
        rowKey={(row) => row.purpose}
        emptyText="No purpose."
        columns={[
          { header: "Purpose", cell: (row) => PURPOSE[row.purpose] },
          { header: "Set by", cell: (row) => SOURCE[row.source] },
          { header: "Models, in order of replacement", cell: chain },
          { header: "Data that may be sent", cell: classes },
          {
            header: "Change",
            cell: (row) =>
              row.source === "CONFIGURATION" ? (
                <Button
                  authority="L2"
                  disabledReason={view.can_change ? undefined : NEEDS_ADMIN}
                  onClick={() => models.unassign(row.purpose)}
                >
                  Remove assignment
                </Button>
              ) : null,
          },
        ]}
      />
      <p className="muted">
        {view.version === 0 ? "Nothing is configured yet." : `Configuration version ${view.version}.`} Money spent is not
        measured, and no cost limit exists; each provider is limited by its time, retries and reply length.
      </p>
    </section>
  );
}
