// SCR-16: the catalog sidecar entries. Metadata only.
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import { lifecycleHead, seal, type Schemas } from "../shared/api";
import { useLoad } from "../shared/hooks";
import { Code, Load, NotAvailable } from "../shared/parts";
import { words } from "../shared/words";
import { useSession } from "../../auth/session";

type Answer = { entries: Schemas["ScenarioCatalogEntry"][] } | { unavailable: string };

export function Catalog() {
  const { client, workspace } = useSession();
  const catalog = useLoad<Answer>(`catalog ${workspace}`, async () => {
    // The request must name the tenant; only a stored record tells it.
    const { record: list } = await client.call(
      "list_scenarios",
      { workspace_id: workspace, after_scenario_id: null, limit: 1 },
      { workspace },
    );
    const [first] = list.scenarios;
    const head = first ? await lifecycleHead({ client, workspace, scenarioId: first.scenario_id }) : null;
    if (!head) {
      return { unavailable: "The workspace has no scenario yet, and the catalog request needs one to name the tenant." };
    }
    const request = await seal({
      schema_version: "sfx.catalog_list_request.v1" as const,
      tenant_id: head.tenant_id,
      workspace_id: workspace,
      tag: null,
    });
    const { record } = await client.call("catalog_list", request, { workspace });
    return { entries: record.entries };
  });

  return (
    <section aria-label="Catalog">
      <h1>Catalog</h1>
      <p>Metadata only: an entry never says what a run did. Listed packages are certified for the sandbox only.</p>
      <Load state={catalog} label="the catalog">
        {(answer) =>
          "unavailable" in answer ? (
            <NotAvailable what="Catalog" why={answer.unavailable} />
          ) : answer.entries.length === 0 ? (
            <EmptyState title="The catalog is empty" />
          ) : (
            <Table
              caption="Catalog entries"
              rows={answer.entries}
              rowKey={(row) => row.artifact_id}
              emptyText="No entry."
              columns={[
                { header: "Title", cell: (row) => row.title },
                { header: "Summary", cell: (row) => row.summary },
                {
                  header: "State",
                  cell: (row) => (
                    <>
                      <Code value={row.listing_state} />
                      {row.deprecation ? <p>{row.deprecation.reason}</p> : null}
                    </>
                  ),
                },
                { header: "Highest authority", cell: (row) => words(row.max_authority_level) },
                { header: "Package", cell: (row) => `${row.package_id} ${row.package_version}` },
                { header: "Package checksum", cell: (row) => <Digest value={row.package_checksum} /> },
                { header: "Entry digest", cell: (row) => <Digest value={row.canonical_digest} /> },
                { header: "Tags", cell: (row) => row.tags.join(", ") },
              ]}
            />
          )
        }
      </Load>
    </section>
  );
}
