// SCR-16: the catalog sidecar entries. Metadata only.
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import type { Schemas } from "../shared/api";
import { useLoad } from "../shared/hooks";
import { Code, Load } from "../shared/parts";
import { levelWords } from "../shared/words";
import { useSession } from "../../auth/session";

export function Catalog() {
  const { client, workspace } = useSession();
  const catalog = useLoad<Schemas["ScenarioCatalogEntry"][]>(`catalog ${workspace}`, async () => {
    const { record } = await client.call(
      "catalog_list",
      { schema_version: "sfx.catalog_list_request.v1", workspace_id: workspace, tag: null, include_retired: true },
      { workspace },
    );
    return record.entries;
  });

  return (
    <section aria-label="Catalog">
      <h1>Catalog</h1>
      <p>Metadata only: an entry never says what a run did. Listed packages are certified for the sandbox only.</p>
      <Load state={catalog} label="the catalog">
        {(entries) =>
          entries.length === 0 ? (
            <EmptyState title="The catalog is empty" />
          ) : (
            <Table
              caption="Catalog entries"
              rows={entries}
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
                { header: "Highest authority", cell: (row) => levelWords(row.max_authority_level) },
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
