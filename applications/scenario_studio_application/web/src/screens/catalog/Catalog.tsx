// SCR-16: the catalog sidecar entries. Metadata only.
import { catalogTexts } from "../../language/catalog/home";
import { useTexts } from "../../language/context";
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import type { Schemas } from "../shared/api";
import { useLoad } from "../shared/hooks";
import { Code, Load } from "../shared/parts";
import { useWords } from "../shared/words";
import { useSession } from "../../auth/session";

export function Catalog() {
  const { levelWords } = useWords();
  const t = useTexts(catalogTexts);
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
    <section aria-label={t.heading}>
      <h1>{t.heading}</h1>
      <p>{t.intro}</p>
      <Load state={catalog} label={t.theCatalog}>
        {(entries) =>
          entries.length === 0 ? (
            <EmptyState title={t.emptyCatalog} />
          ) : (
            <Table
              caption={t.caption}
              rows={entries}
              rowKey={(row) => row.artifact_id}
              emptyText={t.noEntry}
              columns={[
                { header: t.title, cell: (row) => row.title },
                { header: t.summary, cell: (row) => row.summary },
                {
                  header: t.state,
                  cell: (row) => (
                    <>
                      <Code value={row.listing_state} />
                      {row.deprecation ? <p>{row.deprecation.reason}</p> : null}
                    </>
                  ),
                },
                { header: t.authority, cell: (row) => levelWords(row.max_authority_level) },
                { header: t.package, cell: (row) => `${row.package_id} ${row.package_version}` },
                { header: t.checksum, cell: (row) => <Digest value={row.package_checksum} /> },
                { header: t.entryDigest, cell: (row) => <Digest value={row.canonical_digest} /> },
                { header: t.tags, cell: (row) => row.tags.join(", ") },
              ]}
            />
          )
        }
      </Load>
    </section>
  );
}
