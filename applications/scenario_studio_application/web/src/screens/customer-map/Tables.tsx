// The same content as the picture, as tables.
import { Table } from "../../components/Table";
import { mapTexts } from "../../language/catalog/screens/customerMap";
import { useTexts } from "../../language/context";
import { useWords } from "../shared/words";
import type { CustomerMap } from "./useCustomerMap";
import { ServiceSentence } from "../shared/ServiceSentence";

export function Tables({ map }: { map: CustomerMap }) {
  const t = useTexts(mapTexts);
  const { words } = useWords();
  const stated = (value: string | null | undefined) => (value ? words(value) : t.notStated);
  const list = (values: string[]) => (values.length ? values.join("; ") : t.none);
  const s = t.scenarios;
  return (
    <>
      <Table
        caption={s.title}
        emptyText={s.empty}
        rows={map.scenarios}
        rowKey={(row) => `${row.scenario_id} ${row.package_version}`}
        columns={[
          { header: s.scenario, cell: (row) => row.scenario_id },
          { header: s.version, cell: (row) => row.package_version ?? t.notStated },
          { header: s.state, cell: (row) => stated(row.lifecycle_state) },
          { header: s.listing, cell: (row) => stated(row.listing_state) },
          { header: s.owner, cell: (row) => row.customer_owner?.principal_id ?? t.notStated },
          { header: s.needs, cell: (row) => (row.needs ? list(row.needs.map((n) => n.description)) : t.notStated) },
          {
            header: s.produces,
            cell: (row) => (row.produces ? list(row.produces.map((n) => n.description)) : t.notStated),
          },
          {
            header: s.deployments,
            cell: (row) => list(row.deployments.map((d) => `${d.deployment_id} (${words(d.environment_class)})`)),
          },
          {
            header: s.integrations,
            cell: (row) =>
              list(
                row.integrations.map((i) =>
                  s.integration(
                    i.system_name ?? i.system_id,
                    words(i.basis),
                    s.connection[i.connection_state],
                    i.approved ? s.approved : s.notApproved,
                  ),
                ),
              ),
          },
        ]}
      />
      <Table
        caption={t.links.title}
        emptyText={t.links.empty}
        rows={map.links}
        rowKey={(row) => `${row.user_scenario_id} ${row.source_scenario_id} ${row.output_id}`}
        columns={[
          { header: t.links.user, cell: (row) => row.user_scenario_id },
          { header: t.links.source, cell: (row) => row.source_scenario_id },
          { header: t.links.output, cell: (row) => row.output_id },
          { header: t.links.kind, cell: (row) => words(row.kind) },
          { header: t.links.meaning, cell: (row) => row.meaning },
          { header: t.links.state, cell: (row) => words(row.state) },
          { header: t.links.why, cell: (row) => row.reason },
        ]}
      />
      <Table
        caption={t.needs.title}
        emptyText={t.needs.empty}
        rows={map.uncovered_needs}
        rowKey={(row) => row.opportunity_id}
        columns={[
          { header: t.needs.id, cell: (row) => row.opportunity_id },
          { header: t.needs.state, cell: (row) => words(row.state) },
          { header: t.needs.foundBy, cell: (row) => row.found_by.join(", ") },
          { header: t.needs.findings, cell: (row) => row.findings.map((f) => `${f.finding_id} (${f.run_id})`).join(", ") },
        ]}
      />
      <Table
        caption={t.terms.title}
        emptyText={t.terms.empty}
        rows={map.terms}
        rowKey={(row) => row.term_id}
        columns={[
          { header: t.terms.term, cell: (row) => row.term_id },
          { header: t.terms.scenarios, cell: (row) => row.scenario_ids.join(", ") },
          { header: t.terms.conflict, cell: (row) => (row.open_conflict ? t.terms.yes : t.terms.no) },
        ]}
      />
      <Table
        caption={t.gaps.title}
        emptyText={t.gaps.empty}
        rows={map.gaps}
        rowKey={(row) => `${row.scenario_id} ${row.source} ${row.detail}`}
        columns={[
          { header: t.gaps.scenario, cell: (row) => row.scenario_id },
          { header: t.gaps.source, cell: (row) => words(row.source) },
          { header: t.gaps.detail, cell: (row) => <ServiceSentence message={row.detail} code={row.code} source={row.detail} /> },
        ]}
      />
    </>
  );
}
