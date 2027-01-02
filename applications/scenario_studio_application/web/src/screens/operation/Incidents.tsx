// The stops and suspensions of one deployment, and which scenarios each of them hits.
import { Table } from "../../components/Table";
import { operationTexts } from "../../language/catalog/screens/operation";
import { useLanguage, useTexts } from "../../language/context";
import { formatMoment } from "../../language/format";
import type { Schemas } from "../shared/api";
import { Tech } from "../shared/parts";
import { useWords } from "../shared/words";

export type Incident = Schemas["IncidentRecord"];
type Texts = (typeof operationTexts)["en"];

const own = (table: Readonly<Record<string, string>>, key: string) => (Object.hasOwn(table, key) ? table[key] : undefined);

/** Who the stop hits; `null` or absent says the links could not be read, which is not the same as nobody. */
export function hitWords(t: Texts, dependents: readonly string[] | null | undefined): string {
  if (dependents === null || dependents === undefined) {
    return t.hitUnknown;
  }
  return dependents.length === 0 ? t.hitNone : t.hit(dependents.join(", "));
}

export function Incidents({ incidents }: { incidents: readonly Incident[] }) {
  const t = useTexts(operationTexts);
  const { language } = useLanguage();
  const { words } = useWords();
  if (incidents.length === 0) {
    return <p className="muted">{t.noIncident}</p>;
  }
  const newestFirst = [...incidents].sort((a, b) => b.suspended_at.localeCompare(a.suspended_at));
  const affected = newestFirst.flatMap((incident) => [
    ...incident.runs.map((run) => ({ id: run.run_key, what: t.runRow, state: run.state })),
    ...incident.writes.map((write) => ({ id: write.attempt_id, what: t.writeRow, state: write.state })),
  ]);
  return (
    <>
      <Table
        caption={t.incidents}
        emptyText={t.noIncident}
        rows={newestFirst}
        rowKey={(incident) => incident.incident_id}
        columns={[
          { header: t.at, cell: (incident) => formatMoment(language, incident.suspended_at) },
          { header: t.byWhom, cell: (incident) => incident.suspended_by.principal_id },
          { header: t.why, cell: (incident) => own(t.causes, incident.cause_code) ?? t.otherCause },
          { header: t.reach, cell: (incident) => hitWords(t, incident.dependents) },
          {
            header: t.unfinished,
            cell: (incident) =>
              incident.runs.length + incident.writes.length === 0
                ? t.nothingUnfinished
                : t.counts(incident.runs.length, incident.writes.length),
          },
          {
            header: t.stillHolds,
            cell: ({ resumption }) =>
              resumption
                ? t.resumed(resumption.resumed_by.principal_id, formatMoment(language, resumption.resumed_at))
                : t.stillHolds,
          },
        ]}
      />
      <Tech>
        {affected.map((item) => (
          <p key={`${item.what}:${item.id}`}>
            {item.what} <code>{item.id}</code> {words(item.state)}
          </p>
        ))}
        {newestFirst.map((incident) => (
          <p key={incident.incident_id}>
            {t.causeCode} <code>{incident.cause_code}</code>
          </p>
        ))}
      </Tech>
    </>
  );
}
