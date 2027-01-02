// The terms the scenarios of one customer share, read only.
import { useState } from "react";
import { useSession } from "../../auth/session";
import { Checkbox } from "../../components/Checkbox";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { Digest } from "../../components/Digest";
import { EmptyState } from "../../components/states";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { customerModelTexts } from "../../language/catalog/screens/customerModel";
import { useTexts } from "../../language/context";
import type { Schemas } from "../shared/api";
import { useLoad } from "../shared/hooks";
import { Load, NeedsWorkspace } from "../shared/parts";
import type { Door } from "../shared/reads";
import { ScreenIntro } from "../shared/ScreenIntro";
import { useWords } from "../shared/words";

type CustomerTerm = Schemas["CustomerTerm"];

interface Model {
  version: number | null;
  terms: CustomerTerm[];
}

async function readModel(door: Door, openOnly: boolean): Promise<Model> {
  const found: Model = { version: null, terms: [] };
  let after: string | null = null;
  do {
    const { record }: { record: Schemas["CustomerModelView"] } = await door.client.call(
      "customer_model_read",
      { workspace_id: door.workspace, after_term_id: after, limit: 50, open_conflicts_only: openOnly },
      { workspace: door.workspace },
    );
    found.version = record.model_ref?.version ?? null;
    found.terms.push(...record.terms);
    after = record.next_after_term_id;
  } while (after);
  return found;
}

export function CustomerModel() {
  const t = useTexts(customerModelTexts);
  const { client, workspace } = useSession();
  return (
    <section aria-label={t.title}>
      <h1>{t.title}</h1>
      <ScreenIntro question={t.question} next={t.next} />
      {workspace ? <Loaded door={{ client, workspace }} /> : <NeedsWorkspace />}
    </section>
  );
}

function Loaded({ door }: { door: Door }) {
  const t = useTexts(customerModelTexts);
  const [openOnly, setOpenOnly] = useState(false);
  const model = useLoad(`customer-model:${door.workspace}:${openOnly}`, () => readModel(door, openOnly));
  return (
    <>
      <Checkbox className="check" checked={openOnly} onChange={setOpenOnly}>
        {t.onlyOpen}
      </Checkbox>
      <Load state={model} label={t.theRecords}>
        {({ version, terms }) =>
          version === null ? (
            <EmptyState title={t.emptyTitle}>
              <p>{t.emptyText}</p>
            </EmptyState>
          ) : (
            <>
              <p>{t.version(version)}</p>
              {terms.length === 0 ? <p>{openOnly ? t.noneOpen : t.emptyText}</p> : null}
              {terms.map((term) => (
                <SharedTerm key={term.term_id} term={term} />
              ))}
            </>
          )
        }
      </Load>
    </>
  );
}

function SharedTerm({ term }: { term: CustomerTerm }) {
  const t = useTexts(customerModelTexts);
  const { words } = useWords();
  const open = term.definitions.length > 1 && !term.decision;
  return (
    <section aria-label={term.term_id} className="panel">
      <h2>
        <code>{term.term_id}</code>
      </h2>
      <p>
        <StatusChip
          tone={open ? "warning" : "ok"}
          label={open ? t.open : term.decision ? t.decided : t.agreed}
        />
        {term.definitions.some((item) => item.field_type === "IDENTIFIER") ? ` ${t.key}` : null}
      </p>
      {open ? <p>{t.cannotDecide}</p> : null}
      <Table
        caption={`${t.meanings} (${term.term_id})`}
        emptyText={t.none}
        rows={term.definitions}
        rowKey={(item) => `${item.meaning}|${item.field_type}|${item.units.join()}`}
        columns={[
          { header: t.columns.meaning, cell: (item) => item.meaning },
          { header: t.columns.type, cell: (item) => words(item.field_type) },
          { header: t.columns.units, cell: (item) => item.units.join(", ") || t.none },
        ]}
      />
      <Table
        caption={`${t.needs} (${term.term_id})`}
        emptyText={t.none}
        rows={term.needs}
        rowKey={(item) => item.scenario_id}
        columns={[
          { header: t.needColumns.scenario, cell: (item) => <code>{item.scenario_id}</code> },
          { header: t.needColumns.meaning, cell: (item) => <Digest value={item.definition_digest} /> },
        ]}
      />
      {term.decision ? (
        <DescriptionList>
          <Term name={t.decidedBy}>{term.decision.decided_by.principal_id}</Term>
          <Term name={t.reason}>{term.decision.reason}</Term>
          <Term name={t.chosen}>
            <Digest value={term.decision.definition_digest} />
          </Term>
        </DescriptionList>
      ) : null}
    </section>
  );
}
