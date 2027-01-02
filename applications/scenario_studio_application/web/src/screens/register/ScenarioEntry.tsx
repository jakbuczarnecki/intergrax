// One scenario of the register: its stated facts, its connections and the owner.
import { Button } from "../../components/Button";
import { DescriptionList, Term } from "../../components/DescriptionList";
import { Disclosure } from "../../components/Disclosure";
import { StatusChip } from "../../components/StatusChip";
import { Table } from "../../components/Table";
import { TextField } from "../../components/TextField";
import { registerTexts } from "../../language/catalog/screens/register";
import { useTexts } from "../../language/context";
import { useDraft } from "../shared/drafts";
import { Code } from "../shared/parts";
import { useWords } from "../shared/words";
import type { Entry, Used } from "./records";

interface Props {
  entry: Entry;
  onOwner: (ownerId: string, recorded: () => void) => void;
}

export function ScenarioEntry({ entry, onOwner }: Props) {
  const t = useTexts(registerTexts);
  const { words } = useWords();
  const items = (list: Entry["needs"]) =>
    list === null ? t.notStated : list.length ? list.map((item) => item.description).join("; ") : t.none;
  return (
    <>
      {entry.retired ? <p>{t.retired}</p> : null}
      <DescriptionList>
        <Term name={t.package}>
          {entry.package_id ? `${entry.package_id} ${entry.package_version ?? ""}` : t.notStated}
        </Term>
        <Term name={t.state}>{entry.lifecycle_state ? <Code value={entry.lifecycle_state} /> : t.notStated}</Term>
        <Term name={t.listing}>{entry.listing_state ? t.listings[entry.listing_state] : t.notStated}</Term>
        <Term name={t.owner}>{entry.customer_owner?.principal_id ?? t.notStated}</Term>
        <Term name={t.needs}>{items(entry.needs)}</Term>
        <Term name={t.produces}>{items(entry.produces)}</Term>
        <Term name={t.deployments}>
          {entry.deployments.length
            ? entry.deployments
                .map((item) => `${item.deployment_id} (${words(item.environment_class)})`)
                .join(", ")
            : t.none}
        </Term>
      </DescriptionList>
      <Table
        caption={`${t.connections} (${entry.scenario_id})`}
        emptyText={t.noConnection}
        rows={entry.integrations}
        rowKey={(used) => `${used.basis}|${used.system_id}|${used.connection_ref}`}
        columns={[
          { header: t.system, cell: (used) => used.system_name ?? used.system_id },
          { header: t.operations, cell: (used) => used.operation_ids.join(", ") },
          { header: t.basis, cell: (used) => <Basis used={used} /> },
          {
            header: t.approval,
            cell: (used) => (
              <StatusChip
                tone={used.approved ? "ok" : "warning"}
                label={used.approved ? t.approved : t.notApproved}
              />
            ),
          },
          { header: t.connection, cell: (used) => <Code value={used.connection_state} /> },
        ]}
      />
      <Owner scenarioId={entry.scenario_id} onOwner={onOwner} />
    </>
  );
}

function Basis({ used }: { used: Used }) {
  const t = useTexts(registerTexts);
  return (
    <>
      {t.bases[used.basis]} {used.reused_from_scenario_id ? <code>{used.reused_from_scenario_id}</code> : null}
    </>
  );
}

function Owner({ scenarioId, onOwner }: { scenarioId: string; onOwner: Props["onOwner"] }) {
  const t = useTexts(registerTexts);
  const [owner, setOwner, clear] = useDraft(`scenario-owner:${scenarioId}`, "");
  return (
    <Disclosure summary={`${t.ownerForm.title} (${scenarioId})`}>
      <TextField label={t.ownerForm.person} value={owner} onChange={setOwner} />
      <p>
        <Button
          authority="L1"
          disabledReason={owner.trim() ? undefined : t.ownerForm.missing}
          onClick={() => onOwner(owner.trim(), clear)}
        >
          {t.ownerForm.button}
        </Button>
      </p>
    </Disclosure>
  );
}
