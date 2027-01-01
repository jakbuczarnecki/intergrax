// SCR-06 Configure: what each connection is bound to. Secrets appear as references only.
import { useCallback, useState, type FormEvent } from "react";
import { Link } from "react-router";
import { SfxError } from "../../api/errors";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { StatusChip } from "../../components/StatusChip";
import { stepPath } from "../../shell/steps";
import { CarriedOver, carryOver, type Carried, type Names } from "../shared/CarriedOver";
import { useDraft, useDraftStored } from "../shared/drafts";
import { ActionFeedback, NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useAction, useLatest } from "../shared/hooks";
import { latestRef, orReload, readLatest, readVersion, requireCurrent } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import type { Blueprint, IntegrationPlan, IntegrationSetup, Specification } from "../shared/types";

type Kind = IntegrationSetup["kind"];

const KINDS: Record<Kind, string> = {
  FIXTURE_ADAPTER: "Test fixture: invented data, not a real system",
  STUB_HTTP: "Test stub: answers like a system, is not one",
  LOCAL_VECTOR_STORE: "Local search store inside the sandbox",
  VENDOR_SANDBOX: "A vendor's test system, not the real one",
  LIVE_VENDOR: "A real system",
};
/** What Studio offers; the service decides what the sandbox accepts. */
const OFFERED: readonly Kind[] = ["FIXTURE_ADAPTER", "STUB_HTTP", "LOCAL_VECTOR_STORE"];

interface Row {
  kind: Kind | "";
  adapter: string;
  secretName: string;
  secretRef: string;
  /** What is stored with the adapter and not shown in the form. No input: only so that a change of it is noticed. */
  references: string;
  settings: string;
}

interface Draft {
  /** The versions of the design and the settings the person started from. */
  base: { design: number; settings: number };
  /** The rows as they were then. */
  from: { input: { rows: Record<string, Row> }; names: Names };
  rows: Record<string, Row>;
  /** Set when the person took the input over to a newer version. */
  carried?: Carried[];
}

const EMPTY: Row = { kind: "", adapter: "", secretName: "", secretRef: "", references: "", settings: "" };

function rowOf(setup: IntegrationSetup | undefined): Row {
  if (!setup) {
    return EMPTY;
  }
  const references = setup.secret_refs.map((binding) => `secret reference ${binding.name}: ${binding.secret_ref}`).join(", ");
  const settings = Object.entries(setup.settings)
    .sort(([left], [right]) => (left < right ? -1 : 1))
    .map(([name, value]) => `setting ${name}: ${value}`)
    .join(", ");
  return { ...EMPTY, kind: setup.kind, adapter: setup.adapter_ref, references, settings };
}

/** What is stored belongs to the adapter it was stored with; a typed reference replaces the stored ones. */
function storedWith(own: Row, from: Row | undefined): Pick<Row, "references" | "settings"> {
  const same = from !== undefined && own.kind === from.kind && own.adapter.trim() === from.adapter.trim();
  const typed = own.secretName !== "" || own.secretRef !== "";
  return { references: same && !typed ? from.references : "", settings: same ? from.settings : "" };
}

const storedText = (row: Pick<Row, "references" | "settings">) => [row.references, row.settings].filter(Boolean).join(", ");

const isReference = (text: string) => text.startsWith("secretref:");

/** A row in words. A secret typed by mistake is never repeated, in neither of the two fields. */
function told(row: Row): string {
  const secret =
    row.secretName === "" && row.secretRef === ""
      ? ""
      : isReference(row.secretRef)
        ? `a secret reference ${row.secretRef}`
        : "a secret field without a valid reference";
  return [
    row.kind ? KINDS[row.kind] : "not connected",
    row.adapter.trim() ? `adapter ${row.adapter.trim()}` : "",
    secret,
    storedText(row) ? `stored with it: ${storedText(row)}` : "",
  ]
    .filter(Boolean)
    .join("; ");
}

function Connection({ purpose, setup }: { purpose: string; setup: IntegrationSetup | undefined }) {
  return (
    <li>
      <p>
        <strong className="user-text">{purpose}</strong>{" "}
        {setup ? (
          <StatusChip tone="info" label={KINDS[setup.kind]} />
        ) : (
          <StatusChip tone="warning" label="Not connected yet: an open choice" />
        )}
      </p>
      {setup ? (
        <>
          <p>
            Network: {setup.network_egress.mode === "DENY_ALL" ? "no outbound access" : "outbound access to a list"}.
          </p>
          {setup.secret_refs.length === 0 ? <p>No secret is used.</p> : null}
          <ul>
            {setup.secret_refs.map((binding) => (
              <li key={binding.name}>
                Secret reference {binding.name}: <code className="full-digest">{binding.secret_ref}</code>
              </li>
            ))}
          </ul>
          <details>
            <summary>Technical details</summary>
            <p>
              Connection ID {setup.integration_id}, adapter {setup.adapter_ref}, kind {setup.kind}
            </p>
          </details>
        </>
      ) : null}
    </li>
  );
}

interface Records {
  blueprint: Blueprint | null;
  specification: Specification | null;
  plan: IntegrationPlan | null;
}

function Settings({
  records,
  onStored,
  reload,
}: {
  records: Records;
  onStored: (plan: IntegrationPlan) => void;
  reload: () => void;
}) {
  const { door, scenarioId } = useScenario();
  const { blueprint, specification, plan } = records;
  const required = specification?.integrations_required ?? [];
  const stored = (id: string) => plan?.integrations.find((item) => item.integration_id === id);
  const now = { design: blueprint?.version ?? 0, settings: plan?.version ?? 0 };
  const current: Draft["from"] = {
    input: {
      rows: Object.fromEntries(required.map((item) => [item.integration_id, rowOf(stored(item.integration_id))])),
    },
    names: { rows: Object.fromEntries(required.map((item) => [item.integration_id, item.purpose])) },
  };
  const draftStored = useDraftStored<Draft>(`plan:${scenarioId}`);
  const [draft, setDraft, clear, unsaved] = useDraft<Draft>(`plan:${scenarioId}`, {
    base: now,
    from: current,
    rows: current.input.rows,
  });
  const { base, rows } = draft;
  const stale = base.design !== now.design || base.settings !== now.settings;
  const action = useAction();
  const row = (id: string) => rows[id] ?? rowOf(stored(id));
  const set = (id: string, patch: Partial<Row>) => setDraft({ ...draft, rows: { ...rows, [id]: { ...row(id), ...patch } } });
  const keep = () => {
    const newer = current.input.rows;
    // The same adapter with no reference typed keeps what is stored with it, so it says the same as the newer row.
    const mine = Object.entries(rows).map(([id, own]) => {
      const at = newer[id];
      const same = at && own.kind === at.kind && own.adapter.trim() === at.adapter && !own.secretName && !own.secretRef;
      return [id, same ? at : { ...own, ...storedWith(own, draft.from.input.rows[id]) }] as const;
    });
    const { value, carried } = carryOver(draft.from, { rows: Object.fromEntries(mine) }, current, {
      tell: (_part, row) => told(row as Row),
      earlier: draft.carried,
    });
    const kept = Object.entries(value.rows).map(([id, own]) => [id, { ...own, ...storedWith(own, newer[id]) }]);
    setDraft({ base: now, from: current, rows: Object.fromEntries(kept), carried });
  };
  const incomplete = required.some((item) => !row(item.integration_id).kind || !row(item.integration_id).adapter.trim());
  const notReference = required.some((item) => {
    const value = row(item.integration_id).secretRef;
    return value !== "" && !isReference(value);
  });
  const halfSecret = required.some((item) => {
    const choice = row(item.integration_id);
    return (choice.secretName === "") !== (choice.secretRef === "");
  });
  const reason = stale
    ? "Your input belongs to an older version."
    : notReference
    ? "A secret field takes only a reference that starts with secretref: . Never type the secret itself."
    : incomplete
      ? "Choose what each system is connected to and name its adapter."
      : halfSecret
        ? "A secret reference needs both its name and the reference."
        : undefined;

  function submit(event: FormEvent) {
    event.preventDefault();
    if (reason || !blueprint) {
      return;
    }
    const store = async () => {
      const current = await latestRef(door, scenarioId, blueprint.artifact_id);
      if (current.canonical_digest !== blueprint.canonical_digest) {
        throw new SfxError(
          "client.stale_version",
          "The design changed after this page was loaded. Nothing was saved. The newest version is shown now: check it, then try again.",
          409,
        );
      }
      // Another door may have saved settings meanwhile; they must not be replaced unseen.
      await requireCurrent(door, scenarioId, "integration-plan", plan?.canonical_digest ?? null);
      const integrations = required.map((item): IntegrationSetup => {
        const choice = row(item.integration_id);
        const saved = stored(item.integration_id);
        // Settings and references belong to one adapter; another one must not receive them.
        const before =
          saved?.kind === choice.kind && saved.adapter_ref === choice.adapter.trim() ? saved : undefined;
        const secret =
          choice.secretName && choice.secretRef ? [{ name: choice.secretName, secret_ref: choice.secretRef }] : [];
        return {
          integration_id: item.integration_id,
          kind: choice.kind as Kind,
          adapter_ref: choice.adapter.trim(),
          settings: before?.settings ?? {},
          secret_refs: secret.length > 0 ? secret : (before?.secret_refs ?? []),
          network_egress: { mode: "DENY_ALL", allowlist: [] },
          prod_q_required: saved?.prod_q_required ?? false,
        };
      });
      const { record } = await door.client.call(
        "store_integration_plan",
        {
          workspace_id: door.workspace,
          scenario_id: scenarioId,
          blueprint_ref: current,
          integrations,
          expected_version: base.settings,
        },
        { workspace: door.workspace },
      );
      draftStored(draft);
      onStored(record);
      return "The connection settings were saved.";
    };
    action.run(() => orReload(reload, store));
  }

  return (
    <form onSubmit={submit} noValidate>
      <h2>Change the connections</h2>
      <p>
        A real system cannot be connected in Studio: the sandbox accepts test connections only, and a real one is set up
        outside Studio after admission.
      </p>
      {stale ? (
        <>
          <p role="alert">
            The design or the connection settings changed after you started. Your input is kept, but it cannot be saved
            over the newer version.
          </p>
          <Button onClick={keep}>Keep my input and use the newer version</Button>
          <Button onClick={clear}>Discard my input and show the current settings</Button>
        </>
      ) : (
        <CarriedOver carried={draft.carried} />
      )}
      {required.map((item) => {
        const value = row(item.integration_id);
        const kept = storedText(storedWith({ ...value, secretName: "", secretRef: "" }, current.input.rows[item.integration_id]));
        return (
          <fieldset key={item.integration_id}>
            <legend>{item.purpose}</legend>
            <Field label="Connect to">
              {(control) => (
                <select
                  {...control}
                  value={value.kind}
                  onChange={(event) => set(item.integration_id, { kind: event.target.value as Kind })}
                >
                  <option value="">choose</option>
                  {OFFERED.map((kind) => (
                    <option key={kind} value={kind}>
                      {KINDS[kind]}
                    </option>
                  ))}
                </select>
              )}
            </Field>
            <Field label="Adapter name" hint="The sandbox adapter's ID. The service does not list the adapters. Another connection or adapter starts without the stored settings and references.">
              {(control) => (
                <input
                  {...control}
                  type="text"
                  value={value.adapter}
                  onChange={(event) => set(item.integration_id, { adapter: event.target.value })}
                />
              )}
            </Field>
            {kept ? (
              <p className="user-text">
                Stored with this adapter and kept: {kept}. A reference you enter below replaces the stored references.
              </p>
            ) : null}
            <Field label="Secret reference name (optional)" hint="For example: mailbox_password_ref.">
              {(control) => (
                <input
                  {...control}
                  type="text"
                  autoComplete="off"
                  value={value.secretName}
                  onChange={(event) => set(item.integration_id, { secretName: event.target.value })}
                />
              )}
            </Field>
            <Field label="Secret reference (optional)" hint="A name such as secretref:lab/mailbox, never the secret. It replaces the stored references.">
              {(control) => (
                <input
                  {...control}
                  type="text"
                  autoComplete="off"
                  value={value.secretRef}
                  onChange={(event) => set(item.integration_id, { secretRef: event.target.value })}
                />
              )}
            </Field>
          </fieldset>
        );
      })}
      {unsaved ? <p className="muted">Not saved yet.</p> : null}
      <Button type="submit" disabledReason={reason}>
        Save connections
      </Button>
      <ActionFeedback banner action={action} />
    </form>
  );
}

export function Configure() {
  const scenario = useScenario();
  const { door, scenarioId, data, reload } = scenario;
  const artifacts = data?.artifacts;
  const load = useCallback(async (): Promise<Records> => {
    const found = artifacts ?? [];
    const blueprint = await readLatest<Blueprint>(door, scenarioId, found, "blueprint");
    const ref = blueprint?.specification_ref;
    return {
      blueprint,
      specification: ref ? await readVersion<Specification>(door, scenarioId, ref.artifact_id, ref.version) : null,
      plan: await readLatest<IntegrationPlan>(door, scenarioId, found, "integration-plan"),
    };
  }, [door, scenarioId, artifacts]);
  const records = useLatest(artifacts ? load : undefined);
  const [saved, setSaved] = useState<IntegrationPlan>();

  return (
    <section className="panel">
      <h1>Configure</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label="the scenario">
          {() => (
            <Load retry={false} state={records} label="the settings">
              {(read) => {
                const plan = saved && (!read.plan || saved.version >= read.plan.version) ? saved : read.plan;
                const { blueprint, specification } = read;
                if (!blueprint || !specification) {
                  return (
                    <p>
                      There is no design to configure yet. <Link to={stepPath(scenarioId, "design")}>See Design</Link>
                    </p>
                  );
                }
                const required = specification.integrations_required;
                const outdated = plan !== null && plan.blueprint_ref.canonical_digest !== blueprint.canonical_digest;
                const find = (id: string) => plan?.integrations.find((item) => item.integration_id === id);
                return (
                  <>
                    <p>
                      <StatusChip tone="info" label="Sandbox (LAB)" /> Profile and budgets: the service does not give
                      them to Studio.
                    </p>
                    <p>
                      Studio never asks for or holds a secret value, only a reference name. The value stays outside
                      Studio; the service does not report which secret store keeps it or who owns it. It also does not
                      report where a model runs or what data reaches it.
                    </p>
                    <VersionLine name="Design" record={blueprint} />
                    {plan ? <VersionLine name="Connection settings" record={plan} /> : null}
                    {outdated ? (
                      <Banner tone="warning">
                        These settings were saved for design version {plan.blueprint_ref.version}, not for version{" "}
                        {blueprint.version}. Save them again for the current design.
                      </Banner>
                    ) : null}
                    <h2>Connections</h2>
                    {required.length === 0 ? (
                      <p>The design connects to no system. Nothing needs to be set up.</p>
                    ) : (
                      <>
                        {required.every((item) => find(item.integration_id)) ? (
                          <p>Every system already has a test connection. Nothing is left open here.</p>
                        ) : null}
                        <ul>
                          {required.map((item) => (
                            <Connection key={item.integration_id} purpose={item.purpose} setup={find(item.integration_id)} />
                          ))}
                        </ul>
                        <Settings
                          records={{ ...read, plan }}
                          reload={reload}
                          onStored={(record) => {
                            setSaved(record);
                            reload();
                          }}
                        />
                      </>
                    )}
                  </>
                );
              }}
            </Load>
          )}
        </Load>
      )}
    </section>
  );
}
