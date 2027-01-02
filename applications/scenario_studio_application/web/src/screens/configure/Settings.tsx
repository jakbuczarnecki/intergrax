import { type FormEvent } from "react";
import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { Tech } from "../shared/parts";
import { Button } from "../../components/Button";
import { StatusChip } from "../../components/StatusChip";
import { carryOver } from "../shared/CarriedOver";
import { StaleInput } from "../shared/StaleInput";
import { useDraft, useDraftStored } from "../shared/drafts";
import { ActionFeedback } from "../shared/parts";
import { useAction } from "../shared/hooks";
import { latestRef, orReload, requireCurrent } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import type { Blueprint, IntegrationPlan, IntegrationSetup, Specification } from "../shared/types";
import {
  OFFERED,
  rowOf,
  storedWith,
  storedText,
  isReference,
  told,
  type Kind,
  type Row,
  type Draft,
} from "./settingsDraft";
import { useWords } from "../shared/words";
import { ScreenError } from "../shared/screenError";
import { configureScreenTexts } from "../../language/catalog/screens/configure";
import { statementTexts } from "../../language/catalog/statements";
import { useLanguage, useTexts } from "../../language/context";

export function Connection({ purpose, setup }: { purpose: string; setup: IntegrationSetup | undefined }) {
  const t = useTexts(configureScreenTexts);
  const { INTEGRATION_KIND } = useWords();
  return (
    <li>
      <p>
        <strong className="user-text">{purpose}</strong>{" "}
        {setup ? (
          <StatusChip tone="info" label={INTEGRATION_KIND[setup.kind]} />
        ) : (
          <StatusChip tone="warning" label={t.notConnected} />
        )}
      </p>
      {setup ? (
        <>
          <p>{setup.network_egress.mode === "DENY_ALL" ? t.networkNone : t.networkList}</p>
          {setup.secret_refs.length === 0 ? <p>{t.noSecret}</p> : null}
          <ul>
            {setup.secret_refs.map((binding) => (
              <li key={binding.name}>
                {t.secretReference(binding.name)} <code className="full-digest">{binding.secret_ref}</code>
              </li>
            ))}
          </ul>
          <Tech>
            <p>
              {t.technical(setup.integration_id, setup.adapter_ref)} <code>{setup.kind}</code>
            </p>
          </Tech>
        </>
      ) : null}
    </li>
  );
}

export interface Records {
  blueprint: Blueprint | null;
  specification: Specification | null;
  plan: IntegrationPlan | null;
}

export function Settings({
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
  const t = useTexts(configureScreenTexts);
  const statements = useTexts(statementTexts);
  const { language } = useLanguage();
  const { INTEGRATION_KIND } = useWords();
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
      tell: (_part, row) => told(row as Row, language),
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
    ? statements.staleReason
    : notReference
    ? t.onlyReference
    : incomplete
      ? t.incomplete
      : halfSecret
        ? t.halfSecret
        : undefined;

  function submit(event: FormEvent) {
    event.preventDefault();
    if (reason || !blueprint) {
      return;
    }
    const store = async () => {
      const current = await latestRef(door, scenarioId, blueprint.artifact_id);
      if (current.canonical_digest !== blueprint.canonical_digest) {
        throw new ScreenError("client.stale_version", (said) => configureScreenTexts[said].designChanged, 409);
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
      return t.saved;
    };
    action.run(() => orReload(reload, store));
  }

  return (
    <form onSubmit={submit} noValidate>
      <h2>{t.change}</h2>
      <p>{t.testOnly}</p>
      <StaleInput
        stale={stale}
        onKeep={keep}
        discard={t.discard}
        onDiscard={clear}
        carried={draft.carried}
      >
        {t.stale}
      </StaleInput>
      {required.map((item) => {
        const value = row(item.integration_id);
        const kept = storedText(
          storedWith({ ...value, secretName: "", secretRef: "" }, current.input.rows[item.integration_id]),
          language,
        );
        return (
          <fieldset key={item.integration_id}>
            <legend>{item.purpose}</legend>
            <SelectField
              label={t.connectTo}
              value={value.kind}
              options={[["", t.choose], ...OFFERED.map((kind) => [kind, INTEGRATION_KIND[kind]] as const)]}
              onChange={(kind) => set(item.integration_id, { kind: kind as Kind })}
            />
            <TextField
              label={t.adapter}
              hint={t.adapterHint}
              type="text"
              value={value.adapter}
              onChange={(adapter) => set(item.integration_id, { adapter })}
            />
            {kept ? (
              <p className="user-text">
                {t.keptWith(kept)}
              </p>
            ) : null}
            <TextField
              label={t.secretName}
              hint={t.secretNameHint}
              type="text"
              autoComplete="off"
              value={value.secretName}
              onChange={(secretName) => set(item.integration_id, { secretName })}
            />
            <TextField
              label={t.secretRef}
              hint={t.secretRefHint}
              type="text"
              autoComplete="off"
              value={value.secretRef}
              onChange={(secretRef) => set(item.integration_id, { secretRef })}
            />
          </fieldset>
        );
      })}
      {unsaved ? <p className="muted">{t.unsaved}</p> : null}
      <Button type="submit" disabledReason={reason}>
        {t.save}
      </Button>
      <ActionFeedback banner action={action} />
    </form>
  );
}
