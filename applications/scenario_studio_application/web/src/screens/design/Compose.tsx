// SCR-05 Design: a property form over the design. A person says which platform part, if any, meets each need; the
// service resolves those claims against the capability catalog and publishes a design version. No free wiring.

import { SelectField } from "../../components/SelectField";
import { TextField } from "../../components/TextField";
import { Button } from "../../components/Button";
import { carryOver } from "../shared/CarriedOver";
import { StaleInput } from "../shared/StaleInput";
import { designScreenTexts } from "../../language/catalog/screens/design";
import { statementTexts } from "../../language/catalog/statements";
import { useLanguage, useTexts } from "../../language/context";
import { useDraft, useDraftStored } from "../shared/drafts";
import { orReload, requireCurrent } from "../shared/reads";
import type { Blueprint, Resolution, Specification } from "../shared/types";
import { useAction, useScope } from "../shared/hooks";
import { ActionFeedback, Tech } from "../shared/parts";
import { linkTexts } from "../../language/catalog/screens/links";
import { Links, linksNeeded, useLinks } from "./Links";
import { useDesignWords } from "../shared/designWords";
import {
  NONE,
  HOWS,
  KINDS,
  STAGES,
  howWords,
  toldIn,
  start,
  reuses,
  claimBody,
  type How,
  type Kind,
  type Stage,
  type Effect,
  type Claim,
  type Agent,
  type Tool,
  type Form,
} from "./composeModel";

export function Compose({
  scenarioId,
  specification,
  previous,
  onPublished,
}: {
  scenarioId: string;
  specification: Specification;
  previous: { blueprint: Blueprint; report: Resolution } | null;
  onPublished: () => void;
}) {
  const scope = useScope(scenarioId);
  const t = useTexts(designScreenTexts);
  const statements = useTexts(statementTexts);
  const { language } = useLanguage();
  const { EFFECT, statementsOf } = useDesignWords();
  const now = start(specification, previous, language);
  const [form, setForm, forget] = useDraft<Form>(`compose ${scenarioId}`, now, { unsaved: true });
  const formStored = useDraftStored<Form>(`compose ${scenarioId}`);
  const stale = form.base.specification !== now.base.specification || form.base.design !== now.base.design;
  const action = useAction();
  const links = useLinks(scenarioId, specification);
  const linkWords = useTexts(linkTexts);
  const rows = [...statementsOf(specification)];
  const claim = (id: string) => form.claims[id] ?? NONE;
  const change = (id: string, next: Partial<Claim>) =>
    setForm({
      ...form,
      claims: {
        ...form.claims,
        // The evidence kept from the last version was given for that part; it says nothing about another one.
        [id]: { ...claim(id), ...next, ...("settings" in next ? {} : { evidence: null }) },
      },
    });
  const keep = () => {
    // A need without a decision has no claim, so a choice taken back is not a change.
    const claims = Object.fromEntries(Object.entries(form.claims).filter(([, own]) => own.how !== ""));
    const mine = { claims, agents: form.agents, tools: form.tools };
    // Names worded in another language are not a renaming of the part.
    const names =
      form.language === language
        ? form.from.names
        : {
            ...now.from.names,
            claims: Object.fromEntries(
              Object.entries(form.from.names.claims ?? {}).map(([id, text]) => [
                id,
                id.startsWith("nfr:") ? ((now.from.names.claims as Record<string, string>)[id] ?? text) : text,
              ]),
            ),
          };
    const { value, carried } = carryOver({ ...form.from, names }, mine, now.from, {
      tell: toldIn(language),
      earlier: form.carried,
      nothing: statements.nothing,
    });
    setForm({ ...now, ...value, carried });
  };
  const unnamed = rows.some(([id]) => reuses(claim(id)) && !(claim(id).kind && claim(id).name.trim()));
  const unfinished =
    form.agents.some((item) => !item.id.trim() || !item.role.trim()) || form.tools.some((item) => !item.id.trim());

  return (
    <section aria-label={t.composeLabel}>
      <h2>{previous ? t.composeNew : t.composeLabel}</h2>
      <p>{t.composeIntro}</p>
      {rows.map(([id, text]) => (
        <fieldset key={id}>
          <legend className="user-text">{text}</legend>
          <SelectField
            label={t.howMet(text)}
            value={claim(id).how}
            options={[["", t.notDecided], ...HOWS.map((how) => [how, howWords(language, how)] as const)]}
            onChange={(how) => change(id, { how: how as How })}
          />
          {reuses(claim(id)) ? (
            <>
              <SelectField
                label={t.kindOf(text)}
                value={claim(id).kind}
                options={[["", t.choose], ...KINDS.map((kind) => [kind, t.kind[kind]] as const)]}
                onChange={(kind) => change(id, { kind: kind as Kind })}
              />
              <TextField type="text" label={t.nameOf(text)} value={claim(id).name} onChange={(name) => change(id, { name })} />
              <TextField
                type="text"
                label={t.sourceOf(text)}
                value={claim(id).source}
                onChange={(source) => change(id, { source })}
              />
              {claim(id).how === "REUSE_WITH_CONFIGURATION" ? (
                <TextField
                type="text"
                  label={t.settingsOf(text)}
                  value={claim(id).settings}
                  onChange={(settings) => change(id, { settings })}
                />
              ) : null}
            </>
          ) : null}
          <Tech>
            <p>
              {t.requirement} <code>{id}</code>
            </p>
          </Tech>
        </fieldset>
      ))}

      <h3>{t.agentsHeading}</h3>
      {form.agents.map((agent, index) => {
        const set = (next: Partial<Agent>) =>
          setForm({ ...form, agents: form.agents.map((item, at) => (at === index ? { ...item, ...next } : item)) });
        return (
          <fieldset key={index}>
            <legend>{t.agent(index + 1)}</legend>
            <TextField type="text" label={t.agentId(index + 1)} value={agent.id} onChange={(id) => set({ id })} />
            <TextField type="text" label={t.agentRole(index + 1)} value={agent.role} onChange={(role) => set({ role })} />
            <SelectField
              label={t.agentMaturity(index + 1)}
              value={agent.stage}
              options={STAGES.map((item) => [item, t.stage[item]] as const)}
              onChange={(stage) => set({ stage: stage as Stage })}
            />
            <Button onClick={() => setForm({ ...form, agents: form.agents.filter((_, at) => at !== index) })}>
              {t.removeAgent(index + 1)}
            </Button>
          </fieldset>
        );
      })}
      <Button onClick={() => setForm({ ...form, agents: [...form.agents, { id: "", role: "", stage: "experimental" }] })}>
        {t.addAgent}
      </Button>

      <h3>{t.toolsHeading}</h3>
      {form.tools.map((tool, index) => {
        const set = (next: Partial<Tool>) =>
          setForm({ ...form, tools: form.tools.map((item, at) => (at === index ? { ...item, ...next } : item)) });
        return (
          <fieldset key={index}>
            <legend>{t.tool(index + 1)}</legend>
            <TextField type="text" label={t.toolId(index + 1)} value={tool.id} onChange={(id) => set({ id })} />
            <SelectField
              label={t.toolEffect(index + 1)}
              value={tool.effect}
              options={EFFECT}
              onChange={(effect) => set({ effect: effect as Effect })}
            />
            <Button onClick={() => setForm({ ...form, tools: form.tools.filter((_, at) => at !== index) })}>
              {t.removeTool(index + 1)}
            </Button>
          </fieldset>
        );
      })}
      <Button onClick={() => setForm({ ...form, tools: [...form.tools, { id: "", effect: "NONE" }] })}>{t.addTool}</Button>
      <p className="muted">{t.toolHint}</p>

      <Links scenarioId={scenarioId} summary={specification} links={links} />

      <StaleInput
        stale={stale}
        onKeep={keep}
        discard={t.discard}
        onDiscard={forget}
        carried={form.carried}
      >
        {t.changed}
      </StaleInput>
      <Button
        authority="L1"
        disabledReason={
          stale ? statements.staleReason
            : unnamed ? t.unnamed
            : unfinished ? t.unfinished
            : linksNeeded(links.data) ? linkWords.publishNeedsLinks : undefined
        }
        onClick={() =>
          action.run(() => orReload(onPublished, async () => {
            // The form was filled in for this summary and on top of this design; never for newer ones.
            await requireCurrent(scope, scenarioId, "specification", specification.canonical_digest);
            await requireCurrent(scope, scenarioId, "blueprint", previous?.blueprint.canonical_digest ?? null);
            const { record } = await scope.client.call(
              "store_blueprint",
              {
                workspace_id: scope.workspace,
                scenario_id: scenarioId,
                expected_version: form.base.design,
                specification_version: form.base.specification,
                claims: rows.filter(([id]) => claim(id).how).map(([id]) => claimBody(id, claim(id))),
                agents: form.agents.map((item) => ({
                  agent_id: item.id.trim(),
                  role: item.role.trim(),
                  lifecycle_state: item.stage,
                })),
                tools: form.tools.map((item) => ({ tool_id: item.id.trim(), side_effect: item.effect })),
                configuration_refs: Object.fromEntries(
                  rows
                    .filter(([id]) => claim(id).how === "REUSE_WITH_CONFIGURATION" && claim(id).settings.trim())
                    .map(([id]) => [id, claim(id).settings.trim()]),
                ),
              },
              { workspace: scope.workspace },
            );
            formStored(form);
            onPublished();
            return t.published(record.version);
          }))
        }
      >
        {t.publish}
      </Button>
      <ActionFeedback action={action} />
    </section>
  );
}
