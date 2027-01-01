// SCR-05 Design: a property form over the design. A person says which platform part, if any, meets each need; the
// service resolves those claims against the capability catalog and publishes a design version. No free wiring.
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { CarriedOver, carryOver, type Carried, type Names } from "../common-c/CarriedOver";
import { useDraft, useDraftStored } from "../common-c/drafts";
import { orReload, requireCurrent } from "../common-c/reads";
import type { Blueprint, Resolution, Specification } from "../common-c/types";
import type { Schemas } from "../shared/api";
import { useAction, useScope } from "../shared/hooks";
import { ActionFeedback, Tech } from "../shared/parts";
import { statementsOf } from "./model";

type How = "" | Schemas["CapabilityClaim"]["resolution"];
type Kind = "" | Schemas["CapabilityKind"];
type Stage = Schemas["BlueprintAgent"]["lifecycle_state"];
type Effect = Schemas["AllowedTool"]["side_effect"];

interface Claim {
  how: How;
  kind: Kind;
  name: string;
  source: string;
  settings: string;
  evidence: string | null;
}

interface Agent {
  id: string;
  role: string;
  stage: Stage;
}

interface Tool {
  id: string;
  effect: Effect;
}

interface Input {
  claims: Record<string, Claim>;
  agents: Agent[];
  tools: Tool[];
}

interface Form extends Input {
  /** The versions of the summary and the design the person started from. */
  base: { specification: number; design: number };
  /** The input as it was then. */
  from: { input: Input; names: Names };
  /** Set when the person took the input over to a newer version. */
  carried?: Carried[];
}

const NONE: Claim = { how: "", kind: "", name: "", source: "", settings: "", evidence: null };

const HOW = [
  ["NEW_REQUIRED", "New code has to be written"],
  ["REUSE_AS_IS", "Use an existing part as it is"],
  ["REUSE_WITH_CONFIGURATION", "Use an existing part with settings"],
  ["EXTEND", "Extend an existing part"],
] as const;

const KIND = [
  ["agent", "Agent"],
  ["skill", "Skill"],
  ["tool", "Tool"],
] as const;

const EFFECT = [
  ["NONE", "Changes nothing and reads nothing outside"],
  ["READ", "Reads"],
  ["WRITE", "Writes"],
] as const;

const labelOf = (options: readonly (readonly [string, string])[], key: string) =>
  options.find(([at]) => at === key)?.[1] ?? key;

/** One part of the form in words. */
function told(part: string, value: unknown): string {
  if (part === "agents") {
    return (value as Agent[]).map((item) => `${item.id}: ${item.role}, ${item.stage}`).join("; ") || "none";
  }
  if (part === "tools") {
    return (value as Tool[]).map((item) => `${item.id}: ${labelOf(EFFECT, item.effect)}`).join("; ") || "none";
  }
  const claim = (value as Claim | undefined) ?? NONE;
  const how = claim.how ? labelOf(HOW, claim.how) : "Not decided";
  if (!reuses(claim)) {
    return how;
  }
  const name = [claim.kind ? labelOf(KIND, claim.kind) : "", claim.name.trim()].filter(Boolean).join(" ");
  const settings = claim.how === "REUSE_WITH_CONFIGURATION" ? claim.settings.trim() : "";
  return [how, name, claim.source.trim() && `source ${claim.source.trim()}`, settings && `settings ${settings}`]
    .filter(Boolean)
    .join("; ");
}

/** A later version starts from what the previous design and its capability report say; a first one from nothing. */
function start(specification: Specification, previous: { blueprint: Blueprint; report: Resolution } | null): Form {
  const base = { specification: specification.version, design: previous?.blueprint.version ?? 0 };
  const input = inputOf(previous);
  const names = { claims: Object.fromEntries(statementsOf(specification)), agents: "Agents", tools: "Tools" };
  return { base, from: { input, names }, ...input };
}

function inputOf(previous: { blueprint: Blueprint; report: Resolution } | null): Input {
  if (!previous) {
    return { claims: {}, agents: [], tools: [] };
  }
  const { blueprint, report } = previous;
  const claims: Record<string, Claim> = {};
  for (const row of report.resolutions) {
    if (row.resolution === "UNRESOLVED") {
      continue;
    }
    const [kind = "", source = "", ...name] = row.capability_id?.split(":") ?? [];
    claims[row.requirement_id] = {
      how: row.resolution as How,
      kind: kind as Kind,
      source,
      name: name.join(":"),
      settings:
        blueprint.capability_bindings.find((item) => item.requirement_id === row.requirement_id)?.configuration_ref ?? "",
      evidence: row.evidence_ref,
    };
  }
  return {
    claims,
    agents: blueprint.agents.map((item) => ({ id: item.agent_id, role: item.role, stage: item.lifecycle_state })),
    tools: blueprint.tool_allowlist.map((item) => ({ id: item.tool_id, effect: item.side_effect })),
  };
}

const reuses = (claim: Claim) => claim.how !== "" && claim.how !== "NEW_REQUIRED";

function claimBody(requirement: string, claim: Claim): Schemas["CapabilityClaim"] {
  const reused = reuses(claim);
  return {
    requirement_id: requirement,
    resolution: claim.how as Schemas["CapabilityClaim"]["resolution"],
    kind: reused && claim.kind ? claim.kind : null,
    logical_id: reused ? claim.name.trim() || null : null,
    source_id: reused ? claim.source.trim() || null : null,
    evidence_ref: claim.evidence,
  };
}

function TextField({ label, value, onChange }: { label: string; value: string; onChange: (value: string) => void }) {
  return (
    <Field label={label}>
      {(control) => <input {...control} type="text" value={value} onChange={(event) => onChange(event.target.value)} />}
    </Field>
  );
}

function Select({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: readonly (readonly [string, string])[];
  onChange: (value: string) => void;
}) {
  return (
    <Field label={label}>
      {(control) => (
        <select {...control} value={value} onChange={(event) => onChange(event.target.value)}>
          {options.map(([key, text]) => (
            <option key={key} value={key}>
              {text}
            </option>
          ))}
        </select>
      )}
    </Field>
  );
}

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
  const now = start(specification, previous);
  const [form, setForm, forget] = useDraft<Form>(`compose ${scenarioId}`, now, { unsaved: true });
  const formStored = useDraftStored<Form>(`compose ${scenarioId}`);
  const stale = form.base.specification !== now.base.specification || form.base.design !== now.base.design;
  const action = useAction();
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
    const { value, carried } = carryOver(form.from, mine, now.from, { tell: told, earlier: form.carried });
    setForm({ ...now, ...value, carried });
  };
  const unnamed = rows.some(([id]) => reuses(claim(id)) && !(claim(id).kind && claim(id).name.trim()));
  const unfinished =
    form.agents.some((item) => !item.id.trim() || !item.role.trim()) || form.tools.some((item) => !item.id.trim());

  return (
    <section aria-label="Compose the design">
      <h2>{previous ? "Make a new design version" : "Compose the design"}</h2>
      <p>
        Say for each need how the platform meets it. A need you leave undecided stays unresolved in the capability report;
        Studio claims nothing for you. Publishing needs at least one existing part, and the new version needs its own
        approval.
      </p>
      {rows.map(([id, text]) => (
        <fieldset key={id}>
          <legend className="user-text">{text}</legend>
          <Select
            label={`How is it met: ${text}`}
            value={claim(id).how}
            options={[["", "Not decided"], ...HOW]}
            onChange={(how) => change(id, { how: how as How })}
          />
          {reuses(claim(id)) ? (
            <>
              <Select
                label={`Kind of part: ${text}`}
                value={claim(id).kind}
                options={[["", "Choose"], ...KIND]}
                onChange={(kind) => change(id, { kind: kind as Kind })}
              />
              <TextField label={`Name of the part: ${text}`} value={claim(id).name} onChange={(name) => change(id, { name })} />
              <TextField
                label={`Source of the part (only if several offer it): ${text}`}
                value={claim(id).source}
                onChange={(source) => change(id, { source })}
              />
              {claim(id).how === "REUSE_WITH_CONFIGURATION" ? (
                <TextField
                  label={`Settings reference: ${text}`}
                  value={claim(id).settings}
                  onChange={(settings) => change(id, { settings })}
                />
              ) : null}
            </>
          ) : null}
          <Tech>
            <p>
              Requirement <code>{id}</code>
            </p>
          </Tech>
        </fieldset>
      ))}

      <h3>Agents</h3>
      {form.agents.map((agent, index) => {
        const set = (next: Partial<Agent>) =>
          setForm({ ...form, agents: form.agents.map((item, at) => (at === index ? { ...item, ...next } : item)) });
        return (
          <fieldset key={index}>
            <legend>Agent {index + 1}</legend>
            <TextField label={`Agent ${index + 1}: ID`} value={agent.id} onChange={(id) => set({ id })} />
            <TextField label={`Agent ${index + 1}: what it does`} value={agent.role} onChange={(role) => set({ role })} />
            <Select
              label={`Agent ${index + 1}: maturity`}
              value={agent.stage}
              options={["experimental", "development", "candidate", "staging"].map((item) => [item, item] as const)}
              onChange={(stage) => set({ stage: stage as Stage })}
            />
            <Button onClick={() => setForm({ ...form, agents: form.agents.filter((_, at) => at !== index) })}>
              Remove agent {index + 1}
            </Button>
          </fieldset>
        );
      })}
      <Button onClick={() => setForm({ ...form, agents: [...form.agents, { id: "", role: "", stage: "experimental" }] })}>
        Add an agent
      </Button>

      <h3>Tools the design may use</h3>
      {form.tools.map((tool, index) => {
        const set = (next: Partial<Tool>) =>
          setForm({ ...form, tools: form.tools.map((item, at) => (at === index ? { ...item, ...next } : item)) });
        return (
          <fieldset key={index}>
            <legend>Tool {index + 1}</legend>
            <TextField label={`Tool ${index + 1}: ID`} value={tool.id} onChange={(id) => set({ id })} />
            <Select
              label={`Tool ${index + 1}: effect`}
              value={tool.effect}
              options={EFFECT}
              onChange={(effect) => set({ effect: effect as Effect })}
            />
            <Button onClick={() => setForm({ ...form, tools: form.tools.filter((_, at) => at !== index) })}>
              Remove tool {index + 1}
            </Button>
          </fieldset>
        );
      })}
      <Button onClick={() => setForm({ ...form, tools: [...form.tools, { id: "", effect: "NONE" }] })}>Add a tool</Button>
      <p className="muted">
        A tool is named by the full ID of a part the design uses, as the Design view lists it under Platform parts used.
      </p>

      {stale ? (
        <>
          <p role="alert">
            The summary or the design changed after you started. Your input is kept, but it cannot be published over the
            newer version.
          </p>
          <Button onClick={keep}>Keep my input and use the newer version</Button>
          <Button onClick={forget}>Discard my input and start from the current version</Button>
        </>
      ) : (
        <CarriedOver carried={form.carried} />
      )}
      <Button
        authority="L1"
        disabledReason={
          stale ? "Your input belongs to an older version." : unnamed ? "Give the kind and name of every existing part." : unfinished ? "Complete or remove the empty rows." : undefined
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
            return `Design version ${record.version} is published. It needs approval.`;
          }))
        }
      >
        Publish the design version
      </Button>
      <ActionFeedback action={action} />
    </section>
  );
}
