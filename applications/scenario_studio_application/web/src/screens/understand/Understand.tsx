// SCR-04 Understand: every statement can be confirmed or corrected; each change is a new version.
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import type { OperationBody } from "../../api/client";
import { Button } from "../../components/Button";
import { Field } from "../../components/Field";
import { StatusChip } from "../../components/StatusChip";
import { stepPath } from "../../shell/steps";
import { useDraft, useDraftStored } from "../shared/drafts";
import { Preview } from "../shared/Preview";
import { ActionFeedback, NeedsWorkspace, Load, VersionLine } from "../shared/parts";
import { useAction, type Action, useLatest } from "../shared/hooks";
import { orReload, readLatest, requireCurrent, type Door } from "../shared/reads";
import { useScenario } from "../shared/scenario";
import {
  EDITED_PARTS_STAY,
  interviewState,
  NewerInterview,
  NOT_CONFIRMED_MEANS,
  Origin,
  PartAnswer,
  readSources,
  sourceOf,
  type InterviewState,
  type Sources,
} from "../shared/statements";
import type { Discovery, Specification } from "../shared/types";
import { choiceWords, levelWords, provenanceWords, who } from "../shared/words";
import { editsFor, FIELDS, fromEntries, newEntry, toEntries, type Entry, type FieldShape, type Member } from "./fields";

type Save = (field: FieldShape, value: unknown, done: string, saved?: () => void) => void;

interface FieldDraft {
  /** The stored value the editing started from. */
  base: string;
  /** The interview the person saw when they started; saving takes its answers in again. */
  interview: InterviewState | null;
  entries: Entry[];
}

const draftKey = (specification: Specification, field: FieldShape) => `edit:${specification.scenario_id}:${field.name}`;

const UNCONFIRMED = new Set(["INFERRED", "DEFAULT"]);

/** The lists whose source the service records statement by statement. */
const ENTRY_ID: Record<string, string> = {
  business_rules: "rule_id",
  decision_points: "decision_id",
  acceptance_criteria: "criterion_id",
  integrations_required: "integration_id",
  actors: "actor_id",
};

function Source({ source }: { source: string | undefined }) {
  const value = source ?? "not recorded";
  return <StatusChip tone={UNCONFIRMED.has(value) ? "warning" : "info"} label={provenanceWords(value)} />;
}

function shown(member: Member, value: unknown): string {
  if (member.type === "flag") {
    return value ? "yes" : "no";
  }
  if (value === null || value === undefined || value === "") {
    return "not set";
  }
  if (member.type !== "choice") {
    return String(value);
  }
  return member.key === "value" ? levelWords(String(value)) : choiceWords(String(value));
}

function Statement({ field, entry }: { field: FieldShape; entry: Entry }) {
  if (field.shape !== "list") {
    return (
      <>
        {field.members.map((member) => (
          <span key={member.key} className="user-text">
            {field.shape === "record" ? `${member.label}: ` : ""}
            {shown(member, entry[member.key])}{" "}
          </span>
        ))}
      </>
    );
  }
  const main = field.members.find((member) => member.key === field.main);
  return (
    <>
      <span className="user-text">{main ? shown(main, entry[main.key]) : ""}</span>
      <span className="muted">
        {" "}
        {field.members
          .filter((member) => member.key !== field.main && !member.key.endsWith("_id"))
          .map((member) => `${member.label}: ${shown(member, entry[member.key]).toLowerCase()}`)
          .join("; ")}
      </span>
    </>
  );
}

function Editor({
  door,
  field,
  specification,
  interview,
  focus,
  save,
  close,
}: {
  door: Door;
  field: FieldShape;
  specification: Specification;
  interview: InterviewState | null;
  focus: number;
  save: Save;
  close: () => void;
}) {
  const stored = JSON.stringify(specification[field.name]);
  const [draft, setDraft, clear, unsaved] = useDraft<FieldDraft>(draftKey(specification, field), {
    base: stored,
    interview,
    entries: toEntries(field, specification),
  });
  const draftStored = useDraftStored<FieldDraft>(draftKey(specification, field));
  const latest = useRef({ draft, unsaved });
  const open = useRef(false);
  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
    };
  }, []);
  useEffect(() => {
    latest.current = { draft, unsaved };
  }, [draft, unsaved]);
  const { entries } = draft;
  const changedElsewhere = draft.base !== stored;
  const newerAnswers = !changedElsewhere && draft.interview?.facts !== interview?.facts;
  const blocked = changedElsewhere
    ? "The stored value changed."
    : newerAnswers
      ? "Decide first about the newer interview answers."
      : undefined;
  const setEntries = (next: Entry[]) => setDraft({ ...draft, entries: next });
  const set = (index: number, key: string, value: unknown) =>
    setEntries(entries.map((entry, at) => (at === index ? { ...entry, [key]: value } : entry)));
  const discard = () => {
    clear();
    close();
  };

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!blocked) {
      save(field, fromEntries(field, entries), `${field.label}: the correction was saved as a new version.`, () => {
        draftStored(draft);
        // Input written while this was being saved stays on the screen, and so does an editor opened after this one.
        if (open.current && (!latest.current.unsaved || latest.current.draft === draft)) {
          close();
        }
      });
    }
  }

  return (
    <form onSubmit={submit} noValidate aria-label={`Edit ${field.label}`}>
      {entries.map((entry, index) => (
        <fieldset key={index}>
          <legend>{field.shape === "list" ? `${field.label} ${index + 1}` : field.label}</legend>
          {field.members.map((member) => (
            <Field key={member.key} label={member.label}>
              {(control) => {
                const value = entry[member.key];
                const first = index === focus && member.key === (field.main ?? field.members[0]?.key);
                if (member.type === "flag") {
                  return (
                    <input
                      {...control}
                      type="checkbox"
                      checked={Boolean(value)}
                      onChange={(event) => set(index, member.key, event.target.checked)}
                    />
                  );
                }
                if (member.type === "choice") {
                  return (
                    <select
                      {...control}
                      autoFocus={first}
                      value={String(value ?? "")}
                      onChange={(event) => set(index, member.key, event.target.value)}
                    >
                      <option value="">choose</option>
                      {member.options.map((option) => (
                        <option key={option} value={option}>
                          {shown(member, option).toLowerCase()}
                        </option>
                      ))}
                    </select>
                  );
                }
                return (
                  <input
                    {...control}
                    autoFocus={first}
                    type={member.type === "number" ? "number" : "text"}
                    value={value === null || value === undefined ? "" : String(value)}
                    onChange={(event) =>
                      set(
                        index,
                        member.key,
                        member.type !== "number"
                          ? event.target.value
                          : event.target.value === ""
                            ? null
                            : Number(event.target.value),
                      )
                    }
                  />
                );
              }}
            </Field>
          ))}
          {field.shape === "list" ? (
            <Button onClick={() => setEntries(entries.filter((_, at) => at !== index))}>
              Remove {field.label} {index + 1}
            </Button>
          ) : null}
        </fieldset>
      ))}
      {field.shape === "list" ? (
        <Button onClick={() => setEntries([...entries, newEntry(field)])}>Add an entry</Button>
      ) : null}
      {changedElsewhere ? (
        <p role="alert">
          This part has a newer version than the one you started from. Discard your changes and edit the new version.
        </p>
      ) : null}
      <p>
        A saved version is final: it cannot be changed or taken back. You can always save a further correction as a new
        version.
      </p>
      <Preview
        door={door}
        scenarioId={specification.scenario_id}
        slug={specification.scenario_slug}
        edits={editsFor(specification, field.name, fromEntries(field, entries))}
      />
      {newerAnswers ? (
        <>
          <p role="alert">
            The interview changed after you started editing. Preview before you decide: the preview holds the newer
            answers. {EDITED_PARTS_STAY}
          </p>
          <Button onClick={() => setDraft({ ...draft, interview })}>Keep my input and take in the newer answers</Button>
        </>
      ) : null}
      <Button type="submit" disabledReason={blocked}>
        Save correction
      </Button>
      <Button onClick={discard}>Discard changes</Button>
    </form>
  );
}

type Statement_ = Sources["statements"][number];

/** One confirmation at a time; its outcome is shown beside the statement it was asked for. */
type Confirming = { action: Action; target: string; run: (statement: Statement_) => void };

const statementKey = (statement: Statement_) => `${statement.list_name}/${statement.entry_id}`;

function Section({
  door,
  field,
  specification,
  interview,
  sources,
  save,
  confirming,
}: {
  door: Door;
  field: FieldShape;
  specification: Specification;
  interview: InterviewState | null;
  sources: Sources | null;
  save: Save;
  confirming: Confirming;
}) {
  const [, , , started] = useDraft<FieldDraft | null>(draftKey(specification, field), null);
  const [editing, setEditing] = useState<number | undefined>(started ? 0 : undefined);
  const source = specification.field_provenance[field.name];
  const entries = toEntries(field, specification);
  const idKey = ENTRY_ID[field.name];
  const origin = (entry: Entry) =>
    !idKey ? null : sources ? (
      <Origin statement={sourceOf(sources, field.name, String(entry[idKey]))} discovery={sources.discovery} />
    ) : (
      <span className="muted">Reading the source of this version…</span>
    );
  const asItStands = (entry: Entry) => {
    const statement = idKey && sources ? sourceOf(sources, field.name, String(entry[idKey])) : undefined;
    if (!statement) {
      return null;
    }
    return (
      <>
        <span className="muted">
          {statement.turn_index === null ? "Source not recorded." : `Interview turn ${statement.turn_index + 1}.`}
        </span>
        {statement.source === "ANSWERED" ? null : (
          <Button
            disabledReason={confirming.action.busy ? "A confirmation is being recorded." : undefined}
            onClick={() => confirming.run(statement)}
          >
            Confirm as it stands <span className="visually-hidden">{`(${statement.text})`}</span>
          </Button>
        )}
        {confirming.target === statementKey(statement) ? <ActionFeedback banner action={confirming.action} /> : null}
      </>
    );
  };
  const wrong = (index: number) => (
    <Button onClick={() => setEditing(index)}>
      This is wrong <span className="visually-hidden">{`(${field.label} ${index + 1})`}</span>
    </Button>
  );
  return (
    <section aria-label={field.label} className="statement-group">
      <h2>
        {field.label} {idKey ? null : <Source source={source} />}
      </h2>
      {idKey || !sources ? null : <PartAnswer part={field.name} discovery={sources.discovery} />}
      {editing === undefined ? (
        <>
          {entries.length === 0 ? <p className="muted">Nothing is listed.</p> : null}
          <ul>
            {entries.map((entry, index) => (
              <li key={index}>
                <Statement field={field} entry={entry} /> {origin(entry)} {asItStands(entry)} {wrong(index)}
              </li>
            ))}
          </ul>
          <Button onClick={() => setEditing(0)}>Edit {field.label.toLowerCase()}</Button>
          {source && UNCONFIRMED.has(source) ? (
            <Button
              onClick={() =>
                save(field, specification[field.name], `${field.label}: confirmed by you and saved as a new version.`)
              }
            >
              Confirm {field.label.toLowerCase()} as correct
            </Button>
          ) : null}
          {idKey && source && UNCONFIRMED.has(source) ? (
            <p className="muted">
              Confirming records the list as edited by you. The service keeps the mark of each statement whose words
              stay the same.
            </p>
          ) : null}
        </>
      ) : (
        <Editor
          door={door}
          field={field}
          specification={specification}
          interview={interview}
          focus={editing}
          save={save}
          close={() => setEditing(undefined)}
        />
      )}
    </section>
  );
}

function Automatic({ specification }: { specification: Specification }) {
  const rules = specification.business_rules.filter((rule) => rule.deterministic);
  const decisions = specification.decision_points.filter((point) => !point.requires_human_approval);
  return (
    <section aria-label="Automatic decisions" className="statement-group">
      <h2>Automatic decisions: no person is asked</h2>
      {rules.length + decisions.length === 0 ? (
        <p>The summary lists no rule or decision without a person.</p>
      ) : (
        <ul>
          {rules.map((rule) => (
            <li key={rule.rule_id}>
              <strong>Stated as a fixed rule:</strong> <span className="user-text">{rule.statement}</span>
            </li>
          ))}
          {decisions.map((point) => (
            <li key={point.decision_id}>
              <strong>Stated as a decision without a person:</strong> <span className="user-text">{point.description}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="muted">
        This is what the summary says, not what is already applied: a rule has an effect only when the design names a part
        that carries it out. The approval package lists the rules without one. A rule may approve or reject a case. The
        summary does not record the outcome separately, so read each rule. To
        send a case to a person, correct the rule or add a decision that a person approves.
      </p>
    </section>
  );
}

function Unconfirmed({
  specification,
  discovery,
  sources,
}: {
  specification: Specification;
  discovery: Discovery | null;
  sources: Sources | null;
}) {
  const word = (field: FieldShape) => {
    const source = specification.field_provenance[field.name];
    return source ? provenanceWords(source) : "source not recorded";
  };
  const fields = FIELDS.filter((field) => {
    const source = specification.field_provenance[field.name];
    return !ENTRY_ID[field.name] && (!source || UNCONFIRMED.has(source));
  });
  const statements = sources?.statements.filter((item) => item.source !== "ANSWERED") ?? [];
  const assumptions = discovery?.inferred_facts.filter((fact) => fact.source === "INFERRED") ?? [];
  const count = fields.length + statements.length + assumptions.length;
  return (
    <section aria-label="Before you continue" className="statement-group">
      <h2>Before you continue</h2>
      {!sources ? (
        <p>The source of each statement of this version is not read yet.</p>
      ) : count === 0 ? (
        <p>
          For each rule, decision, success check, connected system and participant an answer or an edit by a person is
          recorded.
        </p>
      ) : (
        <>
          <p>Still not confirmed. {NOT_CONFIRMED_MEANS}</p>
          <ul>
            {statements.map((item) => (
              <li key={`${item.list_name} ${item.entry_id}`} className="user-text">
                {item.text}
                {item.source === "NOT_RECORDED" ? " (source not recorded)" : ""}
              </li>
            ))}
            {fields.map((field) => (
              <li key={field.name}>
                {field.label}, as a whole ({word(field)})
              </li>
            ))}
            {assumptions.map((fact) => (
              <li key={fact.fact_id} className="user-text">
                Assumption: {fact.statement}
              </li>
            ))}
          </ul>
          <p>
            If you continue, these stay marked as they are in version {specification.version} and the design is made from
            them. Continuing does not confirm anything. Assumptions from the interview are not written into the summary.{" "}
            <Link to={stepPath(specification.scenario_id, "discover")}>
              Confirm or correct an assumption in the interview
            </Link>
          </p>
        </>
      )}
      <p>
        <Link to={stepPath(specification.scenario_id, "design")}>
          Continue to Design with version {specification.version}
          {sources && count > 0 ? `, ${count} not confirmed` : ""}
        </Link>
      </p>
    </section>
  );
}

function Compose({
  door,
  discovery,
  save,
  action,
}: {
  door: Door;
  discovery: Discovery;
  save: (slug: string, saved: () => void) => void;
  action: Action;
}) {
  const [slug, setSlug, clearSlug] = useDraft(`slug:${discovery.scenario_id}`, "");
  return (
    <form
      noValidate
      onSubmit={(event) => {
        event.preventDefault();
        if (slug.trim()) {
          save(slug.trim(), clearSlug);
        }
      }}
    >
      <h2>What the interview holds</h2>
      <ul>
        {discovery.inferred_facts.map((fact) => (
          <li key={fact.fact_id}>
            <Source source={fact.source} /> <span className="user-text">{fact.statement}</span>
          </li>
        ))}
      </ul>
      <p>
        No summary is recorded yet. Writing version 1 records it and moves the scenario on; every statement in it can
        then be corrected, and each correction is a new version.
      </p>
      <Field label="Short technical name" hint="Lower-case letters, digits and underscores, for example invoice_check.">
        {(control) => (
          <input
            {...control}
            type="text"
            value={slug}
            readOnly={action.busy}
            onChange={(event) => setSlug(event.target.value)}
          />
        )}
      </Field>
      <Preview door={door} scenarioId={discovery.scenario_id} slug={slug.trim()} edits={null} />
      <Button type="submit" disabledReason={slug.trim() && !action.busy ? undefined : "Enter a short technical name."}>
        Write the summary
      </Button>
      <ActionFeedback banner action={action} />
    </form>
  );
}

export function Understand() {
  const scenario = useScenario();
  const { door, scenarioId, data, reload } = scenario;
  const artifacts = data?.artifacts;
  const load = useCallback(
    async () => {
      const specification = await readLatest<Specification>(door, scenarioId, artifacts ?? [], "specification");
      return {
        specification,
        discovery: await readLatest<Discovery>(door, scenarioId, artifacts ?? [], "discovery"),
        sources: specification
          ? await readSources(door, scenarioId, specification.version, specification.discovery_record_ref)
          : null,
      };
    },
    [door, scenarioId, artifacts],
  );
  const records = useLatest(artifacts ? load : undefined);
  const [saved, setSaved] = useState<Specification>();
  // The name belongs to the first summary only; another person may have written it meanwhile.
  const written = Boolean(saved ?? records.data?.specification);
  const [, , forgetName, named] = useDraft(`slug:${scenarioId}`, "");
  useEffect(() => {
    if (written && named) {
      forgetName();
    }
  }, [written, named, forgetName]);
  const action = useAction();
  const confirmation = useAction();
  const [target, setTarget] = useState("");
  function confirm(specification: Specification, statement: Statement_) {
    if (confirmation.busy) {
      return;
    }
    setTarget(statementKey(statement));
    confirmation.run(() =>
      orReload(reload, async () => {
        await door.client.call(
          "confirm_statement",
          {
            workspace_id: door.workspace,
            scenario_id: scenarioId,
            version: specification.version,
            list_name: statement.list_name,
            entry_id: statement.entry_id,
          },
          { workspace: door.workspace },
        );
        reload();
        return "Confirmed as it stands. No word was changed.";
      }),
    );
  }
  async function store(
    slug: string,
    edits: Record<string, unknown> | null,
    version: number,
    interview: Discovery | null,
  ) {
    const { record } = await door.client.call(
      "store_specification",
      {
        workspace_id: door.workspace,
        scenario_id: scenarioId,
        scenario_slug: slug,
        expected_version: version,
        discovery_version: interview?.version ?? null,
        edits: edits as OperationBody<"store_specification">["edits"],
      },
      { workspace: door.workspace },
    );
    setSaved(record);
    reload();
  }

  return (
    <section className="panel">
      <h1>Understand</h1>
      {!door.workspace ? (
        <NeedsWorkspace />
      ) : (
        <Load retry={false} state={scenario} label="the scenario">
          {({ summary }) =>
            summary ? (
              <Load retry={false} state={records} label="the summary">
                {({ specification: read, discovery, sources }) => {
                  const specification = saved && (!read || saved.version >= read.version) ? saved : read;
                  if (!specification) {
                    return discovery ? (
                      <Compose
                        door={door}
                        discovery={discovery}
                        action={action}
                        save={(slug, onSaved) =>
                          action.run(() =>
                            orReload(reload, async () => {
                              await store(slug, null, 0, discovery);
                              onSaved();
                              return "The summary was written.";
                            }),
                          )
                        }
                      />
                    ) : (
                      <p>
                        <Link to={stepPath(scenarioId, "discover")}>The interview comes first.</Link>
                      </p>
                    );
                  }
                  return (
                    <Summary
                      door={door}
                      sources={sources?.version === specification.version ? sources : null}
                      specification={specification}
                      discovery={discovery}
                      action={action}
                      confirming={{ action: confirmation, target, run: (statement) => confirm(specification, statement) }}
                      save={(field, value, done, onSaved) =>
                        action.run(() =>
                          orReload(reload, async () => {
                            await requireCurrent(door, scenarioId, "specification", specification.canonical_digest);
                            const edits = editsFor(specification, field.name, value);
                            await store(specification.scenario_slug, edits, specification.version, discovery);
                            onSaved?.();
                            return done;
                          }),
                        )
                      }
                    />
                  );
                }}
              </Load>
            ) : (
              <p>
                <Link to={stepPath(scenarioId, "describe")}>Describe the scenario first.</Link>
              </p>
            )
          }
        </Load>
      )}
    </section>
  );
}

function Summary({
  door,
  sources,
  specification,
  discovery,
  action,
  save,
  confirming,
}: {
  confirming: Confirming;
  door: Door;
  sources: Sources | null;
  specification: Specification;
  discovery: Discovery | null;
  action: Action;
  save: Save;
}) {
  const interview = interviewState(discovery);
  return (
    <>
      <VersionLine name="Summary" record={specification} />
      <p className="muted">Written by {who(specification.created_by)}.</p>
      {sources ? (
        <NewerInterview from={specification.discovery_record_ref} written={sources.discovery} current={interview} />
      ) : null}
      <ActionFeedback banner action={action} />
      {FIELDS.map((field) => (
        <Section
          key={field.name}
          door={door}
          field={field}
          specification={specification}
          interview={interview}
          sources={sources}
          save={save}
          confirming={confirming}
        />
      ))}
      <Automatic specification={specification} />
      <Unconfirmed specification={specification} discovery={discovery} sources={sources} />
    </>
  );
}
