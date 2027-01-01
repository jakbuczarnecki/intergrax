// SCR-13: change a rule, which gives a new version from the server, and compare blueprint versions.
import { useState } from "react";
import { Banner } from "../../components/Banner";
import { Button } from "../../components/Button";
import { Digest } from "../../components/Digest";
import { Field } from "../../components/Field";
import { EmptyState } from "../../components/states";
import { Table } from "../../components/Table";
import {
  latestOfKind,
  listArtifacts,
  listVersions,
  ofKind,
  type Schemas,
  type Scope,
} from "../shared/api";
import { CarriedOver, carryOver, type Carried, type Names } from "../common-c/CarriedOver";
import { useDraft, useDraftStored } from "../common-c/drafts";
import { KnownFailures, Preview } from "../common-c/Preview";
import { orReload } from "../common-c/reads";
import {
  EDITED_PARTS_STAY,
  interviewState,
  NewerInterview,
  OriginMark,
  Origin,
  readSources,
  sourceOf,
  type InterviewState,
  type Sources,
} from "../common-c/statements";
import { when } from "../common-c/words";
import { useAction, useLoad, useScope } from "../shared/hooks";
import { ActionFeedback, Code, Load, ScreenFrame } from "../shared/parts";
import { Fields, OpenRecord } from "../shared/record";
import { label, words } from "../shared/words";

type Spec = Schemas["BusinessScenarioSpecification"];
type Version = Schemas["VersionSummary"] & { document: string };

export async function listApprovals({ client, workspace, scenarioId }: Scope): Promise<Schemas["ApprovalSummary"][]> {
  const found: Schemas["ApprovalSummary"][] = [];
  let after: string | null = null;
  do {
    const { record }: { record: Schemas["ApprovalListView"] } = await client.call(
      "list_approvals",
      { workspace_id: workspace, scenario_id: scenarioId, after_binding_id: after, limit: 100 },
      { workspace },
    );
    found.push(...record.approvals);
    after = record.next_after_binding_id;
  } while (after);
  return found;
}

/** The interview as it is stored now, `null` when there is none. */
async function readInterview(scope: Scope, artifacts: Awaited<ReturnType<typeof listArtifacts>>) {
  const [record] = await latestOfKind<Schemas["DiscoveryRecord"]>(scope, artifacts, "discovery");
  return interviewState(record);
}

async function latestBase(scope: Scope): Promise<{ digest: string | undefined; interview: InterviewState | null }> {
  const artifacts = await listArtifacts(scope);
  const [spec] = await latestOfKind<Spec>(scope, artifacts, "specification");
  return { digest: spec?.canonical_digest, interview: await readInterview(scope, artifacts) };
}

async function readImprove(scope: Scope) {
  const artifacts = await listArtifacts(scope);
  const versions: Version[] = [];
  for (const [kind, document] of [
    ["specification", "Specification"],
    ["blueprint", "Blueprint"],
  ] as const) {
    for (const artifact of ofKind(artifacts, kind)) {
      versions.push(...(await listVersions(scope, artifact.artifact_id)).map((item) => ({ ...item, document })));
    }
  }
  const [spec] = await latestOfKind<Spec>(scope, artifacts, "specification");
  return {
    spec,
    interview: await readInterview(scope, artifacts),
    sources: spec ? await readSources(scope, scope.scenarioId, spec.version, spec.discovery_record_ref) : null,
    versions,
    approvals: await listApprovals(scope),
  };
}

interface Input {
  rules: Record<string, string>;
  decisions: Record<string, boolean>;
  latency: string;
  volume: string;
}

interface Draft extends Input {
  /** The version the person started to edit. */
  version: number;
  /** Digest of the version the person started to edit. */
  base: string;
  /** The interview the person saw when they started; saving takes its answers in again. */
  interview: InterviewState | null;
  /** The fields as they were when the person started. */
  from: { input: Input; names: Names };
  /** Set when the person took the input over to a newer version. */
  carried?: Carried[];
}

function draftOf(spec: Spec, interview: InterviewState | null): Draft {
  const input = inputOf(spec);
  const names = {
    rules: Object.fromEntries(spec.business_rules.map((rule) => [rule.rule_id, `Rule ${rule.rule_id}`])),
    decisions: Object.fromEntries(spec.decision_points.map((item) => [item.decision_id, item.description])),
    latency: "Slowest acceptable response time (ms)",
    volume: "Cases per day",
  };
  return { version: spec.version, base: spec.canonical_digest, interview, from: { input, names }, ...input };
}

/** One field in words. */
function told(part: string, value: unknown): string {
  if (typeof value === "boolean") {
    return value ? "a person must approve" : "no approval needed";
  }
  return String(value).trim() || (part === "rules" ? "nothing" : "no target");
}

const inputIn = ({ rules, decisions, latency, volume }: Input): Input => ({ rules, decisions, latency, volume });

function inputOf(spec: Spec): Input {
  return {
    rules: Object.fromEntries(spec.business_rules.map((rule) => [rule.rule_id, rule.statement])),
    decisions: Object.fromEntries(spec.decision_points.map((item) => [item.decision_id, item.requires_human_approval])),
    latency: String(spec.non_functional.latency_p95_target_ms ?? ""),
    volume: String(spec.non_functional.volume_per_day ?? ""),
  };
}

/** The fields the person changed, and every earlier manual edit, which the server would otherwise drop. */
function editsOf(spec: Spec, draft: Draft): Record<string, unknown> {
  const before = draftOf(spec, draft.interview);
  const edits: Record<string, unknown> = {};
  for (const [field, provenance] of Object.entries(spec.field_provenance)) {
    if (provenance === "MANUAL_EDIT") {
      edits[field] = spec[field as keyof Spec];
    }
  }
  if (JSON.stringify(before.rules) !== JSON.stringify(draft.rules)) {
    edits["business_rules"] = spec.business_rules.map((rule) => ({
      ...rule,
      statement: draft.rules[rule.rule_id] ?? rule.statement,
    }));
  }
  if (JSON.stringify(before.decisions) !== JSON.stringify(draft.decisions)) {
    edits["decision_points"] = spec.decision_points.map((item) => ({
      ...item,
      requires_human_approval: draft.decisions[item.decision_id] ?? item.requires_human_approval,
    }));
  }
  if (before.latency !== draft.latency || before.volume !== draft.volume) {
    edits["non_functional"] = {
      latency_p95_target_ms: draft.latency.trim() ? Number(draft.latency) : null,
      volume_per_day: draft.volume.trim() ? Number(draft.volume) : null,
    };
  }
  return edits;
}

function Provenance({ spec, field }: { spec: Spec; field: string }) {
  const value = spec.field_provenance[field];
  return <span className="chip tone-neutral">{value ? words(value) : "Source not recorded"}</span>;
}

function Editor({
  scope,
  spec,
  interview,
  sources,
  onSaved,
}: {
  scope: Scope;
  spec: Spec;
  interview: InterviewState | null;
  sources: Sources;
  onSaved: () => void;
}) {
  const [stored, setDraft, discard, dirty] = useDraft<Draft>(`rules ${scope.scenarioId}`, draftOf(spec, interview));
  const draftStored = useDraftStored<Draft>(`rules ${scope.scenarioId}`);
  const [saved, setSaved] = useState<{ version: number; digest: string; changes: string[] }>();
  const action = useAction();
  const stale = dirty && stored.base !== spec.canonical_digest;
  const moved = dirty && !stale && stored.interview?.facts !== interview?.facts;
  const draft = dirty ? stored : draftOf(spec, interview);
  const edits = editsOf(spec, draft);
  const changed = dirty && JSON.stringify(inputIn(draft)) !== JSON.stringify(inputOf(spec));
  const numbers = [draft.latency, draft.volume].every((value) => /^\d*$/.test(value.trim()));

  function keep() {
    // The interview stays the one the person saw: newer answers are a decision of their own.
    const now = draftOf(spec, stored.interview);
    const { value, carried } = carryOver(stored.from, inputIn(stored), now.from, {
      tell: told,
      earlier: stored.carried,
    });
    setDraft({ ...now, ...value, carried });
  }

  function save() {
    action.run(async () => {
      const current = await latestBase(scope);
      if (current.digest !== draft.base) {
        onSaved();
        return {
          blocked:
            "Not saved: the specification changed elsewhere since you started. Your input is kept above. The current version is listed under Versions.",
        };
      }
      if (current.interview?.facts !== draft.interview?.facts) {
        onSaved();
        return {
          blocked:
            "Not saved: the interview changed since you started. Your input is kept. Decide above whether to take in the newer answers.",
        };
      }
      const { record } = await orReload(onSaved, () =>
        scope.client.call(
          "store_specification",
          {
            workspace_id: scope.workspace,
            scenario_id: scope.scenarioId,
            scenario_slug: spec.scenario_slug,
            expected_version: draft.version,
            discovery_version: current.interview?.version ?? null,
            edits: edits as Record<string, Schemas["JsonValue"]>,
          },
          { workspace: scope.workspace },
        ),
      );
      const before = draftOf(spec, interview).rules;
      setSaved({
        version: record.version,
        digest: record.canonical_digest,
        changes: record.business_rules
          .filter((rule) => before[rule.rule_id] !== rule.statement)
          .map((rule) => `${rule.rule_id}: "${before[rule.rule_id] ?? "new"}" became "${rule.statement}"`),
      });
      draftStored(stored);
      onSaved();
      return `Saved as specification version ${record.version}.`;
    });
  }

  return (
    <div>
      <h2>Change a rule</h2>
      <p>
        You are editing specification version {spec.version} <Digest value={spec.canonical_digest} />.{" "}
        <OpenRecord scenarioId={scope.scenarioId} target={spec.discovery_record_ref} name="Open the interview it came from" />
      </p>
      <NewerInterview from={spec.discovery_record_ref} written={sources.discovery} current={interview} />
      <h3>Business rules</h3>
      {spec.business_rules.map((rule) => (
        <div key={rule.rule_id}>
          <Field label={`Rule ${rule.rule_id}`}>
            {(control) => (
              <textarea
                {...control}
                value={draft.rules[rule.rule_id] ?? rule.statement}
                onChange={(e) => setDraft({ ...draft, rules: { ...draft.rules, [rule.rule_id]: e.target.value } })}
              />
            )}
          </Field>
          <Origin statement={sourceOf(sources, "business_rules", rule.rule_id)} discovery={sources.discovery} />
        </div>
      ))}
      <h3>Decisions</h3>
      {spec.decision_points.map((item) => (
        <p key={item.decision_id}>
          <label>
            <input
              type="checkbox"
              checked={draft.decisions[item.decision_id] ?? item.requires_human_approval}
              onChange={(e) =>
                setDraft({ ...draft, decisions: { ...draft.decisions, [item.decision_id]: e.target.checked } })
              }
            />{" "}
            A person must approve: {item.description}
          </label>{" "}
          <OriginMark statement={sourceOf(sources, "decision_points", item.decision_id)} />
        </p>
      ))}
      <h3>
        Targets <Provenance spec={spec} field="non_functional" />
      </h3>
      <Field label="Slowest acceptable response time (ms)">
        {(control) => (
          <input {...control} inputMode="numeric" value={draft.latency} onChange={(e) => setDraft({ ...draft, latency: e.target.value })} />
        )}
      </Field>
      <Field label="Cases per day">
        {(control) => (
          <input {...control} inputMode="numeric" value={draft.volume} onChange={(e) => setDraft({ ...draft, volume: e.target.value })} />
        )}
      </Field>
      <Preview door={scope} scenarioId={scope.scenarioId} slug={spec.scenario_slug} edits={edits} />
      <p>
        A saved version is final: it cannot be changed or taken back. You can always save a further version. An earlier
        approval does not cover it.
      </p>
      <KnownFailures door={scope} scenarioId={scope.scenarioId} slug={spec.scenario_slug} edits={editsOf(spec, draftOf(spec, interview))} />
      {dirty ? <p className="muted">Not saved. Kept while you are signed in; reloading the page loses it.</p> : null}
      {stale ? (
        <>
          <Banner tone="danger">
            The specification has a newer version than the one you started from. Saving is blocked.
          </Banner>
          <Button onClick={keep}>Keep my input and use the newer version</Button>
          <Button onClick={discard}>Discard my input and show the current version</Button>
        </>
      ) : (
        <CarriedOver carried={draft.carried} />
      )}
      {moved ? (
        <>
          <Banner tone="danger">
            The interview changed after you started. Preview before you decide: the preview holds the newer answers.{" "}
            {EDITED_PARTS_STAY}
          </Banner>
          <Button onClick={() => setDraft({ ...stored, interview })}>Keep my input and take in the newer answers</Button>
        </>
      ) : null}
      <Button
        authority="L1"
        disabledReason={
          stale || moved
            ? stale
              ? "Your input belongs to an older version."
              : "Decide first about the newer interview answers."
            : !changed
              ? "Nothing is changed."
              : numbers
                ? undefined
                : "Targets must be whole numbers."
        }
        onClick={save}
      >
        Save as a new version
      </Button>
      <ActionFeedback action={action} />
      {saved ? (
        <div>
          <p>
            New version {saved.version}, digest <code>{saved.digest}</code>. The earlier approval does not cover it: a new
            blueprint and a new approval are needed.
          </p>
          <ul>
            {saved.changes.map((change) => (
              <li key={change}>{change}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

/** The stored text of one side; the server sends a statement of a specification as JSON. */
function Side({ text }: { text: string | null }) {
  if (text === null) {
    return <>not there</>;
  }
  let value: unknown = text;
  try {
    value = JSON.parse(text);
  } catch {
    // Plain text is shown as it is.
  }
  return (
    <div className="user-text">
      <Fields value={value} />
    </div>
  );
}

function Compare({
  scope,
  name,
  artifactId,
  versions,
}: {
  scope: Scope;
  /** "specification" or "blueprint". */
  name: string;
  artifactId: string | undefined;
  versions: number[];
}) {
  const [from, setFrom] = useState<number>();
  const [to, setTo] = useState<number>();
  const [diff, setDiff] = useState<Schemas["VersionComparisonView"]>();
  const action = useAction();
  const first = from ?? versions.at(-2);
  const second = to ?? versions.at(-1);
  const picker = (label: string, value: number | undefined, set: (value: number) => void) => (
    <Field label={label}>
      {(control) => (
        <select
          {...control}
          value={value}
          onChange={(e) => {
            set(Number(e.target.value));
            setDiff(undefined);
          }}
        >
          {versions.map((version) => (
            <option key={version} value={version}>
              Version {version}
            </option>
          ))}
        </select>
      )}
    </Field>
  );
  if (versions.length < 2 || !artifactId) {
    return <p>There is only one {name} version or none, so there is nothing to compare.</p>;
  }
  return (
    <div>
      {picker(`From ${name}`, first, setFrom)}
      {picker(`To ${name}`, second, setTo)}
      <Button
        onClick={() =>
          action.run(async () => {
            const { record } = await scope.client.call(
              "compare_versions",
              {
                workspace_id: scope.workspace,
                scenario_id: scope.scenarioId,
                artifact_id: artifactId,
                from_version: first as number,
                to_version: second as number,
              },
              { workspace: scope.workspace },
            );
            setDiff(record);
            return "Comparison shown below.";
          })
        }
      >
        Compare the {name} versions
      </Button>
      <ActionFeedback action={action} />
      {diff ? (
        <>
          <Table
            caption={`Changes of the ${name} from version ${diff.from_ref.version} to version ${diff.to_ref.version}`}
            rows={diff.changes}
            rowKey={(row) => `${row.section}:${row.key}`}
            emptyText="The server reports no change."
            columns={[
              { header: "Part", cell: (row) => label(row.section) },
              { header: "Change", cell: (row) => words(row.change) },
              { header: "Before", cell: (row) => <Side text={row.before} /> },
              { header: "After", cell: (row) => <Side text={row.after} /> },
              {
                header: "Test cases affected",
                cell: (row) =>
                  row.test_ids.length === 0 ? "no test case is linked" : row.test_ids.map((id) => <p key={id}>{id}</p>),
              },
              {
                header: "Code",
                cell: (row) => (
                  <>
                    <code>{row.key}</code>
                    {row.binding_ids.map((id) => (
                      <p key={id}>
                        carried out by <code>{id}</code>
                      </p>
                    ))}
                  </>
                ),
              },
            ]}
          />
          <p className="muted">
            Only the parts that changed are listed. Test cases are written after an approval, so a new version can have
            none yet.
          </p>
        </>
      ) : null}
    </div>
  );
}

export function Improve({ scenarioId }: { scenarioId: string }) {
  const scope = useScope(scenarioId);
  const data = useLoad(`improve ${scope.workspace} ${scenarioId}`, () => readImprove(scope));
  const [shown, setShown] = useState<Awaited<ReturnType<typeof readImprove>>>();
  // The editor stays mounted while a reload is under way, so its message is not lost.
  if (data.data && data.data !== shown) {
    setShown(data.data);
  }
  const view = data.data ?? shown;
  return (
    <ScreenFrame title="Improve and versions" scenarioId={scenarioId}>
      <Load state={view && !data.error ? { ...data, data: view, loading: false } : data} label="versions">
        {({ spec, interview, sources, versions, approvals }) => (
          <>
            {spec && sources ? (
              <Editor scope={scope} spec={spec} interview={interview} sources={sources} onSaved={data.reload} />
            ) : (
              <EmptyState title="No specification yet">
                <p>There is nothing to improve before the specification is written.</p>
              </EmptyState>
            )}
            <h2>Versions</h2>
            <Table
              caption="Specification and blueprint versions"
              rows={versions}
              rowKey={(row) => `${row.artifact_ref.artifact_id}:${row.artifact_ref.version}`}
              emptyText="No version yet."
              columns={[
                { header: "Document", cell: (row) => row.document },
                { header: "Version", cell: (row) => row.artifact_ref.version },
                { header: "Digest", cell: (row) => <Digest value={row.artifact_ref.canonical_digest} /> },
                { header: "Author", cell: (row) => `${words(row.created_by.actor_kind)} ${row.created_by.principal_id}` },
                { header: "Time", cell: (row) => when(row.created_at) },
                {
                  header: "Approval",
                  cell: (row) => {
                    const found = approvals.filter(
                      (item) => item.artifact_ref.canonical_digest === row.artifact_ref.canonical_digest,
                    );
                    return found.length === 0
                      ? "No approval recorded"
                      : found.map((item) => (
                          <p key={item.binding_id}>
                            <Code value={item.verdict} />, {words(item.status).toLowerCase()}
                          </p>
                        ));
                  },
                },
                {
                  header: "Content",
                  cell: (row) => (
                    <OpenRecord
                      scenarioId={scenarioId}
                      target={row.artifact_ref}
                      name={`Open ${row.document.toLowerCase()} version ${row.artifact_ref.version}`}
                    />
                  ),
                },
              ]}
            />
            <h2>Compare versions</h2>
            {(["Specification", "Blueprint"] as const).map((document) => {
              const rows = versions.filter((item) => item.document === document);
              return (
                <Compare
                  key={document}
                  scope={scope}
                  name={document.toLowerCase()}
                  artifactId={rows[0]?.artifact_ref.artifact_id}
                  versions={rows.map((item) => item.artifact_ref.version)}
                />
              );
            })}
          </>
        )}
      </Load>
    </ScreenFrame>
  );
}
