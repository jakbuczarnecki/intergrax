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
import { useDraft } from "../common-c/drafts";
import { useAction, useLoad, useScope } from "../shared/hooks";
import { ActionFeedback, Code, Load, NotAvailable, ScreenFrame } from "../shared/parts";
import { OpenRecord } from "../shared/record";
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

async function latestSpec(scope: Scope): Promise<Spec | undefined> {
  const [spec] = await latestOfKind<Spec>(scope, await listArtifacts(scope), "specification");
  return spec;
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
  return { spec, versions, approvals: await listApprovals(scope) };
}

interface Draft {
  /** Digest of the version the person started to edit. */
  base: string;
  rules: Record<string, string>;
  decisions: Record<string, boolean>;
  latency: string;
  volume: string;
}

function draftOf(spec: Spec): Draft {
  return {
    base: spec.canonical_digest,
    rules: Object.fromEntries(spec.business_rules.map((rule) => [rule.rule_id, rule.statement])),
    decisions: Object.fromEntries(spec.decision_points.map((item) => [item.decision_id, item.requires_human_approval])),
    latency: String(spec.non_functional.latency_p95_target_ms ?? ""),
    volume: String(spec.non_functional.volume_per_day ?? ""),
  };
}

/** The fields the person changed, and every earlier manual edit, which the server would otherwise drop. */
function editsOf(spec: Spec, draft: Draft): Record<string, unknown> {
  const before = draftOf(spec);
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

function Editor({ scope, spec, onSaved }: { scope: Scope; spec: Spec; onSaved: () => void }) {
  const [stored, setDraft, discard, dirty] = useDraft<Draft>(`rules ${scope.scenarioId}`, draftOf(spec));
  const [saved, setSaved] = useState<{ version: number; digest: string; changes: string[] }>();
  const action = useAction();
  const stale = dirty && stored.base !== spec.canonical_digest;
  const draft = dirty ? stored : draftOf(spec);
  const edits = editsOf(spec, draft);
  const changed = dirty && JSON.stringify(draft) !== JSON.stringify(draftOf(spec));
  const numbers = [draft.latency, draft.volume].every((value) => /^\d*$/.test(value.trim()));

  function save() {
    action.run(async () => {
      const current = await latestSpec(scope);
      if (current?.canonical_digest !== draft.base) {
        return {
          blocked:
            "Not saved: the specification changed elsewhere since you started. Your input is kept. Reload and compare before you save.",
        };
      }
      const { record } = await scope.client.call(
        "store_specification",
        {
          workspace_id: scope.workspace,
          scenario_id: scope.scenarioId,
          scenario_slug: spec.scenario_slug,
          edits: edits as Record<string, Schemas["JsonValue"]>,
        },
        { workspace: scope.workspace },
      );
      const before = draftOf(spec).rules;
      setSaved({
        version: record.version,
        digest: record.canonical_digest,
        changes: record.business_rules
          .filter((rule) => before[rule.rule_id] !== rule.statement)
          .map((rule) => `${rule.rule_id}: "${before[rule.rule_id] ?? "new"}" became "${rule.statement}"`),
      });
      discard();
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
      <h3>
        Business rules <Provenance spec={spec} field="business_rules" />
      </h3>
      {spec.business_rules.map((rule) => (
        <Field key={rule.rule_id} label={`Rule ${rule.rule_id}`}>
          {(control) => (
            <textarea
              {...control}
              value={draft.rules[rule.rule_id] ?? rule.statement}
              onChange={(e) => setDraft({ ...draft, rules: { ...draft.rules, [rule.rule_id]: e.target.value } })}
            />
          )}
        </Field>
      ))}
      <h3>
        Decisions <Provenance spec={spec} field="decision_points" />
      </h3>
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
          </label>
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
      <NotAvailable what="Effect of the change before saving" why="API v1 has no impact preview." />
      <p>A saved change is a new version. An earlier approval does not cover it.</p>
      {dirty ? <p className="muted">Not saved. Kept while you are signed in; reloading the page loses it.</p> : null}
      {stale ? (
        <>
          <Banner tone="danger">
            The specification changed elsewhere: you started from another version than the current one. Saving is blocked.
          </Banner>
          <Button onClick={discard}>Discard my input and show the current version</Button>
        </>
      ) : null}
      <Button
        authority="L1"
        disabledReason={
          stale
            ? "Your input belongs to an older version."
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

function Compare({ scope, versions }: { scope: Scope; versions: number[] }) {
  const [from, setFrom] = useState<number>();
  const [to, setTo] = useState<number>();
  const [diff, setDiff] = useState<Schemas["BlueprintDiff"]>();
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
  if (versions.length < 2) {
    return <p>There is only one blueprint version or none, so there is nothing to compare.</p>;
  }
  return (
    <div>
      {picker("From blueprint", first, setFrom)}
      {picker("To blueprint", second, setTo)}
      <Button
        onClick={() =>
          action.run(async () => {
            const { record } = await scope.client.call(
              "diff_blueprint",
              {
                workspace_id: scope.workspace,
                scenario_id: scope.scenarioId,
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
        Compare
      </Button>
      <ActionFeedback action={action} />
      {diff ? (
        <>
          <Table
            caption={`Changes from version ${first} to version ${second}`}
            rows={diff.changes}
            rowKey={(row) => `${row.section}:${row.key}`}
            emptyText="The server reports no change."
            columns={[
              { header: "Part", cell: (row) => label(row.section) },
              { header: "Item", cell: (row) => <code>{row.key}</code> },
              { header: "Change", cell: (row) => words(row.change) },
              { header: "Before", cell: (row) => row.before ?? "-" },
              { header: "After", cell: (row) => row.after ?? "-" },
            ]}
          />
          <p>
            Share of reused parts, in hundredths of a percent: {diff.reuse_coverage_before_bp} before,{" "}
            {diff.reuse_coverage_after_bp} after.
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
        {({ spec, versions, approvals }) => (
          <>
            {spec ? (
              <Editor scope={scope} spec={spec} onSaved={data.reload} />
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
                { header: "Time", cell: (row) => row.created_at },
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
            <h2>Compare blueprints</h2>
            <Compare
              scope={scope}
              versions={versions.filter((item) => item.document === "Blueprint").map((item) => item.artifact_ref.version)}
            />
          </>
        )}
      </Load>
    </ScreenFrame>
  );
}
